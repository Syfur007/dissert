"""Single-seed paper-settings reference and separate plumbing exercise."""

import argparse, hashlib, time, zipfile
from pathlib import Path
import cv2
import numpy as np
from cohort import t, F, model, step, fit_stats, model_input
import far

far.t = t
from far import put, sha, token


def data(path):
    if sha(path) != "c76eafae71960364b647442d3d620b9312d201059a712d257fa55e652ac45386":
        raise ValueError("archive")
    z = zipfile.ZipFile(path)

    def paths(folder):
        items = [
            p
            for p in z.namelist()
            if p.startswith("PNG/" + folder + "/") and p.endswith(".png")
        ]
        index = {Path(p).stem: p for p in items}
        if len(items) != len(index) or len(index) != 612:
            raise ValueError("stems")
        return index

    a, b = paths("Original"), paths("Ground Truth")
    if a.keys() != b.keys():
        raise ValueError("pairing")
    keys = sorted(a, key=lambda k: token(["clinic-42", k]))

    def read(k, size):
        x, y = [
            cv2.imdecode(np.frombuffer(z.read(d[k]), np.uint8), mode)
            for d, mode in [(a, 1), (b, 0)]
        ]
        if x.shape[:2] != y.shape:
            raise ValueError("shape")
        m = cv2.resize(y, (size, size), interpolation=cv2.INTER_NEAREST)
        return (
            t.tensor(cv2.resize(x, (size, size))[:, :, ::-1].copy())
            .permute(2, 0, 1)
            .float()
            / 255,
            t.tensor(m > (20 if m.max() > 127 else 0))[None].float(),
            t.tensor(y > 127)[None],
        )

    return keys, read


def overfit(root, read, keys, stop):
    x, y, _ = map(t.stack, zip(*(read(k, 128) for k in keys[:2])))
    x = model_input(x, "rgb", *fit_stats(x, "rgb"))
    net = model("rgb", 42)
    opt = t.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0001)
    file = root / "last.pt"
    history = []
    if file.exists():
        d = t.load(file, weights_only=True)
        net.load_state_dict(d["net"], strict=True)
        opt.load_state_dict(d["opt"])
        t.set_rng_state(d["rng"])
        history = d["history"]
    for i in range(len(history), stop):
        loss = step(net, opt, x, y)
        net.eval()
        with t.no_grad():
            p = net(x)[0] > 0
            dice = (2 * (p * y).sum((1, 2, 3)) / (p + y).sum((1, 2, 3))).tolist()
        history.append([loss, dice])
        if i % 20 == 0 or i + 1 == stop:
            print(i + 1, history[-1], flush=True)
        if i + 1 in (60, stop):
            put(
                file,
                dict(
                    net=net.state_dict(),
                    opt=opt.state_dict(),
                    rng=t.get_rng_state(),
                    history=history,
                    ids=keys[:2],
                ),
            )


def structure(z, y):
    w = 1 + 5 * (F.avg_pool2d(y, 31, 1, 15) - y).abs()
    reduce = lambda v: (w * v).sum((-2, -1))
    p = z.sigmoid()
    return (
        reduce(F.binary_cross_entropy_with_logits(z, y, reduction="none"))
        / w.sum((-2, -1))
        + 1
        - (reduce(p * y) + 1) / (reduce(p + y - p * y) + 1)
    ).mean()


def scores(z, y, native):
    def up(a):
        return F.interpolate(a, native.shape[-2:], mode="bilinear", align_corners=False)

    p = up(z).sigmoid()
    local = (p - p.min()) / (p.max() - p.min() + 1e-8)
    roundtrip = F.interpolate(y, native.shape[-2:], mode="nearest") >= 0.2

    def d(pred, target):
        return float(
            2 * ((pred >= 0.5) & target).sum() / ((pred >= 0.5).sum() + target.sum())
        )

    wh = native.shape[-2:][::-1]
    q = F.interpolate(z, wh, mode="bilinear", align_corners=False).sigmoid()
    q = (q - q.min()) / (q.max() - q.min() + 1e-8)
    return [
        d(q, F.interpolate(y, wh, mode="nearest") >= 0.2),
        d(local, roundtrip),
        d(p, roundtrip),
        d(p, native),
        d(up(z.sigmoid()), native),
    ]


def author_keys(folder, available):
    keys = []
    for role, digest in zip(
        ("train", "val", "test"),
        (
            "064e921754d007678ef7a0b3b3f58a0bb4f79655e118cfbe7c1ced1ea869dc00",
            "c7e341af58288222eabc5ece92f3c3a818a8cd0c33b5d144dc750486d71f7f61",
            "d1a10d82b5b12b11ff166cdd09a84b77177e664983b5ec4f13aee77425c32325",
        ),
    ):
        f = folder / f"ref-{role}.txt"
        if sha(f) != digest:
            raise ValueError(role)
        keys.extend(Path(k).stem for k in f.read_text().splitlines())
    if len(keys) != 612 or set(keys) != set(available):
        raise ValueError("author split")
    return keys


def reference(root, keys, read, stop, device):
    net = model("rgb", 42).to(device)
    import timm

    env = dict(
        torch=str(t.__version__),
        cuda=t.version.cuda,
        cudnn=t.backends.cudnn.version(),
        device=t.cuda.get_device_name(),
        timm=timm.__version__,
        cv2=cv2.__version__,
        numpy=np.__version__,
        params=sum(p.numel() for p in net.parameters()),
    )
    put(root / "env.json", env)
    opt = t.optim.AdamW(net.parameters(), lr=0.0001, weight_decay=0.0001)
    train, val, test = keys[:489], keys[489:550], keys[550:]
    put(root / "split.json", dict(train=train, val=val, test=test))
    key = token(
        [
            keys,
            env,
            sha(Path(__file__)),
            sha(Path(__file__).with_name("cohort.py")),
            str(t.__version__),
            device,
        ]
    )
    history = []
    best = None
    last = root / "last.pt"
    if last.exists():
        state = t.load(last, map_location="cpu", weights_only=True)
        if state["key"] != key:
            raise ValueError("changed reference")
        net.load_state_dict(state["net"], strict=True)
        opt.load_state_dict(state["opt"])
        history, best = state["history"], state["best"]
        t.set_rng_state(state["rng"])
        if device == "cuda":
            t.cuda.set_rng_state(state["gpu"])

    def source(ids):
        x, y, n = map(t.stack, zip(*(read(k, 352) for k in ids)))
        x = (x - t.tensor([0.485, 0.456, 0.406])[:, None, None]) / t.tensor(
            [0.229, 0.224, 0.225]
        )[:, None, None]
        return x.to(device), y.to(device), n

    cache = {}

    def batch(ids):
        if len(ids) == 1:
            return source(ids)
        for k in ids:
            if k not in cache:
                cache[k] = tuple(v.cpu() for v in source([k])[:2])
        return *(t.cat(v).to(device) for v in zip(*(cache[k] for k in ids))), None

    for epoch in range(len(history), stop):
        net.train()
        start = time.monotonic()
        losses = []
        for ids in t.randperm(
            len(train), generator=t.Generator().manual_seed(42 + epoch)
        ).split(16):
            x, y, _ = batch([train[i] for i in ids])
            # Preserve the pinned loop's in-place cascade. Unit rate does no resize.
            for size in (256, None, 448):
                if size:
                    x = F.interpolate(x, size, mode="bilinear", align_corners=True)
                    y = F.interpolate(y, size, mode="nearest")
                opt.zero_grad()
                loss = structure(net(x)[0], y)
                if not t.isfinite(loss):
                    raise ArithmeticError()
                loss.backward()
                t.nn.utils.clip_grad_value_(net.parameters(), 0.5)
                opt.step()
                losses.append(loss.item())
        net.eval()
        with t.inference_mode():
            rows = {}
            for k in val:
                x, y, n = batch([k])
                rows[k] = scores(net(x)[0].cpu(), y.cpu(), n)
        means = np.mean(list(rows.values()), axis=0).tolist()
        if best is None or means[0] > best["score"]:
            best = dict(
                epoch=epoch + 1,
                score=means[0],
                net={k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
            )
        history.append(
            dict(
                epoch=epoch + 1,
                updates=len(losses),
                loss=float(np.mean(losses)),
                validation=means,
                frames=rows,
                seconds=time.monotonic() - start,
            )
        )
        put(
            last,
            dict(
                net=net.state_dict(),
                opt=opt.state_dict(),
                key=key,
                history=history,
                best=best,
                rng=t.get_rng_state(),
                gpu=t.cuda.get_rng_state() if device == "cuda" else None,
            ),
        )
        put(root / "curves.json", history)
        print(epoch + 1, len(losses), means, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["tiny", "reference"])
    p.add_argument("root", type=Path)
    p.add_argument("--archive", type=Path, default=Path("/tmp/clinic.zip"))
    p.add_argument("--stop", type=int, required=True)
    p.add_argument("--lists", type=Path)
    a = p.parse_args()
    if (
        not 1 <= a.stop <= 200
        or sha(Path(__file__).with_name("mkunet_network.py"))
        != "b9ba5ade1b116aef3a40ca35d756dcc15de9336c743a2022f90475bd4dec7031"
    ):
        raise ValueError("settings")
    root = a.root / a.mode
    root.mkdir(exist_ok=True, parents=True)
    t.use_deterministic_algorithms(True)
    keys, read = data(a.archive)
    if a.mode == "tiny":
        overfit(root, read, keys, a.stop)
    else:
        if not a.lists:
            p.error("--lists required for reference")
        reference(root, author_keys(a.lists, keys), read, a.stop, "cuda")
