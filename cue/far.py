"""FAR v1.1 source-only runner. All paths below the work directory are private."""

import argparse, fcntl, hashlib, io, json, time, zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
import inventory
from measurement import (
    truth,
    native,
    area_bin,
    frame_stats,
    negatives,
    probability_histogram,
)
from study import split, require, matrix, operating_point

SOURCE = "026a7b1e2ce9407e77b73373e999afcdbcbac776c5ac84c7944acf6285ed994d"
HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def token(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def put(path, obj):
    tmp = path.with_suffix(".part")
    if path.suffix == ".pt":
        t.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def get(path):
    return json.loads(path.read_text())


def fixture():
    rng = np.random.default_rng(17)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for i in range(12):

            def add(kind, j, array):
                buf = io.BytesIO()
                Image.fromarray(array).save(buf, "JPEG", quality=95)
                z.writestr(
                    zipfile.ZipInfo(f"Patient{i}/{kind}/{j}.jpg"), buf.getvalue()
                )

            for j in range(1 + i % 2):
                x = rng.integers(0, 220, (49 + i, 71, 3), dtype=np.uint8)
                if i < 8:
                    y = np.zeros(x.shape[:2], np.uint8)
                    y[3:18, 6:26] = 255
                    x[y > 0, 0] = 250
                    add("Polyp", j, x)
                    add("BinaryMask", j, y)
                else:
                    add("Healthy", j, x)
            if i == 0:
                add("Healthy", 2, rng.integers(0, 220, (49, 71, 3), dtype=np.uint8))
    return out.getvalue()


def tiny(rows):
    require(len(rows) == 12)
    return {
        f"patient{i}": role
        for i, role in enumerate(
            ["fit"] * 4
            + ["validation"] * 2
            + ["diagnostic"] * 2
            + ["calibration"] * 2
            + ["alarm"] * 2
        )
    }


def guard(frames):
    seen = {}
    keys = set()
    pixels = set()
    groups = {}
    for r in frames:
        p, k, f = r["patient"], r["kind"], r["frame"]
        require((p, k, f) not in keys and r["pixel_hash"] not in pixels)
        keys.add((p, k, f))
        pixels.add(r["pixel_hash"])
        if r["role"] == "excluded":
            require(k == "healthy")
            continue
        require(seen.setdefault(p, r["role"]) == r["role"])
        group = r.get("group", p)
        require(groups.setdefault(group, r["role"]) == r["role"])
        require((k == "polyp") == (r["role"] in ("fit", "validation", "diagnostic")))
    require(
        set(seen.values())
        == {"fit", "validation", "diagnostic", "calibration", "alarm"}
    )


class Source:
    def __init__(self, z, m):
        self.z = z
        self.idx = inventory.index(z)
        self.groups = defaultdict(lambda: defaultdict(list))
        guard(m["frames"])
        for r in m["frames"]:
            if r["role"] != "excluded":
                self.groups[r["role"]][r.get("group", r["patient"])].append(r)

    def read(self, r):
        def read(k, mode, key):
            arr, h = inventory.decode(
                self.z, self.idx[r["patient"], k, r["frame"]], mode
            )
            require(h == r[key])
            return arr

        x = read(r["kind"], "RGB", "sha256")
        y = (
            truth(read("binarymask", "L", "mask_sha256"))
            if r["kind"] == "polyp"
            else None
        )
        require(
            list(x.shape) == list(r["shape"])
            and (y is None or (y.shape == x.shape[:2] and y.any()))
        )
        return t.tensor(x).permute(2, 0, 1).float() / 255, y


def prepare(src, arm, size):
    xs = []
    ys = []
    ids = []
    for group in src.groups["fit"].values():
        ids.append([])
        for r in group:
            x, y = src.read(r)
            ids[-1].append(len(xs))
            xs.append(
                F.interpolate(x[None], size, mode="bilinear", align_corners=False)[0]
            )
            target = F.interpolate(
                t.tensor(y)[None, None].float(), size, mode="nearest"
            )[0]
            require(target.any())
            ys.append(target)
    rgb = t.stack(xs)
    return rgb, t.stack(ys), ids, fit_stats(rgb, arm)


def sample(ids, seed, epoch):
    g = t.Generator().manual_seed(seed * 10000 + epoch)
    order = [
        ids[i][t.randint(len(ids[i]), (), generator=g)]
        for i in t.randperm(len(ids), generator=g)
    ]
    flips = t.rand(len(ids), 2, generator=g) < 0.5
    photo = t.tensor([1.0, 1.0, 0.75, 0.5])[
        t.randint(4, (len(ids), 2, 1, 1, 1), generator=g)
    ]
    return order, flips, photo


def predict_rows(src, role, net, arm, stats, device, size):
    net.eval()
    with t.inference_mode():
        for pid, group in src.groups[role].items():
            for r in group:
                x, y = src.read(r)
                u = F.interpolate(x[None], size, mode="bilinear", align_corners=False)
                z = net(model_input(u, arm, *stats).to(device))[0]
                p = native(z.sigmoid()[0, 0].cpu().numpy(), x.shape[-2:])
                yield pid, "/".join((r["patient"], r["kind"], r["frame"])), p, y


def positives(rows, thresholds):
    reports = {k: defaultdict(list) for k in thresholds}
    for pid, f, p, y in rows:
        for k, cut in thresholds.items():
            mask = p > np.float32(cut)
            tp = int((y & mask).sum())
            fn = int(y.sum()) - tp
            fp = int(mask.sum()) - tp
            tn = y.size - tp - fn - fp
            reports[k][pid].append(
                dict(
                    frame=f,
                    tp=tp,
                    fp=fp,
                    tn=tn,
                    fn=fn,
                    dice=2 * tp / (2 * tp + fp + fn),
                    recall=tp / (tp + fn),
                    fpr=fp / (tn + fp) if tn + fp else None,
                    area_bin=area_bin(y),
                )
            )
    return {
        k: {
            pid: dict(
                frames=frames,
                dice=float(np.mean([x["dice"] for x in frames])),
                recall=float(np.mean([x["recall"] for x in frames])),
            )
            for pid, frames in patients.items()
        }
        for k, patients in reports.items()
    }


def mean_dice(data):
    return float(np.mean([r["dice"] for r in data.values()]))


def fit(src, job, root, key, device, size, limit, stop):
    arm, seed = job["arm"], job["seed"]
    rgb, y, groups, stats = prepare(src, arm, size)
    net = model(arm, seed).to(device)
    opt = t.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    sched = t.optim.lr_scheduler.CosineAnnealingLR(opt, 200)
    last = root / "last.pt"
    history = []
    best = None
    best_epoch = 0
    init = hashlib.sha256(
        b"".join(v.cpu().numpy().tobytes() for v in net.state_dict().values())
    ).hexdigest()
    if last.exists():
        d = t.load(last, map_location="cpu", weights_only=True)
        require(
            d["key"] == key
            and d["init"] == init
            and all(t.equal(a, b) for a, b in zip(stats, d["stats"]))
        )
        net.load_state_dict(d["net"])
        opt.load_state_dict(d["opt"])
        sched.load_state_dict(d["sched"])
        t.set_rng_state(d["rng"])
        if device == "cuda":
            t.cuda.set_rng_state(d["gpu"])
        history, best, best_epoch = d["history"], d["best"], d["best_epoch"]
    seen = set()
    for row in history:
        seen.update(row["sample_ids"])
    for e in range(len(history), limit):
        if e - best_epoch >= 35:
            break
        if e >= stop:
            return False
        start = time.monotonic()
        order, flips, photo = sample(groups, seed, e)
        seen.update(order)
        losses = []
        for i in range(0, len(order), 8):
            batch = order[i : i + 8]
            factors = photo[i : i + 8]
            ab = (factors[:, 0], factors[:, 1]) if job["photo"] == "photo" else ()
            x = model_input(rgb[batch], arm, *stats, *ab)
            target = y[batch]
            for j in range(len(batch)):
                for axis in (0, 1):
                    if flips[i + j, axis]:
                        x[j] = x[j].flip(-1 - axis)
                        target[j] = target[j].flip(-1 - axis)
            losses.extend(
                [step(net, opt, x.to(device), target.to(device))] * len(batch)
            )
        val = positives(
            predict_rows(src, "validation", net, arm, stats, device, size),
            {"fixed": 0.5},
        )["fixed"]
        train = positives(
            predict_rows(src, "fit", net, arm, stats, device, size), {"fixed": 0.5}
        )["fixed"]

        def fg(rows):
            return float(
                np.mean(
                    [
                        np.mean(
                            [
                                (q["tp"] + q["fp"])
                                / (q["tp"] + q["fp"] + q["tn"] + q["fn"])
                                for q in r["frames"]
                            ]
                        )
                        for r in rows.values()
                    ]
                )
            )

        score = mean_dice(val)
        require(np.isfinite(score))
        if best is None or score > history[best_epoch - 1]["dice"]:
            best = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best_epoch = e + 1
        history.append(
            dict(
                epoch=e + 1,
                dice=score,
                train_dice=mean_dice(train),
                train_prediction_fraction=fg(train),
                validation_prediction_fraction=fg(val),
                sample_ids=order,
                unique_per_component={
                    g: len(seen.intersection(idx))
                    for g, idx in zip(src.groups["fit"], groups)
                },
                updates=int(next(iter(opt.state.values()))["step"].item()),
                expected_updates=(e + 1) * ((len(groups) + 7) // 8),
                best_epoch=best_epoch,
                loss=float(np.mean(losses)),
                seconds=time.monotonic() - start,
                lr=opt.param_groups[0]["lr"],
                geometry=token([order, flips.tolist()]),
            )
        )
        sched.step()
        put(
            last,
            dict(
                key=key,
                init=init,
                net=net.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                stats=stats,
                rng=t.get_rng_state(),
                gpu=t.cuda.get_rng_state() if device == "cuda" else None,
                history=history,
                best=best,
                best_epoch=best_epoch,
            ),
        )
    put(
        root / "best.pt",
        dict(
            key=key,
            net=best,
            stats=stats,
            epoch=best_epoch,
            dice=history[best_epoch - 1]["dice"],
        ),
    )
    put(root / "curves.json", history)
    return True


def evaluate(src, job, root, key, device, size):
    d = t.load(root / "best.pt", map_location="cpu", weights_only=True)
    require(d["key"] == key)
    net = model(job["arm"], job["seed"]).to(device)
    net.load_state_dict(d["net"])

    def rows(role):
        return predict_rows(src, role, net, job["arm"], d["stats"], device, size)

    val = positives(rows("validation"), {"fixed": 0.5})["fixed"]
    require(mean_dice(val) == d["dice"])
    hist = defaultdict(lambda: np.zeros(10001, np.int64))
    for pid, _, p, _ in rows("calibration"):
        hist[pid] += probability_histogram(p)
    cut, rate = operating_point(
        np.stack(list(hist.values())), len(src.groups["calibration"])
    )
    cuts = {"fixed": 0.5, "calibrated": float(cut)}
    pos = positives(rows("diagnostic"), cuts)
    expected = {
        pid: ["/".join((r["patient"], r["kind"], r["frame"])) for r in group]
        for pid, group in src.groups["alarm"].items()
    }
    neg = {k: defaultdict(dict) for k in cuts}
    for pid, f, p, _ in rows("alarm"):
        for k, v in cuts.items():
            neg[k][pid][f] = frame_stats(p > np.float32(v))
    out = {}
    for k, v in cuts.items():
        out[k] = dict(
            threshold=v,
            patients=pos[k],
            dice=mean_dice(pos[k]),
            recall=float(np.mean([r["recall"] for r in pos[k].values()])),
            normal_frames=neg[k],
            alarm=negatives(neg[k], expected),
            alarm100=negatives(neg[k], expected, 100),
        )
    return dict(
        key=key, epoch=d["epoch"], validation=val, calibration_fpr=rate, results=out
    )


def verify(root, stage, key):
    path = root / (stage + ".json")
    if not path.exists():
        return False
    r = get(path)
    require(r["key"] == key and r["files"] == files(root, stage))
    return True


def files(root, stage):
    return {
        n: sha(root / n)
        for n in (
            ["last.pt", "best.pt", "curves.json"]
            if stage == "train"
            else ["best.pt", "report.json"]
        )
    }


def main(argv=None):
    global t, F, model, model_input, fit_stats, step
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage", choices=["fixture", "preflight", "train", "evaluate", "status"]
    )
    p.add_argument("work", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--job", action="append")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--stop-after", type=int, default=200)
    a = p.parse_args(argv)
    w = a.work
    s = a.stage
    jobs = {j["id"]: j for j in matrix()}
    require(list(jobs.values()) == get(HERE / "runs.json"))
    mf = w / "manifest.json"
    lock = w / "manifest.sha256"
    archive = a.archive or w / "fixture.zip"
    if s in ("fixture", "preflight"):
        w.mkdir(parents=True, exist_ok=True)
        require(not mf.exists() and not lock.exists())
        fake = s == "fixture"
        if fake:
            require(not a.archive)
            with archive.open("xb") as f:
                f.write(fixture())
        digest = sha(archive)
        require(fake or digest == SOURCE)
        with zipfile.ZipFile(archive) as z:
            m = inventory.inspect(z, tiny if fake else split)
        guard(m["frames"])
        m.update(synthetic=fake, archive=digest)
        put(mf, m)
        lock.write_text(sha(mf))
        print(sha(mf), m["patients"], len(m["review"]))
        return
    digest = sha(mf)
    require(digest == lock.read_text())
    m = get(mf)
    fake = m["synthetic"]
    if s == "status":
        for j in jobs:
            root = w / j
            state = "pending"
            if (root / "last.pt").exists():
                state = "partial"
            for stage in ["train", "evaluate"]:
                if (root / (stage + ".json")).exists():
                    r = get(root / (stage + ".json"))
                    require(r["manifest"] == digest and verify(root, stage, r["key"]))
                    state = stage + " complete"
            print(j, state)
        return
    require(
        a.job
        and len(set(a.job)) == len(a.job)
        and set(a.job) <= jobs.keys()
        and a.stop_after > 0
    )
    require(
        sha(archive)
        == m["archive"]
        == (inventory.digest(fixture()) if fake else SOURCE)
    )
    if not fake:
        approval = get(w / "release.json")
        require(
            approval["manifest"] == digest
            and all(
                approval[k] is True
                for k in [
                    "reviewed",
                    "storage_verified",
                    "pilot_authorized" if a.pilot else "pilot_accepted",
                ]
            )
        )
        require(set(a.job) <= set(approval["jobs"]))
        if s == "evaluate":
            require(
                approval["diagnostics_released"] is True
                and set(approval["frozen"]) == jobs.keys()
            )
            for j in jobs:
                r = get(w / j / "train.json")
                require(
                    r["manifest"] == digest
                    and verify(w / j, "train", r["key"])
                    and sha(w / j / "best.pt") == approval["frozen"][j]
                )
    if a.pilot:
        require(s == "train" and len(a.job) == 1)
        w = w / "pilot"
        w.mkdir(exist_ok=True)
    from cohort import t, F, model, model_input, fit_stats, step

    device = "cpu" if fake else "cuda"
    size = 64 if fake else 256
    t.use_deterministic_algorithms(True)
    if not fake:
        require(t.cuda.get_device_name() == "Tesla T4")
        if not a.pilot:
            require(
                approval["reference_reviewed"] is True
                and (
                    a.job == ["far-rgb-base-42"]
                    or approval["baseline_reviewed"] is True
                )
            )
    code = {
        n: sha(HERE / n)
        for n in (
            "cohort.py",
            "mkunet_network.py",
            "far.py",
            "study.py",
            "measurement.py",
            "inventory.py",
            "component_manifest.py",
            "runs.json",
        )
    }
    with zipfile.ZipFile(archive) as z:
        src = Source(z, m)
        for j in a.job:
            root = w / j
            root.mkdir(exist_ok=True)
            key = token([digest, jobs[j], code, str(t.__version__), device, a.pilot])
            with (root / "run.lock").open("a") as f:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if verify(root, s, key):
                    print(j, "skipped")
                    continue
                if s == "train":
                    if not fit(
                        src,
                        jobs[j],
                        root,
                        key,
                        device,
                        size,
                        1 if a.pilot else 2 if fake else 200,
                        a.stop_after,
                    ):
                        print(j, "partial")
                        continue
                else:
                    require(verify(root, "train", key))
                    put(
                        root / "report.json",
                        dict(
                            synthetic=fake,
                            **evaluate(src, jobs[j], root, key, device, size),
                        ),
                    )
                put(
                    root / (s + ".json"),
                    dict(
                        key=key,
                        manifest=digest,
                        synthetic=fake,
                        job=j,
                        code=code,
                        torch=str(t.__version__),
                        device=device,
                        files=files(root, s),
                    ),
                )
                print(j, s, "complete")


if __name__ == "__main__":
    main()
