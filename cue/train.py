import sys

if sys.argv[1:2] == ["far"]:
    from far import main

    main(["train", *sys.argv[2:]])
    raise SystemExit
from measurement import predict
from cohort import (
    t,
    F,
    arms,
    step,
    encode,
    model,
    dice,
    model_input,
    fit_stats,
    Image,
    np,
    Path,
    csv,
    io,
    zipfile,
    sys,
    time,
    os,
    hashlib,
)
import json

a, aug, seed, mode = sys.argv[1:]
seed = int(seed)
assert (
    aug in ("base", "photo")
    and a in arms
    and seed in (42, 137, 2026)
    and mode in ("cpu", "pilot", "main")
)
device = "cpu" if mode == "cpu" else "cuda"
if mode == "main" and not Path("protocol/pilot-approved").is_file():
    raise RuntimeError("GPU pilot required")
t.use_deterministic_algorithms(True)
t.backends.cudnn.allow_tf32 = False
root = Path("models") / f"bounded-{aug}-{mode}-{a}-{seed}"
root.mkdir(exist_ok=True, parents=True)
sha = lambda x: hashlib.sha256(x).hexdigest()
assert (
    sha(Path("manifests/locked.csv").read_bytes())
    == "78feba02f98c5c003e88133b5881659055845152d6e5f1570abb5787bfc19164"
)
key = sha(
    b"".join(
        Path(f).read_bytes()
        for f in [
            "train.py",
            "cohort.py",
            "measurement.py",
            "mkunet_network.py",
            "manifests/locked.csv",
            "protocol/design.md",
        ]
    )
    + str((a, aug, seed, mode, str(t.__version__))).encode()
)
z = zipfile.ZipFile(os.getenv("CLINIC", "/tmp/clinic.zip"))


def read(row):
    out = []
    for k, f in [("rgb", "Original"), ("mask", "Ground Truth")]:
        b = z.read("PNG/" + f + "/" + row["id"] + ".png")
        assert sha(b) == row[k]
        img = Image.open(io.BytesIO(b)).convert("RGB" if k == "rgb" else "L")
        out.append(t.tensor(np.array(img)).float() / 255)
    return out[0].permute(2, 0, 1), (out[1][None] > 0.5).float()


rows = list(csv.DictReader(open("manifests/locked.csv")))


def dataset(role):
    data = [r for r in rows if r["role"] == role]
    return [read(r) for r in (data[:2] if mode == "cpu" else data)]


train, val = dataset("fit"), dataset("val")


def resize(x):
    return F.interpolate(x[None], 256, mode="bilinear", align_corners=False)[0]


RGB = t.stack([resize(x) for x, y in train])
mu, sd = fit_stats(RGB, a)
Y = t.stack([F.interpolate(y[None], 256, mode="nearest")[0] for x, y in train])
X = model_input(RGB, a, mu, sd)
net = model(a, seed).to(device)
opt = t.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
sched = t.optim.lr_scheduler.CosineAnnealingLR(opt, 200)
last = root / "last.pt"
curves = []
best = -1
init = sha(b"".join(v.cpu().numpy().tobytes() for v in net.state_dict().values()))
if last.exists():
    d = t.load(last, map_location="cpu", weights_only=True)
    assert d["key"] == key and d["init"] == init
    net.load_state_dict(d["model"])
    opt.load_state_dict(d["opt"])
    sched.load_state_dict(d["sched"])
    curves = d["curves"]
    best = d["best"]
    t.set_rng_state(d["rng"])
    if device == "cuda":
        t.cuda.set_rng_state(d["gpu"])
for epoch in range(len(curves), 200 if mode == "main" else (2 if mode == "cpu" else 1)):
    if epoch >= int(os.getenv("STOP_AFTER", "200")):
        break
    if curves and len(curves) - 1 - int(np.argmax([c[2] for c in curves])) >= 35:
        break
    start = time.time()
    gen = t.Generator().manual_seed(seed * 1000 + epoch)
    losses = []
    for ids in t.randperm(len(X), generator=gen).split(8):
        x, y = X[ids], Y[ids]
        if aug == "photo":
            pg = t.Generator().manual_seed(seed * 1000000 + epoch * 1000 + int(ids[0]))
            levels = t.tensor([1.0, 1.0, 0.75, 0.5])[
                t.randint(4, (len(ids), 2, 1, 1, 1), generator=pg)
            ]
            x = model_input(RGB[ids], a, mu, sd, levels[:, 0], levels[:, 1])
        for i in range(len(x)):
            for dim in [-1, -2]:
                if t.rand((), generator=gen) < 0.5:
                    x[i] = x[i].flip(dim)
                    y[i] = y[i].flip(dim)
        losses.append(step(net, opt, x.to(device), y.to(device)))
    net.eval()
    scores = []
    with t.inference_mode():
        for x, y in val:
            p = net(model_input(x[None], a, mu, sd, native=True).to(device))[0]
            mask = t.from_numpy(predict(p.sigmoid().cpu().numpy()[0, 0], y.shape[-2:]))
            scores.append(dice(mask, y).item())
    score = float(np.mean(scores))
    assert np.isfinite(score)
    curves.append(
        [
            epoch + 1,
            float(np.mean(losses)),
            score,
            opt.param_groups[0]["lr"],
            time.time() - start,
        ]
    )
    sched.step()
    improved = score > best
    best = max(best, score)
    d = dict(
        key=key,
        init=init,
        model=net.state_dict(),
        opt=opt.state_dict(),
        sched=sched.state_dict(),
        rng=t.get_rng_state(),
        gpu=t.cuda.get_rng_state() if device == "cuda" else None,
        mu=mu,
        sd=sd,
        curves=curves,
        best=best,
    )
    for path in ([root / "best.pt"] if improved else []) + [last]:
        tmp = path.with_suffix(".tmp")
        t.save(d, tmp)
        tmp.replace(path)
    (root / "curves.json").write_text(json.dumps(curves))
    print(curves[-1], last.stat().st_size, sha(last.read_bytes()), flush=True)
