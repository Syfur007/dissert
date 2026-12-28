import sys

if sys.argv[1:2] == ["far"]:
    from far import main

    main(["evaluate", *sys.argv[2:]])
    raise SystemExit
from measurement import predict

"""Replay the best checkpoint on validation frames only."""

import sys
from pathlib import Path
import csv, hashlib, io, zipfile
from PIL import Image
import numpy as np
import torch as t
import torch.nn.functional as F
from cohort import model, model_input

aug, mode, a, seed = sys.argv[1:]
assert mode in ("cpu", "pilot", "main") and aug in ("base", "photo")
root = Path("models") / f"bounded-{aug}-{mode}-{a}-{int(seed)}"
d = t.load(root / "best.pt", map_location="cpu", weights_only=True)
net = model(a, int(seed))
net.load_state_dict(d["model"])
net.eval()
z = zipfile.ZipFile("/tmp/clinic.zip")
rows = [r for r in csv.DictReader(open("manifests/locked.csv")) if r["role"] == "val"]
scores = []
with t.inference_mode():
    for r in rows[:2] if mode == "cpu" else rows:

        def read(folder, key, fmt):
            b = z.read("PNG/" + folder + "/" + r["id"] + ".png")
            assert hashlib.sha256(b).hexdigest() == r[key]
            return (
                t.tensor(np.array(Image.open(io.BytesIO(b)).convert(fmt))).float() / 255
            )

        x = read("Original", "rgb", "RGB").permute(2, 0, 1)[None]
        y = read("Ground Truth", "mask", "L") > 0.5
        logits = net(model_input(x, a, d["mu"], d["sd"], native=True))[0]
        p = t.from_numpy(predict(logits.sigmoid().numpy()[0, 0], y.shape))
        tp = int((p & y).sum())
        fp = int((p & ~y).sum())
        fn = int((~p & y).sum())
        tn = int((~p & ~y).sum())
        scores.append((r["id"], tp, fp, fn, tn, 2 * tp / (2 * tp + fp + fn)))
with open(root / "validation.csv", "w") as f:
    w = csv.writer(f)
    w.writerow("id tp fp fn tn dice".split())
    w.writerows(scores)
delta = abs(np.mean([s[-1] for s in scores]) - d["best"])
print("validation frames", len(scores), "absolute replay difference", delta)
if mode == "cpu":
    assert delta < 1e-6
