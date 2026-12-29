"""Private annotation-only audit. Pass the work directory and ZIP."""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import interpolate

from far import SOURCE, get, guard, require, sha
from inventory import decode, digest, index
from measurement import truth


def count(y):
    return int(
        interpolate(torch.tensor(y)[None, None].float(), 256, mode="nearest").sum()
    )


def audit(work, archive):
    path = work / "manifest.json"
    key = sha(path)
    require(key == (work / "manifest.sha256").read_text().strip())
    m = get(path)
    if m["synthetic"]:
        from far import fixture

        expected = digest(fixture())
    else:
        expected = SOURCE
    require(sha(archive) == m["archive"] == expected)
    guard(m["frames"])
    rows = []
    with zipfile.ZipFile(archive) as z:
        idx = index(z)
        for r in m["frames"]:
            if r["role"] != "fit":
                continue
            pid, fid = r["patient"], r["frame"]
            gray, h = decode(z, idx[pid, "binarymask", fid], "L")
            y = truth(gray)
            require(
                h == r["mask_sha256"] and list(y.shape) == r["shape"][:2] and y.any()
            )
            rows.append(
                dict(patient=pid, frame=fid, native=int(y.sum()), resized=count(y))
            )
    zero = sorted({r["patient"] for r in rows if not r["resized"]})
    stats = {}
    for name in ("native", "resized"):
        x = np.array([r[name] for r in rows])
        stats[name] = dict(
            zeros=int((x == 0).sum()),
            minimum=int(x.min()),
            p01_p05_p10=np.quantile(x, [0.01, 0.05, 0.10]).tolist(),
        )
    summary = dict(
        manifest=key,
        synthetic=m["synthetic"],
        frames=len(rows),
        patients=len({r["patient"] for r in rows}),
        affected=len(zero),
        stats=stats,
    )
    with (work / "resize-census.json").open("x") as f:
        json.dump(dict(summary=summary, affected_patients=zero, rows=rows), f)
    print(json.dumps(summary))
    require(not zero)


if __name__ == "__main__":
    torch.set_num_threads(1)
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
