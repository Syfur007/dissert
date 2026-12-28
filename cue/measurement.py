"""FAR v1.1. Native source measurements only."""

import hashlib
import numpy as np
from PIL import Image
from scipy.ndimage import label
from study import require, split


def truth(gray):
    require(gray.dtype == np.uint8 and gray.ndim == 2 and gray.size > 0)
    return gray > 127


def native(prob, shape):
    p = np.asarray(prob, np.float32)
    require(
        p.ndim == 2
        and p.size
        and np.isfinite(p).all()
        and p.min() >= 0
        and p.max() <= 1
    )
    return np.asarray(
        Image.fromarray(p).resize(tuple(shape[::-1]), Image.Resampling.BILINEAR),
        np.float32,
    )


def predict(prob, shape, threshold=0.5):
    require(0 <= threshold <= 1)
    return native(prob, shape) > np.float32(threshold)


def area_bin(mask):
    require(mask.dtype == bool and mask.ndim == 2 and mask.any())
    return sum(100 * int(mask.sum()) >= k * mask.size for k in (1, 5, 20))


def support(counts, annotations, partition=split):
    # annotations yields patient key, unique frame key, native grayscale annotation, native image shape
    roles = partition(counts)
    expected = {r["id"]: r["positive"] for r in counts if r["positive"]}
    bins = {r: [[] for _ in range(4)] for r in ("fit", "validation", "diagnostic")}
    seen = set()
    for pid, fid, gray, shape in annotations:
        require(
            pid in expected and (pid, fid) not in seen and gray.shape == tuple(shape)
        )
        seen.add((pid, fid))
        expected[pid] -= 1
        bins[roles[pid]][area_bin(truth(gray))].append(pid)
    require(all(n == 0 for n in expected.values()))
    return {
        r: [
            dict(frames=len(x), patients=len(set(x)), descriptive_only=len(set(x)) < 10)
            for x in b
        ]
        for r, b in bins.items()
    }


def frame_stats(mask):
    require(mask.ndim == 2 and mask.dtype == bool and mask.size)
    labels, n = label(mask)
    largest = int(np.bincount(labels.ravel())[1:].max()) if n else 0
    return int(mask.sum()), mask.size, largest


def negatives(rows, expected, minimum=1):
    # expected maps patient ID to the exact eligible frame IDs
    require(set(rows) == set(expected) and len(rows) > 0 and minimum in (1, 100))
    ordered = {}
    for pid, frames in rows.items():
        require(frames and set(frames) == set(expected[pid]))
        for pos, total, big in frames.values():
            require(0 <= big <= pos <= total and total > 0 and bool(pos) == bool(big))
        order = sorted(
            frames,
            key=lambda f: hashlib.sha256(f"cue-study-v1/{pid}/{f}".encode()).digest(),
        )
        ordered[pid] = [frames[f] for f in order]

    def summary(groups):
        if not groups:
            return {"patients": 0}
        flags = [[big >= minimum for _, _, big in x] for x in groups]
        return dict(
            patients=len(groups),
            frames=sum(map(len, groups)),
            patient_equal_frame_alarm=float(np.mean([np.mean(y) for y in flags])),
            any_frame_patient_alarm=float(np.mean([any(y) for y in flags])),
            achieved_pixel_fpr=float(
                np.mean(
                    [sum(p for p, t, b in x) / sum(t for p, t, b in x) for x in groups]
                )
            ),
        )

    all_rows = list(ordered.values())
    k = min(map(len, all_rows))
    return dict(
        full=summary(all_rows),
        equal_k=k,
        equal=summary([x[:k] for x in all_rows]),
        first=summary([x[:1] for x in all_rows]),
        strata={
            str(lo): summary([x for x in all_rows if lo <= len(x) < hi])
            for lo, hi in [(1, 10), (10, 20), (20, float("inf"))]
        },
    )


def probability_histogram(native_probs):
    """Same float32 comparison grid as predict(), including exact ties."""
    grid = np.arange(10001, dtype=np.float32) / np.float32(10000)
    p = np.asarray(native_probs, np.float32)
    require(
        p.ndim == 2
        and p.size
        and np.isfinite(p).all()
        and p.min() >= 0
        and p.max() <= 1
    )
    return np.bincount(np.searchsorted(grid, p.ravel(), side="left"), minlength=10001)
