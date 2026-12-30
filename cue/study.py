"""Metadata only. No trainer or network side effects."""

import hashlib, json, itertools, sys
from pathlib import Path
import numpy as np

H = lambda x: hashlib.sha256(x.encode()).hexdigest()


def require(cond):
    if not cond:
        raise ValueError("Eligibility or completeness check failed")


def split(rows):
    require(len(rows) == len({r["id"] for r in rows}) == 455)
    require(
        all(
            type(r["positive"]) is int
            and type(r["normal"]) is int
            and min(r["positive"], r["normal"]) >= 0
            and r["id"].strip()
            for r in rows
        )
    )
    require(
        sum(r["positive"] for r in rows) == 432
        and sum(r["normal"] for r in rows) == 7749
    )
    neg = [r for r in rows if not r["positive"]]
    require(sum(r["normal"] for r in neg) == 4802 and all(r["normal"] for r in neg))
    roles = {}
    for subset, key, quota in [
        (
            [r for r in rows if r["positive"]],
            "positive",
            {"fit": 122, "validation": 25, "diagnostic": 40},
        ),
        (neg, "normal", {"calibration": 68, "alarm": 200}),
    ]:
        require(len(subset) == sum(quota.values()))
        # Systematic proportional allocation along the frame-count distribution
        ordered = sorted(subset, key=lambda r: (r[key], H("cue-study-v1/" + r["id"])))
        slots = sorted(((i + 0.5) / n, k) for k, n in quota.items() for i in range(n))
        for r, (_, role) in zip(ordered, slots):
            roles[r["id"]] = role
    return roles


def matrix():
    return [
        dict(
            id=f"far-{a}-{p}-{s}",
            arm=a,
            photo=p,
            seed=s,
            status="BLOCKED",
            provider=None,
        )
        for a, p, s in itertools.product(
            ["rgb", "ycc", "split", "grb"], ["base", "photo"], [42, 137, 2026]
        )
    ]


def operating_point(hist, patients=68):
    # Rows are patients. Histogram of native background probabilities rounded up to 1e-4.
    h = np.asarray(hist, float)
    require(
        h.shape == (patients, 10001)
        and np.isfinite(h).all()
        and (h >= 0).all()
        and (h.sum(1) > 0).all()
    )
    rates = (h / h.sum(1, keepdims=True)).mean(0)
    fpr = np.r_[np.cumsum(rates[:0:-1])[::-1], 0]
    i = np.flatnonzero(fpr <= 0.01 + 1e-12)[0]
    return i / 10000, float(fpr[i])


def alarm(peaks, threshold):
    require(
        len(peaks) == 200
        and all(
            len(v) and np.isfinite(v).all() and min(v) >= 0 and max(v) <= 1
            for v in peaks.values()
        )
    )
    return np.mean([max(v) > threshold for v in peaks.values()])


def paired(diff):
    d = np.asarray(diff, float)
    require(d.ndim == 2 and d.shape[1] == 3 and len(d) >= 10 and np.isfinite(d).all())
    g = np.random.default_rng(20261228)
    a = g.integers(len(d), size=(10000, len(d)))
    b = g.integers(3, size=(10000, 3))
    ci = lambda z: np.quantile(z, [0.025, 0.975]).tolist()
    return dict(
        mean=d.mean(),
        seeds=d.mean(0).tolist(),
        crossed=ci(d[a[:, :, None], b[:, None, :]].mean((1, 2))),
        conditional=ci(d[a].mean((1, 2))),
        min_delete_one=((d.sum() - d.sum(1)) / (3 * (len(d) - 1))).min(),
    )


def test():
    rows = [
        dict(
            id=str(i),
            positive=(2 + (i < 58)) if i < 187 else 0,
            normal=(15 + (i < 142)) if i < 187 else 17 + (i < 433),
        )
        for i in range(455)
    ]
    s = split(rows)
    assert s == split(rows[::-1])
    assert len({r["id"] for r in matrix()}) == 24
    h = np.zeros((68, 10001))
    h[:, 2500] = 99
    h[:, 9000] = 1
    assert operating_point(h)[0] == 0.25
    assert (
        alarm({i: [0.25, 0.26 if i == 0 else 0.1] for i in range(200)}, 0.25) == 0.005
    )
    assert paired(np.ones((40, 3)))["crossed"] == [1, 1]
    for op in (
        lambda: split(rows[:-1] + [rows[0]]),
        lambda: paired(np.zeros((9, 3))),
        lambda: operating_point(h[:-1]),
        lambda: alarm({}, 0.2),
    ):
        try:
            op()
        except ValueError:
            continue
        raise AssertionError()
    print("9 synthetic checks passed")


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    elif sys.argv[1] == "matrix":
        print(json.dumps(matrix(), indent=2))
    elif sys.argv[1] == "candidate":
        print(
            json.dumps(split(json.loads(Path(sys.argv[2]).read_text())), sort_keys=True)
        )
    else:
        raise SystemExit("test | matrix | candidate counts.json")
