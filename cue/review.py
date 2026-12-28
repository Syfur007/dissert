import cv2 as c, numpy as np, csv, zipfile, functools

c.setNumThreads(1)
z = zipfile.ZipFile("/tmp/clinic.zip")


@functools.lru_cache(None)
def features(i):
    a = c.imdecode(np.frombuffer(z.read(f"PNG/Original/{i}.png"), np.uint8), 0)
    a = a[25:-25, 30:-30]
    k, d = c.SIFT_create().detectAndCompute(a, None)
    return np.float32([p.pt for p in k]), d, a


out = []
for r in csv.DictReader(open("manifests/review.csv")):
    a, b = r["a"], r["b"]
    p, x, u = features(a)
    q, y, v = features(b)
    good = [
        m
        for m, n in c.BFMatcher().knnMatch(x, y, k=2)
        if m.distance < 0.75 * n.distance
    ]
    n = 0
    if len(good) >= 4:
        _, mask = c.findHomography(
            np.array([p[m.queryIdx] for m in good]),
            np.array([q[m.trainIdx] for m in good]),
            c.RANSAC,
            3,
        )
        if mask is not None:
            n = int(mask.sum())
    out.append(
        [
            a,
            b,
            r["seq_a"],
            r["seq_b"],
            len(good),
            n,
            np.corrcoef(u.flatten(), v.flatten())[0, 1],
        ]
    )
with open("analysis/geometry.csv", "w") as f:
    csv.writer(f).writerows([["a", "b", "s", "t", "matches", "inliers", "corr"]] + out)
for same in [True, False]:
    sub = [r for r in out if (r[2] == r[3]) == same]
    print(len(sub), sum(r[5] >= 8 for r in sub), sorted(sub, key=lambda r: -r[5])[:3])
