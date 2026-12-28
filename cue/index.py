import re, zipfile, io, hashlib, csv, collections
from PIL import Image
import numpy as np
from scipy.fft import dctn

sha = lambda b: hashlib.sha256(b).hexdigest()
z = zipfile.ZipFile("/tmp/clinic.zip")
groups = {
    i: g
    for a, b, g in [
        map(int, t)
        for t in re.findall(
            r"(\d+) to (\d+)\s*\|\s*(\d+)", open("protocol/groups.md").read()
        )
    ]
    for i in range(a, b + 1)
}
assert len(groups) == 612
rows = []
hits = []
for i, g in groups.items():
    x, y = [z.read(f"PNG/{folder}/{i}.png") for folder in ("Original", "Ground Truth")]
    a, b = [Image.open(io.BytesIO(t)) for t in [x, y]]
    assert a.size == b.size
    m = np.array(b.convert("L")) > 127
    assert m.any()
    d = dctn(np.array(a.convert("L").resize((32, 32))), norm="ortho")[:8, :8]
    h = int.from_bytes(np.packbits(d > np.median(d)).tobytes(), "big")
    px = sha(a.convert("RGB").tobytes())
    for j, k, _, _, _, p, q in rows:
        if (q ^ h).bit_count() <= 6 or px == p:
            hits.append((i, j, g, k, (q ^ h).bit_count(), px == p))
    rows.append((i, g, "pending", sha(x), sha(y), px, h))
print(
    collections.Counter(r[2] for r in rows),
    len(hits),
    [r for r in hits if r[2] != r[3]][:10],
    sum(r[-1] for r in hits),
)
for name, header, data in [
    ("frames", "id sequence role rgb mask pixels phash", rows),
    ("review", "a b seq_a seq_b distance identical", hits),
]:
    with open("manifests/" + name + ".csv", "w") as f:
        w = csv.writer(f)
        w.writerow(header.split())
        w.writerows(data)
