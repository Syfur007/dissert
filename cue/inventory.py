"""Private source-only preflight. No extraction, training or external data."""

from pathlib import Path
import sys, zipfile, re, io, hashlib, json
from collections import Counter
import numpy as np
from scipy.fft import dctn
from PIL import Image
from study import require, split
from measurement import support


def digest(b):
    return hashlib.sha256(b).hexdigest()


def index(z):
    entries = {}
    for e in z.infolist():
        name = e.filename.replace("\\", "/")
        require(not name.startswith("/") and ".." not in name.split("/"))
        match = re.search(
            r"(?:^|/)(Patient[0-9]+)/(Healthy|Polyp|BinaryMask)/([^/]+\.(?:jpg|jpeg|png))$",
            name,
            re.I,
        )
        if not match:
            continue
        patient, kind, frame = match.groups()
        key = (patient.lower(), kind.lower(), frame.lower())
        require(
            key not in entries and 0 < e.file_size <= 50000000 and not e.flag_bits & 1
        )
        entries[key] = e
    positive = {(p, f) for p, k, f in entries if k == "polyp"}
    require(positive == {(p, f) for p, k, f in entries if k == "binarymask"})
    return entries


def decode(z, e, mode):
    raw = z.read(e)
    with Image.open(io.BytesIO(raw)) as img:
        require(img.getexif().get(274, 1) == 1 and img.width * img.height <= 20000000)
        return np.asarray(img.convert(mode)), digest(raw)


def inspect(z, partition=split):
    entries = index(z)
    count = Counter((p, k) for p, k, f in entries)
    rows = [
        dict(id=p, positive=count[p, "polyp"], normal=count[p, "healthy"])
        for p in sorted({p for p, k, f in entries})
    ]
    roles = partition(rows)
    manifest = []
    seen = set()
    hashes = []

    def annotations():
        for (p, k, f), e in sorted(entries.items()):
            if k == "binarymask":
                continue
            x, h = decode(z, e, "RGB")
            px = digest(str(x.shape).encode() + x.tobytes())
            require(px not in seen)
            seen.add(px)
            low = Image.fromarray(x).convert("L").resize((32, 32))
            a = dctn(np.asarray(low), norm="ortho")[:8, :8]
            hashes.append(
                int.from_bytes(np.packbits(a > np.median(a)).tobytes(), "big")
            )
            role = "excluded" if k == "healthy" and count[p, "polyp"] else roles[p]
            item = dict(
                patient=p,
                frame=f,
                kind=k,
                role=role,
                sha256=h,
                pixel_hash=px,
                shape=x.shape,
            )
            manifest.append(item)
            if k == "polyp":
                y, item["mask_sha256"] = decode(z, entries[p, "binarymask", f], "L")
                yield p, f, y, x.shape[:2]

    sizes = support(rows, annotations(), partition)
    flags = []
    for i, h in enumerate(hashes):
        for j in range(i):
            d = (h ^ hashes[j]).bit_count()
            if d <= 6 and manifest[i]["patient"] != manifest[j]["patient"]:
                flags.append([i, j, d])
    return dict(
        status="REVIEW_REQUIRED",
        patients=dict(Counter(roles.values())),
        frames=manifest,
        area=sizes,
        review=flags,
    )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    with path.open("rb") as src:
        require(
            hashlib.file_digest(src, "sha256").hexdigest()
            == "026a7b1e2ce9407e77b73373e999afcdbcbac776c5ac84c7944acf6285ed994d"
        )
        src.seek(0)
        with zipfile.ZipFile(src) as z:
            result = inspect(z)
    with open("private-inventory.json", "x") as out:
        json.dump(result, out, sort_keys=True)
    print(result["status"], result["patients"], len(result["review"]))
