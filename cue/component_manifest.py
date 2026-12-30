"""Freeze a component-aware manifest after verifying the original study allocation."""

import collections
import hashlib
import json
from pathlib import Path

from study import require

SOURCE_HASH = "87e0fcb6bb9e95c33527b2239c03b70f6dab6662942ca88ce2e25d83ef4ca119"
ARCHIVE_HASH = "026a7b1e2ce9407e77b73373e999afcdbcbac776c5ac84c7944acf6285ed994d"


def frame_key(r):
    return "/".join((r["patient"], r["kind"], r["frame"]))


def finalize(m):
    roles = {}
    owner = {}
    keys = set()
    grouped = collections.defaultdict(list)
    for r in m["frames"]:
        p, g, role = r["patient"], r["group"], r["role"]
        require(
            roles.setdefault(("patient", p), role) == role
            and roles.setdefault(("group", g), role) == role
        )
        key = frame_key(r)
        require(key not in keys)
        keys.add(key)
        require((r["kind"] == "polyp") == (role in ("fit", "validation", "diagnostic")))
        h = r["pixel_hash"]
        require(owner.setdefault(h, (g, role)) == (g, role))
        grouped[h].append(r)
    retained = []
    removed = []
    quarantined = []
    for h, items in sorted(grouped.items()):
        items = sorted(items, key=frame_key)
        signatures = {(r["kind"], r.get("mask_pixels")) for r in items}
        if len(signatures) != 1:
            quarantined.extend(items)
            continue
        retained.append(items[0])
        removed.extend(items[1:])
    retained.sort(key=frame_key)
    counts = collections.Counter(r["role"] for r in retained)
    groups = {
        role: len({r["group"] for r in retained if r["role"] == role})
        for role in counts
    }
    require(set(counts) == {"fit", "validation", "diagnostic", "calibration", "alarm"})
    return dict(
        status="FROZEN_COMPONENT_MANIFEST",
        source_manifest=SOURCE_HASH,
        archive=ARCHIVE_HASH,
        synthetic=False,
        frames=retained,
        removed_duplicates=removed,
        quarantined_conflicts=quarantined,
        counts=dict(counts),
        groups=groups,
    )


def main(source, dest):
    p = Path(source)
    require(hashlib.sha256(p.read_bytes()).hexdigest() == SOURCE_HASH)
    out = finalize(json.loads(p.read_text()))
    target = Path(dest)
    target.mkdir(parents=True, exist_ok=False)
    body = json.dumps(out, sort_keys=True, separators=(",", ":")).encode()
    (target / "manifest.json").write_bytes(body)
    (target / "manifest.sha256").write_text(hashlib.sha256(body).hexdigest())
    print(
        out["counts"],
        out["groups"],
        "duplicates",
        len(out["removed_duplicates"]),
        "conflicts",
        len(out["quarantined_conflicts"]),
    )
    print(hashlib.sha256(body).hexdigest())


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
