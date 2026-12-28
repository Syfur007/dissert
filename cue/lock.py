import csv, collections

frames = list(csv.DictReader(open("manifests/frames.csv")))
groups = [{str(i)} for i in range(1, 30)]
pairs = list(csv.DictReader(open("analysis/geometry.csv")))
for r in pairs:
    l = [g for g in groups if g & {r["s"], r["t"]}]
    groups = [g for g in groups if g not in l] + [set.union(*l)]
assert sorted(map(len, groups)) == [1, 1, 1, 9, 17]
for f in frames:
    g = next(g for g in groups if f["sequence"] in g)
    f["component"] = min(map(int, g))
    f["role"] = {17: "fit", 9: "val", 1: "diag"}[len(g)]
byid = {r["id"]: r for r in frames}
assert len({r["pixels"] for r in frames}) == 612
assert len(byid) == 612 and all(
    byid[r["a"]]["role"] == byid[r["b"]]["role"] for r in pairs
)
with open("manifests/locked.csv", "w") as f:
    w = csv.DictWriter(f, fieldnames=frames[0])
    w.writeheader()
    w.writerows(frames)
print(collections.Counter(r["role"] for r in frames))
