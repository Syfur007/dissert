"""Run only from a permitted provider. Default is metadata only."""

import hashlib, json, sys, shutil
from urllib.request import urlopen
from pathlib import Path


def main():
    with urlopen("https://zenodo.org/api/records/20284781", timeout=45) as response:
        info = json.load(response)
    if info["doi"] != "10.5281/zenodo.20284781" or info["access"]["files"] != "public":
        raise RuntimeError("Stop for record/access review")
    print(info["metadata"].get("rights"))
    for item in info["files"]:
        print(item["key"], item["size"], item["checksum"])
    if sys.argv[1:] != ["--authorized-download"]:
        return
    (f,) = [x for x in info["files"] if x["key"] == "Dataset.zip"]
    if not any(x.get("id") == "cc-by-4.0" for x in info["metadata"]["rights"]):
        raise RuntimeError("Check licence")
    if Path("Dataset.zip").exists() or shutil.disk_usage(".").free < f["size"] * 2:
        raise RuntimeError("Inspect local storage")
    tmp = Path("Dataset.zip.part")
    sha = hashlib.sha256()
    alg, checksum = f["checksum"].split(":")
    h = hashlib.new(alg, usedforsecurity=False)
    with (
        tmp.open("xb") as out,
        urlopen(
            "https://zenodo.org/records/20284781/files/Dataset.zip", timeout=90
        ) as res,
    ):
        while chunk := res.read(1048576):
            h.update(chunk)
            sha.update(chunk)
            out.write(chunk)
    if (
        tmp.stat().st_size != f["size"]
        or h.hexdigest() != checksum
        or sha.hexdigest()
        != "026a7b1e2ce9407e77b73373e999afcdbcbac776c5ac84c7944acf6285ed994d"
    ):
        raise RuntimeError("Quarantine download")
    tmp.rename("Dataset.zip")


if __name__ == "__main__":
    main()
