"""Download the three public datasets into data/ and verify their SHA-256 checksums.

Run from the project root:  python scripts/download_data.py

Sources (all CC BY 4.0):
  * UAVs-FFDB (raw images)  https://data.mendeley.com/datasets/5m98kvdkyt/3
  * DeepFire                https://data.mendeley.com/datasets/gjmr63rz2r/1
  * Algerian Forest Fires   https://archive.ics.uci.edu/dataset/547/algerian+forest+fires+dataset

If an automatic download fails (Mendeley sometimes changes its storage links), open the
pages above in a browser, download the files manually and put them in data/downloads/
with the names listed in FILES; then run this script again: it extracts what it finds.
DeepFire is a .rar archive: extracting it needs `unar` / `unrar` / 7-Zip on your system
(macOS: `brew install unar`).
"""
import hashlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DL = ROOT / "data" / "downloads"
S3 = "https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com/"
MENDELEY = "https://data.mendeley.com/public-files/datasets/"

FILES = {  # name: (urls to try, sha256 or None, destination)
    "evening_fire.zip": ([S3 + "582cba21-6d9f-4b01-8cf4-842ffd83e8d0",
                          MENDELEY + "5m98kvdkyt/files/71c5d053-fcbc-411d-aabc-1d1769426257/file_downloaded"],
                         "9ff45057a37cc19c164409699e990f1ce37aa1867e4be5f2631268b25cfa20ab", "raw/uavs_ffdb/evening_fire"),
    "evening_forest.zip": ([S3 + "cd5092a9-8118-452f-b9b9-631a385eebbc",
                            MENDELEY + "5m98kvdkyt/files/22287e5d-6e68-4429-a8f8-f768224a66f3/file_downloaded"],
                           "d1abd67122ad53498e579ef7cf838917753dafbef3acefeb8d12428fc8e93849", "raw/uavs_ffdb/evening_forest"),
    "preevening_fire.zip": ([S3 + "0dd8d82c-2e95-4801-910a-930bf1a549b8",
                             MENDELEY + "5m98kvdkyt/files/810a9451-fab7-4cc7-9a78-159a834f8d88/file_downloaded"],
                            "3b9122c30bd202009136e38a19ffd5dddff040cd642529aee39554075ed4daca", "raw/uavs_ffdb/preevening_fire"),
    "preevening_forest.zip": ([S3 + "c953ed60-a65b-494e-b53c-d89c227ca1d9",
                               MENDELEY + "5m98kvdkyt/files/8a7d23f6-90d8-49d0-b5c1-31fbbc2936eb/file_downloaded"],
                              "f1ba139fd955ef83240537310ee58d8237c5a921cd4b9ebebd318b154f49cbbf", "raw/uavs_ffdb/preevening_forest"),
    "deepfire_Dataset.rar": ([S3 + "cb5ff1a4-0ed1-4258-ab7a-baa97c1f58c2",
                              MENDELEY + "gjmr63rz2r/files/2d2c5b94-dc78-4859-8063-0d27e013578b/file_downloaded"],
                             None, "raw/deepfire"),
    "algerian_forest_fires.zip": (["https://archive.ics.uci.edu/static/public/547/algerian+forest+fires+dataset.zip"],
                                  "9a8b34893cd99a91e0d04a1220356c48dcb2a4aa9767113bd6f26ed03b71b7b8", "environmental"),
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, urls):
    dst = DL / name
    if dst.exists():
        return dst
    for u in urls:
        try:
            print(f"downloading {name} ...")
            with urllib.request.urlopen(u, timeout=120) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f)
            return dst
        except Exception as e:
            print(f"  failed from {u[:60]}...: {e}")
            dst.unlink(missing_ok=True)
    return None


def extract_rar(src, out):
    for cmd in (["unar", "-q", "-f", "-o", str(out), str(src)], ["unrar", "x", "-o+", str(src), str(out) + "/"],
                ["7z", "x", "-y", f"-o{out}", str(src)]):
        if shutil.which(cmd[0]):
            subprocess.run(cmd, check=True)
            # the archive contains a top-level "Dataset" folder
            inner = out / "Dataset"
            if inner.exists():
                for p in inner.iterdir():
                    shutil.move(str(p), out / p.name)
                inner.rmdir()
            return True
    print("  no RAR extractor found (install unar / unrar / 7-Zip) - extract it manually into", out)
    return False


def main():
    DL.mkdir(parents=True, exist_ok=True)
    for name, (urls, digest, dest) in FILES.items():
        p = fetch(name, urls)
        if p is None:
            print(f"!! {name}: download it manually (see the docstring) into {DL}")
            continue
        if digest and sha256(p) != digest:
            sys.exit(f"!! checksum mismatch for {name}")
        out = ROOT / "data" / dest
        out.mkdir(parents=True, exist_ok=True)
        if name.endswith(".zip"):
            with zipfile.ZipFile(p) as z:
                z.extractall(out)
        else:
            extract_rar(p, out)
        print(f"ok {name} -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
