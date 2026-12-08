"""Add fire-like hard negatives (and matching fire images) from the DS dataset.

Why: the CNNs trained on UAVs-FFDB + DeepFire call sunsets, sunrises, glowing clouds and
sun through trees "Fire" (about half of the no-fire images of the DSX challenge set).
Neither source dataset contains such no-fire scenes.

DS: Zhong, Liang, He, Yi - "DS and DSX: Multi-Scenario Fire Classification Datasets with a
Hard-Negative Confusor Challenge Set", Zenodo, doi:10.5281/zenodo.24358401, CC BY 4.0.
Download: powershell -File data/downloads/get_ds.ps1   (-> data/downloads/DS.zip)

What this script does (existing images and their train/val/test split are NOT changed):
1. Picks every DS no-fire image whose name marks a fire-like scene (sunset, sunrise,
   fire-coloured cloud, red sports car, lights) + random ordinary DS no-fire images, and the
   same number of random DS fire images (balanced, so "DS-looking photo" is not a shortcut).
2. Removes every picked image that is a byte-identical or near-duplicate (ImageNet
   embedding cosine >= 0.95) of a DSX image, so the DSX challenge test stays unseen, or of
   an image already in the project.
3. Groups near-duplicates inside the DS subset and makes a group-aware stratified
   70/15/15 split with the same functions as src/data_preprocessing.py.
4. Saves 224x224 copies to data/processed/images and appends the rows to splits.csv.

Run:  python scripts/add_ds_hard_negatives.py
Note: `python -m src.data_preprocessing` rebuilds splits.csv from UAVs-FFDB + DeepFire only;
run this script again afterwards to add DS back.
"""
import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from src import config as C  # noqa: E402
from src.data_preprocessing import compute_embeddings, dhash, save_processed, split_groups  # noqa: E402

ZIP = C.DATA_DIR / "downloads" / "DS.zip"
OUT_RAW = C.RAW_DIR / "ds"
DSX_DIR = C.RAW_DIR / "dsx"
HARD = re.compile(r"sun_set|sun_rise|fire_cloud|夕阳|晚霞|Sunrise|Sunset|红色跑车|light|lamp|glow", re.I)
N_ORDINARY_NOFIRE = 600      # ordinary DS forest/landscape no-fire images added as well
NEAR_DUP_COS = 0.95
CLUSTER_DIST = 0.08


def category(name: str) -> str:
    stem = name.rsplit(".", 1)[0]
    return (re.sub(r"[\d_\-\(\) ]+$", "", stem) or "number")[:40]


def main():
    rng = np.random.default_rng(C.SEED)
    base = pd.read_csv(C.SPLITS_CSV)
    if (base.source == "DS").any():
        raise SystemExit("splits.csv already contains DS rows - nothing to do.")

    # ---- 1. pick files from the archive
    z = zipfile.ZipFile(ZIP)
    names = [n for n in z.namelist() if not n.endswith("/")]
    nofire = [n for n in names if "/no_fire/" in n]
    fire = [n for n in names if "/fire/" in n]
    hard = [n for n in nofire if HARD.search(n.split("/")[-1])]
    ordinary = [n for n in nofire if n not in set(hard)]
    pick_nf = hard + list(rng.choice(ordinary, N_ORDINARY_NOFIRE, replace=False))
    pick_f = list(rng.choice(fire, len(pick_nf), replace=False))
    print(f"picked {len(hard)} fire-like + {N_ORDINARY_NOFIRE} ordinary no-fire, {len(pick_f)} fire")

    # ---- extract with ASCII file names (original name kept in ds_provenance.csv)
    OUT_RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, lst in ((0, pick_nf), (1, pick_f)):
        cls = "no_fire" if label == 0 else "fire"
        (OUT_RAW / cls).mkdir(exist_ok=True)
        for k, n in enumerate(sorted(lst)):
            ext = n.rsplit(".", 1)[-1].lower()
            dst = OUT_RAW / cls / f"ds_{cls}_{k:05d}.{ext}"
            if not dst.exists():
                with z.open(n) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f)
            rows.append(dict(path=dst.relative_to(C.ROOT).as_posix(), source="DS",
                             orig_class=category(n.split("/")[-1]) if label == 0 else "fire",
                             label=label, frame_no=-1, subset="DS/" + n.split("/")[0],
                             orig_name=n))
    df = pd.DataFrame(rows)

    # ---- inventory: corruption, size, MD5, dHash
    w, h, mode, bad, md5, dh = [], [], [], [], [], []
    for rel in df.path:
        p = C.ROOT / rel
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                im.load(); w.append(im.width); h.append(im.height); mode.append(im.mode); dh.append(dhash(im))
            bad.append(False)
        except Exception:
            w.append(np.nan); h.append(np.nan); mode.append(None); dh.append(None); bad.append(True)
        md5.append(hashlib.md5(p.read_bytes()).hexdigest())
    df["width"], df["height"], df["mode"], df["corrupt"], df["md5"], df["dhash"] = w, h, mode, bad, md5, dh
    report = {"picked_fire_like_nofire": len(hard), "picked_ordinary_nofire": N_ORDINARY_NOFIRE,
              "picked_fire": len(pick_f), "corrupted": int(df.corrupt.sum())}
    df = df[~df.corrupt].reset_index(drop=True)
    n0 = len(df)
    df = df.drop_duplicates("md5").reset_index(drop=True)
    report["duplicate_files_inside_DS_subset"] = n0 - len(df)

    # ---- 2. remove overlap with DSX (challenge test) and with the existing project images
    dsx = sorted(DSX_DIR.rglob("*.jpg"))
    dsx_md5 = {hashlib.md5(p.read_bytes()).hexdigest() for p in dsx}
    print("embeddings: DS subset", len(df), "| DSX", len(dsx), "| existing", len(base))
    e_ds = compute_embeddings(df.path.tolist())
    e_dsx = compute_embeddings([p.relative_to(C.ROOT).as_posix() for p in dsx])
    e_old = compute_embeddings(base.processed_path.tolist())
    max_dsx = (e_ds @ e_dsx.T).max(axis=1)
    max_old = (e_ds @ e_old.T).max(axis=1)
    drop_dsx = df.md5.isin(dsx_md5).values | (max_dsx >= NEAR_DUP_COS)
    drop_old = df.md5.isin(set(base.md5)).values | (max_old >= NEAR_DUP_COS)
    report["removed_overlap_with_DSX"] = int(drop_dsx.sum())
    report["removed_overlap_with_existing_images"] = int((drop_old & ~drop_dsx).sum())
    keep = ~(drop_dsx | drop_old)
    df, e_ds = df[keep].reset_index(drop=True), e_ds[keep]

    # ---- 3. group near-duplicates inside the DS subset, then group-aware split
    from sklearn.cluster import AgglomerativeClustering
    cl = AgglomerativeClustering(n_clusters=None, distance_threshold=CLUSTER_DIST,
                                 metric="cosine", linkage="average").fit_predict(e_ds)
    df["group_id"] = cl + int(base.group_id.max()) + 1
    df["split"] = split_groups(df).values
    assert df.groupby("group_id").split.nunique().max() == 1

    # ---- 4. processed 224x224 images + append to splits.csv
    df.index = range(len(base), len(base) + len(df))      # continues the file numbering
    df = save_processed(df)
    prov = df[["path", "orig_name", "orig_class", "label", "split"]]
    prov.to_csv(C.PROCESSED_DIR / "ds_provenance.csv", index=False, encoding="utf-8")
    shutil.copy(C.SPLITS_CSV, C.PROCESSED_DIR / "splits_before_ds.csv")
    out = pd.concat([base, df[base.columns]], ignore_index=True)
    assert out.groupby("group_id").split.nunique().max() == 1
    assert out.groupby("md5").split.nunique().max() == 1
    out.to_csv(C.SPLITS_CSV, index=False)

    report["added"] = int(len(df))
    report["added_by_split_and_label"] = {f"{s}_{'fire' if l else 'no_fire'}": int(v)
                                         for (s, l), v in df.groupby(["split", "label"]).size().items()}
    report["fire_like_categories_added"] = df[df.label == 0].orig_class.value_counts().head(15).to_dict()
    report["total_images_now"] = int(len(out))
    (C.OUTPUTS_DIR / "dataset_analysis").mkdir(parents=True, exist_ok=True)
    with open(C.OUTPUTS_DIR / "dataset_analysis" / "ds_addition.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
