"""Hard-negative mining: add the unused DS no-fire images that the current model calls Fire.

Why: after scripts/add_ds_hard_negatives.py the model still called some no-fire scenes Fire,
e.g. sunbeams / sun glare through forest trees (Grad-CAM: the model looks at the bright sun).
The first DS subset was picked by file name (sunset, sunrise, ...). This second pass picks
by model error instead: every DS no-fire image not used yet is scored with the current best
model, and those with P(fire) >= MINE_P are added (classic hard-negative mining), together
with the same number of unused DS fire images (balanced classes).

Leakage rules are the same as in add_ds_hard_negatives.py: DSX near-duplicates removed,
near-duplicates of existing project images removed, group-aware 70/15/15 split, existing
images keep their split.

Run (after add_ds_hard_negatives.py):  python scripts/mine_ds_hard_negatives.py
"""
import hashlib
import io
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from src import config as C  # noqa: E402
from src.data_preprocessing import compute_embeddings, dhash, save_processed, split_groups  # noqa: E402
from src.fire_detection import load_image, load_model_and_config  # noqa: E402
from src.model_training import predict_probs  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_ds_hard_negatives import CLUSTER_DIST, NEAR_DUP_COS, ZIP, OUT_RAW, DSX_DIR, category  # noqa: E402

MINE_P = 0.2            # unused no-fire images with P(fire) >= this are "hard"
CHUNK = 512


def main():
    rng = np.random.default_rng(C.SEED + 1)
    base = pd.read_csv(C.SPLITS_CSV)
    prov_path = C.PROCESSED_DIR / "ds_provenance.csv"
    prov = pd.read_csv(prov_path)
    if (base.subset.astype(str).str.startswith("DS-mined")).any():
        raise SystemExit("splits.csv already contains mined DS rows - nothing to do.")
    used = set(prov.orig_name)

    z = zipfile.ZipFile(ZIP)
    names = [n for n in z.namelist() if not n.endswith("/")]
    nofire = [n for n in names if "/no_fire/" in n and n not in used]
    fire = [n for n in names if "/fire/" in n and n not in used]
    print(f"unused DS images: {len(nofire)} no-fire, {len(fire)} fire")

    # ---- 1. score every unused no-fire image with the current best model
    model, cfg = load_model_and_config()
    arch = cfg["architecture"]
    scores = np.zeros(len(nofire), dtype="float32")
    for s in range(0, len(nofire), CHUNK):
        X = []
        for n in nofire[s:s + CHUNK]:
            try:
                X.append(load_image(z.read(n)))
            except Exception:
                X.append(np.zeros((224, 224, 3), np.uint8))   # corrupt -> score 0, never picked
        scores[s:s + len(X)] = predict_probs(model, np.stack(X), arch)
        print(f"  scored {s + len(X)}/{len(nofire)}  hard so far {(scores[:s + len(X)] >= MINE_P).sum()}", flush=True)
    hard_idx = np.where(scores >= MINE_P)[0]
    pick_nf = [nofire[i] for i in hard_idx]
    pick_f = list(rng.choice(fire, len(pick_nf), replace=False))
    report = {"model_used_for_mining": arch, "mine_threshold": MINE_P,
              "unused_nofire_scored": len(nofire), "mined_nofire": len(pick_nf),
              "mined_nofire_called_fire_at_0.5": int((scores >= 0.5).sum()), "added_fire": len(pick_f)}

    # ---- extract (numbering continues after the existing DS files)
    rows = []
    for label, lst in ((0, pick_nf), (1, pick_f)):
        cls = "no_fire" if label == 0 else "fire"
        k0 = len(list((OUT_RAW / cls).glob("*")))
        for k, n in enumerate(sorted(lst)):
            ext = n.rsplit(".", 1)[-1].lower()
            dst = OUT_RAW / cls / f"ds_{cls}_{k0 + k:05d}.{ext}"
            with z.open(n) as src, open(dst, "wb") as f:
                shutil.copyfileobj(src, f)
            rows.append(dict(path=dst.relative_to(C.ROOT).as_posix(), source="DS",
                             orig_class=category(n.split("/")[-1]) if label == 0 else "fire",
                             label=label, frame_no=-1, subset="DS-mined/" + n.split("/")[0], orig_name=n))
    df = pd.DataFrame(rows)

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
    report["corrupted"] = int(df.corrupt.sum())
    df = df[~df.corrupt].drop_duplicates("md5").reset_index(drop=True)

    # ---- 2. no overlap with DSX or existing images
    dsx = sorted(DSX_DIR.rglob("*.jpg"))
    dsx_md5 = {hashlib.md5(p.read_bytes()).hexdigest() for p in dsx}
    e_ds = compute_embeddings(df.path.tolist())
    e_dsx = compute_embeddings([p.relative_to(C.ROOT).as_posix() for p in dsx])
    e_old = compute_embeddings(base.processed_path.tolist())
    drop_dsx = df.md5.isin(dsx_md5).values | ((e_ds @ e_dsx.T).max(axis=1) >= NEAR_DUP_COS)
    drop_old = df.md5.isin(set(base.md5)).values | ((e_ds @ e_old.T).max(axis=1) >= NEAR_DUP_COS)
    report["removed_overlap_with_DSX"] = int(drop_dsx.sum())
    report["removed_overlap_with_existing_images"] = int((drop_old & ~drop_dsx).sum())
    keep = ~(drop_dsx | drop_old)
    df, e_ds = df[keep].reset_index(drop=True), e_ds[keep]

    # ---- 3. group + split
    from sklearn.cluster import AgglomerativeClustering
    cl = AgglomerativeClustering(n_clusters=None, distance_threshold=CLUSTER_DIST,
                                 metric="cosine", linkage="average").fit_predict(e_ds)
    df["group_id"] = cl + int(base.group_id.max()) + 1
    df["split"] = split_groups(df).values

    # ---- 4. save
    df.index = range(len(base), len(base) + len(df))
    df = save_processed(df)
    shutil.copy(C.SPLITS_CSV, C.PROCESSED_DIR / "splits_before_mining.csv")
    pd.concat([prov, df[["path", "orig_name", "orig_class", "label", "split"]]]).to_csv(
        prov_path, index=False, encoding="utf-8")
    out = pd.concat([base, df[base.columns]], ignore_index=True)
    assert out.groupby("group_id").split.nunique().max() == 1
    assert out.groupby("md5").split.nunique().max() == 1
    out.to_csv(C.SPLITS_CSV, index=False)

    report["added"] = int(len(df))
    report["added_by_split_and_label"] = {f"{s}_{'fire' if l else 'no_fire'}": int(v)
                                         for (s, l), v in df.groupby(["split", "label"]).size().items()}
    report["mined_categories"] = df[df.label == 0].orig_class.value_counts().head(15).to_dict()
    report["total_images_now"] = int(len(out))
    with open(C.OUTPUTS_DIR / "dataset_analysis" / "ds_mining.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
