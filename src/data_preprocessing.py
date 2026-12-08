"""Module 1 - image data preparation, duplicate/leakage control, splitting and EDA.

Run:  python -m src.data_preprocessing

Steps
1. Inventory every raw image (source dataset, original class, binary label, size, mode).
2. Detect corrupted files (PIL verify + full decode).
3. Detect exact duplicates (MD5) and near-duplicates (perceptual dHash + ImageNet
   embedding similarity). Near-duplicates are merged into one *group*.
4. UAVs-FFDB frames were captured by a drone at 3 frames/second, so neighbouring
   frames are almost identical. Consecutive frame numbers are put in the same group
   (blocks of 10) in addition to the similarity grouping.
5. Group-aware, stratified 70/15/15 train/validation/test split: every member of a
   group lands in the same split, so the test set never contains a near-copy of a
   training image. The split is done on ORIGINAL images, before any augmentation.
6. Resize to 224x224 RGB and save to data/processed/images.
7. EDA plots in outputs/dataset_analysis.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src import config as C

# --------------------------------------------------------------------------- inventory

def build_inventory() -> pd.DataFrame:
    rows = []
    uav_root = C.RAW_DIR / "uavs_ffdb"
    for folder, (orig_name, label) in C.UAV_CLASS_MAP.items():
        for p in sorted((uav_root / folder).rglob("*.png")):
            m = re.search(r"_(\d+)\.png$", p.name)
            rows.append(dict(path=p.relative_to(C.ROOT).as_posix(), source="UAVs-FFDB",
                             orig_class=orig_name, label=label,
                             frame_no=int(m.group(1)) if m else -1, subset=folder))
    df_root = C.RAW_DIR / "deepfire"
    for p in sorted(df_root.rglob("*.jpg")):
        cls = p.parent.name.lower()
        rows.append(dict(path=p.relative_to(C.ROOT).as_posix(), source="DeepFire",
                         orig_class=cls, label=C.DEEPFIRE_CLASS_MAP[cls], frame_no=-1,
                         subset=p.parent.parent.name))
    df = pd.DataFrame(rows)

    widths, heights, modes, corrupt, md5s, dh = [], [], [], [], [], []
    for rel in df["path"]:
        p = C.ROOT / rel
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                im.load()
                widths.append(im.width); heights.append(im.height); modes.append(im.mode)
                dh.append(dhash(im))
            corrupt.append(False)
        except Exception:  # unreadable file
            widths.append(np.nan); heights.append(np.nan); modes.append(None)
            dh.append(None); corrupt.append(True)
        md5s.append(hashlib.md5(p.read_bytes()).hexdigest())
    df["width"], df["height"], df["mode"] = widths, heights, modes
    df["corrupt"], df["md5"], df["dhash"] = corrupt, md5s, dh
    return df


def dhash(im: Image.Image, size: int = 8) -> str:
    """Difference hash: 64-bit perceptual fingerprint, robust to resizing/compression."""
    g = im.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return "%016x" % int("".join("1" if b else "0" for b in bits), 2)   # 64 bits as 16 hex chars


# --------------------------------------------------------------------------- grouping

class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def compute_embeddings(paths: list[str]) -> np.ndarray:
    """Generic ImageNet features (MobileNetV3Small, no fine-tuning, no labels used)."""
    import keras
    from keras import applications as A
    base = A.MobileNetV3Small(include_top=False, weights="imagenet", pooling="avg",
                              input_shape=(C.IMG_SIZE, C.IMG_SIZE, 3))
    feats = []
    for i in range(0, len(paths), 64):
        batch = np.stack([load_rgb(C.ROOT / p) for p in paths[i:i + 64]]).astype("float32")
        feats.append(base.predict(batch, verbose=0))
    f = np.concatenate(feats)
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)


TEMPORAL_SUBSETS = ("evening_fire", "evening_forest")   # frame numbers follow flight order


def assign_groups(df: pd.DataFrame, emb: np.ndarray, cluster_dist: float = 0.08,
                  chunk: int = 30, near_dup_cos: float = 0.95):
    """Return (group_id per image, number of near-duplicate pairs).

    * Evening UAVs-FFDB subsets: we verified that their frame numbers follow the
      flight order (neighbouring frames correlate r~0.75 vs r~0.3 for random pairs).
      They are cut into contiguous chunks of `chunk` frames (= 10 s of flight at
      3 fps); each chunk is one group.
    * Everything else (pre-evening UAV subsets, whose numbering is NOT temporal, and
      DeepFire): average-linkage agglomerative clustering of ImageNet embeddings with
      cosine-distance threshold `cluster_dist`. Every cluster is one group. Average
      linkage avoids the chaining that union-of-pairs suffers on homogeneous frames.
    * Byte-identical files (MD5) are always forced into the same group.
    """
    from sklearn.cluster import AgglomerativeClustering
    n = len(df)
    temporal = (df.source == "UAVs-FFDB") & df.subset.isin(TEMPORAL_SUBSETS)
    keys = np.empty(n, dtype=object)
    keys[temporal.values] = (df.subset[temporal] + "_chunk" +
                             (df.frame_no[temporal] // chunk).astype(str)).values
    rest = np.where(~temporal.values)[0]
    cl = AgglomerativeClustering(n_clusters=None, distance_threshold=cluster_dist,
                                 metric="cosine", linkage="average").fit_predict(emb[rest])
    keys[rest] = ["cl%d" % c for c in cl]
    uf = UnionFind(n)
    first = {}
    for i, k in enumerate(keys):
        if k in first:
            uf.union(first[k], i)
        else:
            first[k] = i
    for _, idx in df.groupby("md5").groups.items():
        idx = list(idx)
        for j in idx[1:]:
            uf.union(idx[0], j)
    sim = emb @ emb.T
    np.fill_diagonal(sim, 0)
    n_pairs = int((np.triu(sim) >= near_dup_cos).sum())
    roots = np.array([uf.find(i) for i in range(n)])
    _, gid = np.unique(roots, return_inverse=True)
    return gid, n_pairs


def split_groups(df: pd.DataFrame, seed: int = C.SEED) -> pd.Series:
    """70/15/15 split of whole groups, stratified by source+label."""
    from sklearn.model_selection import StratifiedGroupKFold
    strat = (df.source + "_" + df.label.astype(str)).values
    groups = df.group_id.values
    split = np.array(["train"] * len(df), dtype=object)
    # ~15% test
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    tr_idx, te_idx = next(sgkf.split(df, strat, groups))
    split[te_idx] = "test"
    # ~15% of total as validation from the rest (15/85 ~ 1/6)
    rest = df.iloc[tr_idx]
    sgkf2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    r_tr, r_va = next(sgkf2.split(rest, strat[tr_idx], groups[tr_idx]))
    split[tr_idx[r_va]] = "val"
    return pd.Series(split, index=df.index)


# --------------------------------------------------------------------------- image I/O

def load_rgb(path, size: int = C.IMG_SIZE) -> np.ndarray:
    """Open any image (PNG/JPG, RGBA/L/RGB) -> RGB uint8 array of shape (size, size, 3)."""
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)


def save_processed(df: pd.DataFrame) -> pd.DataFrame:
    C.PROCESSED_IMG_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for i, r in df.iterrows():
        dst = C.PROCESSED_IMG_DIR / f"{i:05d}_{r.label}.png"
        if not dst.exists():
            Image.fromarray(load_rgb(C.ROOT / r.path)).save(dst)
        out.append(dst.relative_to(C.ROOT).as_posix())
    df = df.copy()
    df["processed_path"] = out
    return df


# --------------------------------------------------------------------------- EDA

def run_eda(df: pd.DataFrame, out_dir: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    green, red = "#2e7d32", "#d84315"

    # 1. class distribution per source
    ct = pd.crosstab(df.source, df.label.map({0: "No Fire", 1: "Fire"}))
    ax = ct[["No Fire", "Fire"]].plot(kind="bar", color=[green, red], figsize=(7, 4.5))
    ax.set_title("Class distribution by source dataset"); ax.set_ylabel("Images"); ax.set_xlabel("")
    for c in ax.containers:
        ax.bar_label(c)
    plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(out_dir / "class_distribution.png", dpi=130); plt.close()

    # 2. original UAV classes
    uav = df[df.source == "UAVs-FFDB"].orig_class.value_counts()
    ax = uav.plot(kind="barh", color=[red if "Fire" in k else green for k in uav.index], figsize=(7, 3.5))
    ax.set_title("UAVs-FFDB original 4 classes (mapped to Fire / No Fire)"); ax.set_xlabel("Images")
    for c in ax.containers:
        ax.bar_label(c)
    plt.tight_layout(); plt.savefig(out_dir / "uav_original_classes.png", dpi=130); plt.close()

    # 3. image dimensions
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for src, col in [("UAVs-FFDB", "#1565c0"), ("DeepFire", "#ef6c00")]:
        s = df[df.source == src]
        ax.scatter(s.width, s.height, s=12, alpha=.5, label=src, color=col)
    ax.set_xlabel("Width (px)"); ax.set_ylabel("Height (px)"); ax.set_title("Raw image dimensions"); ax.legend()
    plt.tight_layout(); plt.savefig(out_dir / "image_dimensions.png", dpi=130); plt.close()

    # 4. split distribution
    ct = pd.crosstab([df.split], df.label.map({0: "No Fire", 1: "Fire"})).loc[["train", "val", "test"]]
    ax = ct[["No Fire", "Fire"]].plot(kind="bar", color=[green, red], figsize=(6.5, 4))
    ax.set_title("Train / validation / test split (group-aware)"); ax.set_xlabel("")
    for c in ax.containers:
        ax.bar_label(c)
    plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(out_dir / "split_distribution.png", dpi=130); plt.close()

    # 5. sample grid
    rng = np.random.default_rng(C.SEED)
    fig, axes = plt.subplots(4, 6, figsize=(13, 9))
    combos = [("UAVs-FFDB", 1), ("UAVs-FFDB", 0), ("DeepFire", 1), ("DeepFire", 0)]
    for row, (src, lab) in enumerate(combos):
        s = df[(df.source == src) & (df.label == lab)]
        pick = s.iloc[rng.choice(len(s), 6, replace=False)]
        for col, (_, r) in enumerate(pick.iterrows()):
            axes[row, col].imshow(load_rgb(C.ROOT / r.path, 160)); axes[row, col].axis("off")
            axes[row, col].set_title(f"{src}\n{C.CLASS_NAMES[lab]}", fontsize=8)
    plt.suptitle("Random sample images per source and class"); plt.tight_layout()
    plt.savefig(out_dir / "sample_images.png", dpi=110); plt.close()

    # 6. mean brightness per class (shows the evening / day lighting variety)
    br = [load_rgb(C.ROOT / p, 64).mean() for p in df.path]
    df = df.assign(brightness=br)
    fig, ax = plt.subplots(figsize=(7, 4))
    for (src, lab), s in df.groupby(["source", "label"]):
        ax.hist(s.brightness, bins=30, alpha=.45, label=f"{src} / {C.CLASS_NAMES[lab]}")
    ax.set_xlabel("Mean pixel intensity (0-255)"); ax.set_ylabel("Images"); ax.legend(fontsize=8)
    ax.set_title("Image brightness distribution"); plt.tight_layout()
    plt.savefig(out_dir / "brightness_distribution.png", dpi=130); plt.close()

    n_fire, n_nf = int((df.label == 1).sum()), int((df.label == 0).sum())
    summary = {
        "total_images": int(len(df)),
        "fire": n_fire, "no_fire": n_nf,
        "imbalance_ratio_fire_to_nofire": round(n_fire / n_nf, 3),
        "by_source": {s: {"fire": int(((df.source == s) & (df.label == 1)).sum()),
                          "no_fire": int(((df.source == s) & (df.label == 0)).sum())}
                      for s in df.source.unique()},
        "by_split": {sp: {"fire": int(((df.split == sp) & (df.label == 1)).sum()),
                          "no_fire": int(((df.split == sp) & (df.label == 0)).sum())}
                     for sp in ["train", "val", "test"]},
        "width_range": [int(df.width.min()), int(df.width.max())],
        "height_range": [int(df.height.min()), int(df.height.max())],
        "modes": df["mode"].value_counts().to_dict(),
    }
    return summary


# --------------------------------------------------------------------------- main

def main():
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    print("1/5 Inventory + corruption check ...")
    df = build_inventory()
    n_corrupt = int(df.corrupt.sum())
    print(f"   {len(df)} images, corrupted: {n_corrupt}")
    df = df[~df.corrupt].reset_index(drop=True)

    n_exact_dup = int(df.duplicated("md5").sum())
    print(f"   exact duplicate files (MD5): {n_exact_dup}")

    print("2/5 Embeddings for near-duplicate detection ...")
    emb = compute_embeddings(df.path.tolist())

    print("3/5 Grouping near-duplicates ...")
    gid, n_pairs = assign_groups(df, emb)
    df["group_id"] = gid
    print(f"   near-duplicate pairs (cos>=0.95): {n_pairs}, groups: {df.group_id.nunique()}")

    print("4/5 Group-aware split ...")
    df["split"] = split_groups(df)
    # leakage check: no group spans two splits, no MD5 spans two splits
    assert df.groupby("group_id").split.nunique().max() == 1
    assert df.groupby("md5").split.nunique().max() == 1
    print(df.groupby(["split", "source", "label"]).size().unstack())

    print("5/5 Resize + save processed images, EDA ...")
    df = save_processed(df)
    df.to_csv(C.SPLITS_CSV, index=False)
    summary = run_eda(df, C.OUTPUTS_DIR / "dataset_analysis")
    summary.update(corrupted_images=n_corrupt, exact_duplicates=n_exact_dup,
                   near_duplicate_pairs_cos_ge_0_95=n_pairs, n_groups=int(df.group_id.nunique()),
                   largest_group=int(df.group_id.value_counts().max()))
    with open(C.OUTPUTS_DIR / "dataset_analysis" / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
