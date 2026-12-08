"""Add real "sunlight through trees" no-fire photos (and matching wildfire photos) from
Wikimedia Commons.

Why: the model called a photo of sunbeams through a forest "Fire" (P = 0.95; Grad-CAM on
the sun). Neither UAVs-FFDB, DeepFire nor DS contains such scenes in any number: of the 16
no-fire training images closest to that photo only one showed a sun in the trees. Hard-
negative mining from DS and a synthetic sun-glare augmentation lowered the score but did not
fix it, so real photos are needed.

Source: Wikimedia Commons categories (below). Only freely licensed files (CC0, public domain,
CC BY, CC BY-SA) are kept; file page, author and license are stored in
data/processed/commons_provenance.csv for attribution. Images are downloaded as 500 px
thumbnails.
Fire photos are taken from Commons wildfire categories so that "looks like a Commons photo"
cannot become a shortcut for "no fire". Commons wildfire categories also hold maps, burnt
aftermath and firefighting trucks, so a wildfire photo is kept only if its file title or
description mentions fire/flames/smoke and the current model gives P(fire) >= 0.5 (label-noise
filter). Same leakage rules as the DS scripts: DSX, existing images and the user check photos
in assets/user_checks are removed by MD5 + embedding near-duplicate test; group-aware split.

Run:  python scripts/add_commons_sunlight.py
"""
import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.parse
import urllib.error
import urllib.request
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

API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "ForestGuard-dataset-script/1.0 (research use)"}
NOFIRE_CATS = ["Sunlight through trees", "Crepuscular rays in forests", "Crepuscular rays"]
FIRE_CATS = ["Wildfires", "Wildfires in California", "Wildfires in the United States",
             "Forest fires", "Bushfires in Australia"]
FREE = re.compile(r"^(cc0|public domain|pd|cc by(-sa)?( \d\.\d)?|cc-by(-sa)?-\d\.\d)", re.I)
FIRE_WORDS = re.compile(r"fire|flame|blaze|burn|smoke|wildfire|bushfire", re.I)
OUT_RAW = C.RAW_DIR / "commons"
NEAR_DUP_COS = 0.95
CLUSTER_DIST = 0.08


def fetch(url, tries=6):
    """GET with polite back-off: Commons answers 429 when asked too fast."""
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            time.sleep(float(e.headers.get("Retry-After") or 0) or 5 * 2 ** attempt)
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(5 * 2 ** attempt)


def api(params):
    time.sleep(1.0)
    return json.loads(fetch(f"{API}?{urllib.parse.urlencode({**params, 'format': 'json', 'maxlag': 5})}"))


def list_files(cat):
    out, cont = [], {}
    while True:
        d = api({"action": "query", "generator": "categorymembers", "gcmtitle": f"Category:{cat}",
                 "gcmtype": "file", "gcmlimit": 50, "prop": "imageinfo",
                 "iiprop": "url|extmetadata|mime", "iiurlwidth": 500, **cont})
        for pg in d.get("query", {}).get("pages", {}).values():
            ii = (pg.get("imageinfo") or [{}])[0]
            md = ii.get("extmetadata", {})
            get = lambda k: re.sub(r"<[^>]+>", "", md.get(k, {}).get("value", "")).strip()
            out.append(dict(title=pg["title"], mime=ii.get("mime"), thumb=ii.get("thumburl"),
                            page=ii.get("descriptionurl"), license=get("LicenseShortName"),
                            artist=get("Artist")[:200], desc=get("ImageDescription")[:300], category=cat))
        if "continue" not in d:
            return out
        cont = {k: v for k, v in d["continue"].items()}


def download(rows, cls):
    (OUT_RAW / cls).mkdir(parents=True, exist_ok=True)
    kept = []
    for k, r in enumerate(rows):
        dst = OUT_RAW / cls / f"commons_{cls}_{k:05d}.jpg"
        if not dst.exists():
            try:
                dst.write_bytes(fetch(r["thumb"]))
            except Exception as e:
                print("  skip", r["title"], e)
            time.sleep(0.5)                       # be polite to the Commons servers
        if dst.exists():
            kept.append({**r, "path": dst.relative_to(C.ROOT).as_posix()})
    return kept


def candidates(cats, need_fire_words=False):
    seen, rows = set(), []
    for c in cats:
        for r in list_files(c):
            if r["title"] in seen or r["mime"] != "image/jpeg" or not r["thumb"]:
                continue
            if not FREE.match(r["license"] or ""):
                continue
            if need_fire_words and not FIRE_WORDS.search(r["title"] + " " + r["desc"]):
                continue
            seen.add(r["title"]); rows.append(r)
        print(f"  {c}: {len(rows)} usable so far", flush=True)
    return rows


def main():
    base = pd.read_csv(C.SPLITS_CSV)
    if (base.source == "Commons").any():
        raise SystemExit("splits.csv already contains Commons rows - nothing to do.")
    print("listing no-fire categories"); nf = download(candidates(NOFIRE_CATS), "no_fire")
    print("listing fire categories"); fi = download(candidates(FIRE_CATS, True), "fire")
    report = {"nofire_downloaded": len(nf), "fire_downloaded": len(fi)}

    rows = [dict(r, label=0) for r in nf] + [dict(r, label=1) for r in fi]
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

    # label-noise filter for the wildfire photos (maps, aftermath, trucks ...)
    model, cfg = load_model_and_config()
    p = predict_probs(model, np.stack([load_image(C.ROOT / q) for q in df.path]), cfg["architecture"])
    drop_fire = (df.label.values == 1) & (p < 0.5)
    report["fire_photos_dropped_no_visible_fire"] = int(drop_fire.sum())
    report["nofire_photos_called_fire_by_current_model"] = int(((df.label.values == 0) & (p >= 0.5)).sum())
    df = df[~drop_fire].reset_index(drop=True)

    # leakage: DSX, existing images, user check photos
    dsx = sorted((C.RAW_DIR / "dsx").rglob("*.jpg"))
    user = sorted((C.ROOT / "assets" / "user_checks").glob("*"))
    other_md5 = {hashlib.md5(q.read_bytes()).hexdigest() for q in dsx + user} | set(base.md5)
    e = compute_embeddings(df.path.tolist())
    e_other = compute_embeddings([q.relative_to(C.ROOT).as_posix() for q in dsx + user] + base.processed_path.tolist())
    drop = df.md5.isin(other_md5).values | ((e @ e_other.T).max(axis=1) >= NEAR_DUP_COS)
    report["removed_overlap_with_DSX_existing_or_user_checks"] = int(drop.sum())
    df, e = df[~drop].reset_index(drop=True), e[~drop]

    from sklearn.cluster import AgglomerativeClustering
    df["group_id"] = AgglomerativeClustering(n_clusters=None, distance_threshold=CLUSTER_DIST, metric="cosine",
                                             linkage="average").fit_predict(e) + int(base.group_id.max()) + 1
    df["source"] = "Commons"
    df["orig_class"] = np.where(df.label == 1, "wildfire", "sunlight_through_trees")
    df["frame_no"] = -1
    df["subset"] = "Commons/" + df.category
    df["split"] = split_groups(df).values

    df.index = range(len(base), len(base) + len(df))
    df = save_processed(df)
    shutil.copy(C.SPLITS_CSV, C.PROCESSED_DIR / "splits_before_commons.csv")
    df[["path", "title", "page", "license", "artist", "category", "label", "split"]].to_csv(
        C.PROCESSED_DIR / "commons_provenance.csv", index=False, encoding="utf-8")
    out = pd.concat([base, df[base.columns]], ignore_index=True)
    assert out.groupby("group_id").split.nunique().max() == 1
    assert out.groupby("md5").split.nunique().max() == 1
    out.to_csv(C.SPLITS_CSV, index=False)

    report["added"] = int(len(df))
    report["added_by_split_and_label"] = {f"{s}_{'fire' if l else 'no_fire'}": int(v)
                                         for (s, l), v in df.groupby(["split", "label"]).size().items()}
    report["licenses"] = df.license.value_counts().to_dict()
    report["total_images_now"] = int(len(out))
    with open(C.OUTPUTS_DIR / "dataset_analysis" / "commons_addition.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
