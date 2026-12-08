"""Dataset loading, class mapping, preprocessing, corruption and leakage checks."""
import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import config as C
from src.data_preprocessing import dhash, load_rgb
from src.fire_detection import load_image


@pytest.fixture(scope="module")
def splits():
    assert C.SPLITS_CSV.exists(), "run `python -m src.data_preprocessing` first"
    return pd.read_csv(C.SPLITS_CSV)


def test_dataset_loaded_with_expected_counts(splits):
    assert len(splits) == 11014           # 3,543 UAVs-FFDB + DeepFire, 6,310 DS, 1,161 Wikimedia Commons
    counts = splits.groupby(["source", "label"]).size().to_dict()
    assert counts[("UAVs-FFDB", 1)] == 1145 and counts[("UAVs-FFDB", 0)] == 498
    assert counts[("DeepFire", 1)] == 950 and counts[("DeepFire", 0)] == 950
    assert counts[("DS", 1)] == 3198 and counts[("DS", 0)] == 3112
    assert counts[("Commons", 1)] == 200 and counts[("Commons", 0)] == 961


def test_dsx_challenge_images_not_in_training_data(splits):
    """DSX is a test-only challenge set: none of its files may appear in splits.csv."""
    import hashlib
    dsx = sorted((C.RAW_DIR / "dsx").rglob("*.jpg"))
    if not dsx:
        pytest.skip("DSX images not downloaded")
    dsx_md5 = {hashlib.md5(p.read_bytes()).hexdigest() for p in dsx}
    assert not dsx_md5 & set(splits.md5)


def test_class_mapping(splits):
    assert C.CLASS_NAMES == ["No Fire", "Fire"]
    uav = splits[splits.source == "UAVs-FFDB"]
    assert set(uav[uav.label == 1].orig_class) == {"Pre-Evening Fire Incident", "Evening Fire Incident"}
    assert set(uav[uav.label == 0].orig_class) == {"Pre-evening Forest condition", "Evening Forest condition"}
    df = splits[splits.source == "DeepFire"]
    assert (df[df.orig_class == "fire"].label == 1).all() and (df[df.orig_class == "nofire"].label == 0).all()


def test_no_corrupted_images_kept(splits):
    assert not splits.corrupt.any()


def test_split_proportions(splits):
    frac = splits.split.value_counts(normalize=True)
    assert 0.65 <= frac["train"] <= 0.75
    assert 0.10 <= frac["val"] <= 0.20 and 0.10 <= frac["test"] <= 0.20
    for sp in ["train", "val", "test"]:   # both classes and every source in every split
        s = splits[splits.split == sp]
        assert s.label.nunique() == 2 and s.source.nunique() == splits.source.nunique()


def test_no_group_leakage(splits):
    assert splits.groupby("group_id").split.nunique().max() == 1


def test_no_exact_duplicate_across_splits(splits):
    assert splits.groupby("md5").split.nunique().max() == 1


def test_no_image_in_two_splits(splits):
    assert splits.path.is_unique and splits.processed_path.is_unique


def test_processed_images_exist_and_are_224_rgb(splits):
    if not (C.ROOT / splits.processed_path.iloc[0]).exists():
        pytest.skip("processed images not present (lite package)")
    for p in splits.processed_path.sample(25, random_state=0):
        with Image.open(C.ROOT / p) as im:
            assert im.size == (224, 224) and im.mode == "RGB"


def test_load_rgb_converts_rgba_and_grayscale(tmp_path):
    for mode in ["RGBA", "L", "P"]:
        p = tmp_path / f"x_{mode}.png"
        Image.new(mode, (300, 200)).save(p)
        a = load_rgb(p)
        assert a.shape == (224, 224, 3) and a.dtype == np.uint8


def test_load_image_from_bytes_and_rejects_non_image():
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (200, 50, 10)).save(buf, format="JPEG")
    assert load_image(buf.getvalue()).shape == (224, 224, 3)
    with pytest.raises(ValueError):
        load_image(b"this is not an image")


def test_dhash_is_resize_robust():
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)).resize((640, 480))
    h1, h2 = dhash(im), dhash(im.resize((320, 240)))
    diff = bin(int(h1, 16) ^ int(h2, 16)).count("1")
    assert diff <= 6
