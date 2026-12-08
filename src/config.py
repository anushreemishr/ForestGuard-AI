"""Central configuration for ForestGuard AI.

All paths are relative to the project root so the project runs from any folder.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_IMG_DIR = PROCESSED_DIR / "images"
ENV_DIR = DATA_DIR / "environmental"
MODELS_DIR = ROOT / "models"
CANDIDATES_DIR = MODELS_DIR / "candidates"
OUTPUTS_DIR = ROOT / "outputs"
DOCS_DIR = ROOT / "docs"

INVENTORY_CSV = PROCESSED_DIR / "inventory.csv"
SPLITS_CSV = PROCESSED_DIR / "splits.csv"

IMG_SIZE = 224          # every candidate CNN is used at 224x224 (their ImageNet size)
CLASS_NAMES = ["No Fire", "Fire"]   # index 0 = No Fire, index 1 = Fire
SEED = 42

# Raw UAVs-FFDB folder -> binary label (1 = Fire)
UAV_CLASS_MAP = {
    "preevening_fire": ("Pre-Evening Fire Incident", 1),
    "evening_fire": ("Evening Fire Incident", 1),
    "preevening_forest": ("Pre-evening Forest condition", 0),
    "evening_forest": ("Evening Forest condition", 0),
}
DEEPFIRE_CLASS_MAP = {"fire": 1, "nofire": 0}

ENV_CSV = ENV_DIR / "Algerian_forest_fires_dataset_UPDATE.csv"
