"""Load config/config.yaml and expose the values shared by the project."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))

PATHS = {name: ROOT / relative for name, relative in CONFIG["paths"].items()}
SEED = CONFIG["random_state"]

DATA = CONFIG["data"]
TARGET = DATA["target"]
POSITIVE = DATA["positive_label"]
NEGATIVE = DATA["negative_label"]
CATEGORIES = DATA["categories"]
CONTINUOUS = DATA["continuous"]
RATINGS = DATA["ratings"]
FEATURE_ORDER = DATA["feature_order"]

NUMERIC = [name for name in FEATURE_ORDER if name in CONTINUOUS or name in RATINGS]
RAW_COLUMNS = NUMERIC + list(CATEGORIES)
