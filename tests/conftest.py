"""Shared fixtures. Run every test with: python -m pytest"""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CATEGORIES, CONFIG, RATINGS
from src.data import load_split
from src.inference import load_model

BASE = CONFIG["reported_profile"]
PROFILES = {
    "reported": {},
    "wifi 5": {"Inflight wifi service": 5},
    "wifi 3": {"Inflight wifi service": 3},
    "wifi not applicable": {"Inflight wifi service": 0},
    "business travel": {"Type of Travel": "Business travel"},
    "all 5": dict.fromkeys(RATINGS, 5),
    "all 1": dict.fromkeys(RATINGS, 1),
    "Eco, male, disloyal": {"Class": "Eco", "Gender": "Male", "Customer Type": "disloyal Customer"},
    "Eco Plus, delayed": {"Class": "Eco Plus", "Departure Delay in Minutes": 45, "Arrival Delay in Minutes": 60},
    # Distinct positions: a swapped service would change the received values.
    "mixed ratings": {name: i % 6 for i, name in enumerate(RATINGS)},
}
PROFILES = {name: {**BASE, **changes} for name, changes in PROFILES.items()}


@pytest.fixture(scope="session")
def model():
    return load_model()


@pytest.fixture(scope="session")
def validation():
    return load_split("validation")


@pytest.fixture(params=PROFILES)
def profile(request):
    return PROFILES[request.param]


def encode_by_hand(passenger, column):
    """Expected value of one encoded feature, written without scikit-learn."""
    if column in passenger:
        return passenger[column]
    category, level = column.split("_", 1)
    assert level in CATEGORIES[category]
    return (passenger[category] == level) * 1
