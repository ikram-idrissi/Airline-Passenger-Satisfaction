"""Independent inference script.

    python predict.py                      # examples/passengers.json
    python predict.py my_passengers.json   # one passenger or a list
"""

import argparse
import json
from pathlib import Path

from src.config import ROOT
from src.inference import DISPLAY, load_model, predict


def main() -> None:
    """Read passengers from JSON and print one predicted class per passenger."""
    parser = argparse.ArgumentParser(description="Predict passenger satisfaction.")
    parser.add_argument(
        "file", nargs="?", type=Path, default=ROOT / "examples" / "passengers.json"
    )
    passengers = json.loads(parser.parse_args().file.read_text(encoding="utf-8"))
    if isinstance(passengers, dict):
        passengers = [passengers]
    model = load_model()
    for number, passenger in enumerate(passengers, 1):
        name = passenger.get("name", f"passenger {number}")
        print(f"{name}: {DISPLAY[predict(model, passenger)]}")


if __name__ == "__main__":
    main()
