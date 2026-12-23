"""Read the Excel workbooks with the standard library (no Excel dependency)."""

from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

import pandas as pd

from .config import CATEGORIES, PATHS, POSITIVE, RAW_COLUMNS, TARGET

_MAIN_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PKG_REL_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def _column_index(cell_reference: str) -> int:
    """Convert an Excel cell address (for example, C12) to a zero-based index."""
    letters = "".join(ch for ch in cell_reference if ch.isalpha())
    index = 0
    for letter in letters.upper():
        index = index * 26 + ord(letter) - ord("A") + 1
    return index - 1


def _first_sheet_path(book: zipfile.ZipFile) -> str:
    """Resolve the first worksheet path, including workbooks with renamed tabs."""
    workbook = ET.fromstring(book.read("xl/workbook.xml"))
    sheet = workbook.find(f"{_MAIN_NS}sheets/{_MAIN_NS}sheet")
    if sheet is None:
        raise ValueError("Le classeur ne contient aucune feuille.")
    relationship_id = sheet.attrib[f"{_REL_NS}id"]
    relationships = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
    for relationship in relationships.findall(f"{_PKG_REL_NS}Relationship"):
        if relationship.attrib.get("Id") == relationship_id:
            target = relationship.attrib["Target"].lstrip("/")
            return target if target.startswith("xl/") else f"xl/{target}"
    raise ValueError("Impossible de localiser la première feuille du classeur.")


def read_xlsx(path: Path) -> pd.DataFrame:
    """Read the first worksheet of an XLSX using Python's standard library.

    This avoids requiring an Excel application or an XLSX-specific reader.
    The project's provided files use ordinary values (not formulas).
    """
    with zipfile.ZipFile(path) as book:
        shared_strings: list[str] = []
        try:
            shared_root = ET.fromstring(book.read("xl/sharedStrings.xml"))
            for item in shared_root.findall(f"{_MAIN_NS}si"):
                shared_strings.append(
                    "".join(node.text or "" for node in item.iter(f"{_MAIN_NS}t"))
                )
        except KeyError:
            pass

        sheet_root = ET.fromstring(book.read(_first_sheet_path(book)))
        sheet_data = sheet_root.find(f"{_MAIN_NS}sheetData")
        if sheet_data is None:
            raise ValueError(f"Aucune donnée trouvée dans {path.name}.")

        rows: list[list[Any]] = []
        for row_element in sheet_data.findall(f"{_MAIN_NS}row"):
            row_values: list[Any] = []
            for cell in row_element.findall(f"{_MAIN_NS}c"):
                index = _column_index(cell.attrib["r"])
                while len(row_values) <= index:
                    row_values.append(None)
                kind = cell.attrib.get("t")
                if kind == "inlineStr":
                    value: Any = "".join(
                        node.text or "" for node in cell.iter(f"{_MAIN_NS}t")
                    )
                else:
                    value_node = cell.find(f"{_MAIN_NS}v")
                    value = value_node.text if value_node is not None else None
                    if value is not None and kind == "s":
                        value = shared_strings[int(value)]
                    elif value is not None and kind == "b":
                        value = value == "1"
                    elif value is not None and kind not in {"str", "s", "b"}:
                        try:
                            number = float(value)
                            value = int(number) if number.is_integer() else number
                        except ValueError:
                            pass
                row_values[index] = value
            rows.append(row_values)

    if len(rows) < 2:
        raise ValueError(f"Le fichier {path.name} ne contient aucune ligne de données.")
    headers = [str(value).strip() if value is not None else "" for value in rows[0]]
    if not all(headers) or len(headers) != len(set(headers)):
        raise ValueError(f"En-têtes vides ou dupliqués dans {path.name}.")
    records = [row + [None] * (len(headers) - len(row)) for row in rows[1:]]
    frame = pd.DataFrame(records, columns=headers)
    # Restore numeric columns from their XLSX scalar values; categorical labels
    # and the target remain text. Fail loudly on a malformed numeric field.
    for column in frame.columns.difference(list(CATEGORIES) + [TARGET]):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame


def load_xy(split: str, scale: str) -> tuple[pd.DataFrame, pd.Series]:
    """Read and validate prepared predictors and target for a named split."""
    if split not in DATASETS or scale not in {"scaled", "unscaled"}:
        raise ValueError("Unknown split or input representation")
    x_path = INPUT_DIR / f"X_{split}_{scale}.csv"
    y_path = INPUT_DIR / f"y_{split}.csv"
    X = pd.read_csv(x_path)
    y_frame = pd.read_csv(y_path)
    if X.columns.tolist() != FEATURES:
        raise ValueError(
            f"{x_path.name}: colonnes absentes, inattendues ou dans un ordre différent."
        )
    if y_frame.columns.tolist() != [TARGET]:
        raise ValueError(f"{y_path.name}: la cible doit être présente seule.")
    if (
        len(X) != len(y_frame)
        or X.empty
        or X.isna().any().any()
        or y_frame.isna().any().any()
    ):
        raise ValueError(f"{split}: dimensions invalides ou valeurs manquantes.")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(f"{split}: valeur non finie détectée.")
    return X, y_frame[TARGET]


def load_raw(split):
    """Load one explicitly named source split."""
    return read_xlsx(DATA_DIR / DATASETS[split])


def load_split(split: str) -> pd.DataFrame:
    """Load "train", "validation" or "test" exactly as stored."""
    return read_xlsx(PATHS[split])


def split_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the 22 raw predictors from the binary target (1 = satisfied)."""
    return frame[RAW_COLUMNS], (frame[TARGET] == POSITIVE).astype(int)
