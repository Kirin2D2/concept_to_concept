"""Read and write the tables (CSV) and manifest.json in an output folder.

Output folder layout:
    images/{image_id}.png
    images.csv, detections.csv, concepts.csv, captions.csv (optional)
    manifest.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .tables import TEXT_COLUMNS

TABLE_FILES = {
    "images": "images.csv",
    "detections": "detections.csv",
    "concepts": "concepts.csv",
    "captions": "captions.csv",
}
MANIFEST_FILE = "manifest.json"


def resolve_image_path(image_path: str, image_root: str | Path | None) -> Path:
    """An images-table image_path as a filesystem path: relative paths are resolved against
    image_root (the output folder for images the package wrote); absolute paths are unchanged."""
    path = Path(image_path)
    return path if image_root is None or path.is_absolute() else Path(image_root) / path


def _table_path(out_dir: str | Path, table: str) -> Path:
    if table not in TABLE_FILES:
        raise ValueError(f"table must be one of {list(TABLE_FILES)}, got {table!r}")
    return Path(out_dir) / TABLE_FILES[table]


def write_table(df: pd.DataFrame, out_dir: str | Path, table: str) -> Path:
    """Write `df` as `table` ("images", "detections", "concepts" or "captions") into `out_dir`."""
    path = _table_path(out_dir, table)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def append_table(df: pd.DataFrame, out_dir: str | Path, table: str) -> Path:
    """Append the rows of `df` to `table` in `out_dir`, without a header.

    The file must exist (written by write_table, e.g. with no rows) and `df` must have its
    columns in the file's order. The rows are formatted as write_table formats them, so floats
    still round-trip exactly, and are appended in a single write.
    """
    path = _table_path(out_dir, table)
    header = list(pd.read_csv(path, nrows=0).columns)
    if list(df.columns) != header:
        raise ValueError(f"columns {list(df.columns)} don't match {path.name}'s header {header}")
    with open(path, "a", encoding="utf-8", newline="") as f:
        f.write(df.to_csv(index=False, header=False))
    return path


def read_table(out_dir: str | Path, table: str) -> pd.DataFrame:
    """Read `table` from `out_dir`, keeping text columns as strings and seed as a nullable integer.

    sd_checker_flagged, if present, is read as a nullable boolean.

    Only empty cells are read as missing, so labels such as "nan", "NA" or "null" (e.g. the
    concept "nan", a grandmother) stay strings.

    Floats are parsed exactly (float_precision="round_trip"), so a table read back equals the
    table written, bit for bit. pandas' default parser is faster but not exact: it put about one
    box coordinate in ten one unit in the last place off.
    """
    path = _table_path(out_dir, table)
    header = pd.read_csv(path, nrows=0).columns
    dtype: dict[str, Any] = {c: str for c in TEXT_COLUMNS if c in header}
    if "seed" in header:
        dtype["seed"] = "Int64"
    if "sd_checker_flagged" in header:
        dtype["sd_checker_flagged"] = "boolean"
    return pd.read_csv(path, dtype=dtype, keep_default_na=False, na_values=[""], float_precision="round_trip")


def write_manifest(manifest: dict[str, Any], out_dir: str | Path) -> Path:
    path = Path(out_dir) / MANIFEST_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return path


def read_manifest(out_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(out_dir) / MANIFEST_FILE).read_text(encoding="utf-8"))
