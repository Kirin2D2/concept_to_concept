"""Column definitions and validation for the images, detections and concepts tables.

Boxes are xyxy in absolute pixels. See docs/functions_spec.md, TABLES.
"""

from __future__ import annotations

import pandas as pd

BOX_COLUMNS = ["x1", "y1", "x2", "y2"]

# The columns every images table the package writes has, in order. sd_checker_flagged (v0.3) is
# the SD safety checker's verdict for generated images and <NA> for images_from_files.
IMAGES_COLUMNS = ["image_id", "image_path", "prompt", "width", "height", "seed", "sd_checker_flagged"]
# validate_images requires only these, so v0.2 tables (no sd_checker_flagged) stay valid.
REQUIRED_IMAGES_COLUMNS = IMAGES_COLUMNS[:6]
DETECTIONS_COLUMNS = ["detection_id", "image_id", "raw_label", *BOX_COLUMNS, "score", "detector"]
CONCEPTS_COLUMNS = ["image_id", "detection_id", "concept", *BOX_COLUMNS, "score"]
# Optional: one caption per image, from detectors that caption (e.g. Florence-2 caption + grounding).
CAPTIONS_COLUMNS = ["image_id", "caption", "detector"]

# Columns that hold text. They must be read as strings: a hex ID such as "1234e567" would
# otherwise be parsed as a float, and all-digit concepts or prompts ("2", "1984") as integers.
TEXT_COLUMNS = ["image_id", "detection_id", "image_path", "prompt", "raw_label", "concept", "detector", "caption"]


def _check(df: pd.DataFrame, columns: list[str], key: list[str], table: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{table} table is missing columns {missing}")
    dupes = df.duplicated(subset=key)
    if dupes.any():
        raise ValueError(f"{table} table has {int(dupes.sum())} rows with a duplicate key {key}")


def validate_images(images: pd.DataFrame) -> None:
    """Raise ValueError unless `images` has the required images columns and unique image_id.

    sd_checker_flagged is not required, so tables written before v0.3 stay valid. Extra
    columns are allowed and passed through unchanged.
    """
    _check(images, REQUIRED_IMAGES_COLUMNS, ["image_id"], "images")


def validate_detections(detections: pd.DataFrame) -> None:
    """Raise ValueError unless `detections` has every detections column and unique detection_id."""
    _check(detections, DETECTIONS_COLUMNS, ["detection_id"], "detections")


def validate_concepts(concepts: pd.DataFrame) -> None:
    """Raise ValueError unless `concepts` has every concepts column and unique (detection_id, concept)."""
    _check(concepts, CONCEPTS_COLUMNS, ["detection_id", "concept"], "concepts")
