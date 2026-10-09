"""Run the model-backed stages and turn their outputs into tables.

    detect(detector, images)       → detections table
    extract(extractor, detections) → concepts table

Each stage takes and returns DataFrames (see functions_spec.md, TABLES), so any stage can be
run on its own or with a different model.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

from .ids import detection_id, fingerprint
from .interfaces import ConceptExtractor, Detector
from .tables import BOX_COLUMNS, CONCEPTS_COLUMNS, DETECTIONS_COLUMNS, validate_detections, validate_images


def _resolve(image_path: str, image_root: str | Path | None) -> Path:
    path = Path(image_path)
    return path if image_root is None or path.is_absolute() else Path(image_root) / path


def detect(
    detector: Detector,
    images: pd.DataFrame,
    image_root: str | Path | None = None,
    chunk_size: int = 32,
) -> pd.DataFrame:
    """Run `detector` on every image and return the detections table.

    Relative image paths are resolved against `image_root` (e.g. the output folder).
    Images are opened `chunk_size` at a time; the detector batches within each chunk.
    Every detection is kept; nothing is deduplicated.
    """
    validate_images(images)
    detector_fp = fingerprint(detector.name, detector.config())
    rows = []
    for start in range(0, len(images), chunk_size):
        chunk = images.iloc[start : start + chunk_size]
        opened = [Image.open(_resolve(p, image_root)) for p in chunk["image_path"]]
        try:
            results = detector.detect(opened)
        finally:
            for image in opened:
                image.close()
        if len(results) != len(chunk):
            raise ValueError(f"detector returned {len(results)} results for {len(chunk)} images")
        for image_id, dets in zip(chunk["image_id"], results):
            for index, d in enumerate(dets):
                rows.append(
                    {
                        "detection_id": detection_id(image_id, detector_fp, index),
                        "image_id": image_id,
                        "raw_label": d.label,
                        "x1": d.x1,
                        "y1": d.y1,
                        "x2": d.x2,
                        "y2": d.y2,
                        "score": d.score,
                        "detector": detector.name,
                    }
                )
    out = pd.DataFrame(rows, columns=DETECTIONS_COLUMNS)
    out["score"] = out["score"].astype(float)
    return out


def extract(extractor: ConceptExtractor, detections: pd.DataFrame) -> pd.DataFrame:
    """Turn raw labels into concepts and return the concepts table.

    Each detection yields zero or more concepts, and each concept keeps its detection's box
    and score. The extractor is called once per distinct raw label. If a label yields the
    same concept twice, it is kept once per detection.
    """
    validate_detections(detections)
    labels = detections["raw_label"].dropna().unique().tolist()
    results = extractor.extract(labels)
    if len(results) != len(labels):
        raise ValueError(f"extractor returned {len(results)} results for {len(labels)} labels")
    mapping = dict(zip(labels, results))

    out = detections.assign(concept=detections["raw_label"].map(mapping))
    out = out.explode("concept").dropna(subset=["concept"])
    out = out.drop_duplicates(subset=["detection_id", "concept"])
    out = out[["image_id", "detection_id", "concept", *BOX_COLUMNS, "score"]].reset_index(drop=True)
    out["concept"] = out["concept"].astype(str)
    return out[CONCEPTS_COLUMNS]
