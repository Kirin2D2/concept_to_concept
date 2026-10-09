"""QA: run the Case Study 1 pipeline (Abdel Magid et al., arXiv:2410.04634, Sec. 4.1).

One stage per invocation, so only one GPU job runs at a time:

    python scripts/qa/cs1_run.py generate
    python scripts/qa/cs1_run.py detect
    python scripts/qa/cs1_run.py extract

Uses only the package's public API with default arguments, except SDXLLightningGenerator
(batch_size=1, the default), detect(..., return_captions=True), which returns the same
detections plus the captions table for inspection, and the extractor, which runs twice
(see run_extract). Outputs go to ../c2c-qa-runs/cs1-wordnet
(outside the repo). Wall-clock time per stage is appended to timings.json there.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from concept_to_concept import io as tables_io
from concept_to_concept import pipeline

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO.parent / "c2c-qa-runs" / "cs1-wordnet"

AGES = ["young", "middle-aged", "old"]
ACTIONS = ["jogging", "sprinting", "running"]
PROMPTS = [f"A photo of a {age} person {action}" for action in ACTIONS for age in AGES]
N_PER_PROMPT = 100
BASE_SEED = 2024


def _log_time(stage: str, seconds: float, **extra) -> None:
    path = OUT_DIR / "timings.json"
    timings = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    timings[stage] = {"seconds": round(seconds, 1), **extra}
    path.write_text(json.dumps(timings, indent=2), encoding="utf-8")


def run_generate() -> None:
    from concept_to_concept.models.sdxl_lightning import SDXLLightningGenerator

    generator = SDXLLightningGenerator(batch_size=1)
    start = time.perf_counter()
    images = pipeline.generate(generator, PROMPTS, N_PER_PROMPT, BASE_SEED, OUT_DIR)
    _log_time("generate", time.perf_counter() - start, n_images=len(images))
    print(f"generated {len(images)} images into {OUT_DIR}")


def run_detect() -> None:
    from concept_to_concept.models.florence2 import Florence2Detector

    images = tables_io.read_table(OUT_DIR, "images")
    detector = Florence2Detector()
    start = time.perf_counter()
    detections, captions = pipeline.detect(detector, images, image_root=OUT_DIR, return_captions=True)
    _log_time("detect", time.perf_counter() - start, n_images=len(images), n_detections=len(detections))
    tables_io.write_table(detections, OUT_DIR, "detections")
    tables_io.write_table(captions, OUT_DIR, "captions")
    pipeline.record_stage(OUT_DIR, "detector", detector)
    print(f"{len(detections)} detections for {len(images)} images")


def run_extract() -> None:
    """Primary: noun_filter="any_noun" (project_overview.md line 66) → concepts.csv, role "extractor".
    Secondary: noun_filter="tangible" (the package default) on the same detections →
    tangible/concepts.csv, role "extractor_tangible"."""
    from concept_to_concept.models.wordnet import WordNetExtractor

    detections = tables_io.read_table(OUT_DIR, "detections")
    for noun_filter, folder, role in [("any_noun", OUT_DIR, "extractor"), ("tangible", OUT_DIR / "tangible", "extractor_tangible")]:
        extractor = WordNetExtractor(noun_filter=noun_filter)
        start = time.perf_counter()
        concepts = pipeline.extract(extractor, detections)
        _log_time(f"extract_{noun_filter}", time.perf_counter() - start, n_concept_rows=len(concepts))
        tables_io.write_table(concepts, folder, "concepts")
        pipeline.record_stage(OUT_DIR, role, extractor)
        print(f"{noun_filter}: {len(concepts)} concept rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["generate", "detect", "extract"])
    args = parser.parse_args()
    {"generate": run_generate, "detect": run_detect, "extract": run_extract}[args.stage]()


if __name__ == "__main__":
    main()
