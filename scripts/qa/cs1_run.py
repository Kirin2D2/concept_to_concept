"""QA: run the Case Study 1 pipeline (Abdel Magid et al., arXiv:2410.04634, Sec. 4.1).

One stage per invocation:

    python scripts/qa/cs1_run.py generate
    python scripts/qa/cs1_run.py extract
    python scripts/qa/cs1_run.py extract --out ../c2c-qa-runs/cs1-wordnet-reextract

generate runs pipeline.generate_and_detect (v0.3: the only way to generate), so it generates,
runs the safety checker and detects in one GPU job; there is no separate detect stage any more.
Uses only the package's public API with default arguments, except SDXLLightningGenerator
(batch_size=1, the default), generate_and_detect(..., save="unflagged", return_captions=True),
which keeps the unflagged PNGs for the figures and the captions table for inspection, and the
extractor, which runs twice (see run_extract). Outputs go to ../c2c-qa-runs/cs1-wordnet
(outside the repo). Wall-clock time per stage is appended to timings.json there.

extract --out DIR reads the run's detections but writes the concepts, the extractor
manifest entries and the extract timings to DIR instead, leaving the run folder untouched.
DIR's manifest.json starts as a copy of the run's (v0.2 step 3b re-extraction).
"""

from __future__ import annotations

import argparse
import json
import shutil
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


def _log_time(stage: str, seconds: float, out_dir: Path = OUT_DIR, **extra) -> None:
    path = out_dir / "timings.json"
    timings = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    timings[stage] = {"seconds": round(seconds, 1), **extra}
    path.write_text(json.dumps(timings, indent=2), encoding="utf-8")


def run_generate() -> None:
    """generate_and_detect writes images.csv, detections.csv, captions.csv and manifest.json
    (with the generator, safety_checker and detector stages) itself."""
    from concept_to_concept.models.florence2 import Florence2Detector
    from concept_to_concept.models.sdxl_lightning import SDXLLightningGenerator

    generator = SDXLLightningGenerator(batch_size=1)
    detector = Florence2Detector()
    start = time.perf_counter()
    images, detections, _ = pipeline.generate_and_detect(
        generator, detector, PROMPTS, N_PER_PROMPT, BASE_SEED, OUT_DIR, save="unflagged", return_captions=True
    )
    n_flagged = int(images["sd_checker_flagged"].sum())
    _log_time(
        "generate_and_detect", time.perf_counter() - start,
        n_images=len(images), n_flagged=n_flagged, n_detections=len(detections),
    )
    print(f"{len(images)} images ({n_flagged} flagged), {len(detections)} detections into {OUT_DIR}")


def run_extract(out_dir: Path = OUT_DIR) -> None:
    """Primary: noun_filter="any_noun" (project_overview.md line 66) → concepts.csv, role "extractor".
    Secondary: noun_filter="tangible" (the package default) on the same detections →
    tangible/concepts.csv, role "extractor_tangible". Both under out_dir."""
    from concept_to_concept.models.wordnet import WordNetExtractor

    detections = tables_io.read_table(OUT_DIR, "detections")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "manifest.json").exists():
        shutil.copyfile(OUT_DIR / "manifest.json", out_dir / "manifest.json")
    for noun_filter, folder, role in [("any_noun", out_dir, "extractor"), ("tangible", out_dir / "tangible", "extractor_tangible")]:
        extractor = WordNetExtractor(noun_filter=noun_filter)
        start = time.perf_counter()
        concepts = pipeline.extract(extractor, detections)
        _log_time(f"extract_{noun_filter}", time.perf_counter() - start, out_dir, n_concept_rows=len(concepts))
        tables_io.write_table(concepts, folder, "concepts")
        pipeline.record_stage(out_dir, role, extractor)
        print(f"{noun_filter}: {len(concepts)} concept rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["generate", "extract"])
    parser.add_argument("--out", type=Path, help="extract only: write concepts, manifest and timings here")
    args = parser.parse_args()
    if args.out is not None and args.stage != "extract":
        parser.error("--out is only for extract")
    if args.stage == "extract":
        run_extract(args.out.resolve() if args.out else OUT_DIR)
    else:
        run_generate()


if __name__ == "__main__":
    main()
