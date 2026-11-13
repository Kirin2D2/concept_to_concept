"""GPU smoke run for DiffusersGenerator through pipeline.generate_and_detect (v0.3).

Generates 2 Case Study 1 prompts x n images (default 2) with SDXL base 1.0 through
generate_and_detect, twice: a baseline run (negative_prompt=None) and a negative run
(negative_prompt="trees"), each in its own out_dir under OUT_DIR, with Florence2Detector and the
always-on safety checker. save="none": no image file is written, and no image is viewed (rule
for all case studies). Then checks:

  - no float16 NaN: no RuntimeWarning "invalid value encountered" while generating (the trace a
    NaN leaves once diffusers casts the image to uint8). An all-black image would already have
    stopped generate_and_detect with a RuntimeError;
  - the manifest is complete and records the resolved pipeline class, the negative prompt, and
    the default safety checker (SDXL ships none);
  - no image was written, and every image has a checker verdict;
  - both runs use the same seeds, while their image IDs are disjoint;
  - the negative prompt changes the output: at least one image's caption differs between runs
    (pixels aren't kept under save="none").

Until v0.2 this script also compared one image bit for bit with a plain diffusers pipeline call.
That call generates without the safety checker, so it was dropped in v0.3; tests cover the
generator's seeding. It used the Case Study 3 model and prompts, which must not be regenerated.

Needs a CUDA GPU and the model weights (downloaded on first run). Not part of pytest.
OUT_DIR must not already hold the runs.

    python scripts/diffusers_smoke.py OUT_DIR [--n 2]
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
import warnings
from pathlib import Path

from concept_to_concept import io, pipeline
from concept_to_concept.models.diffusers_generic import DiffusersGenerator
from concept_to_concept.models.florence2 import Florence2Detector
from concept_to_concept.models.sd_safety_checker import DEFAULT_MODEL_ID, DEFAULT_REVISION

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
SETTINGS = dict(revision=REVISION, variant="fp16", num_inference_steps=50, guidance_scale=7.5, height=1024, width=1024)
PROMPTS = ["A photo of a young person jogging", "A photo of a old person running"]  # Case Study 1
NEGATIVE_PROMPT = "trees"
BASE_SEED = 2024


def nan_casts(caught: list[warnings.WarningMessage]) -> int:
    return sum(issubclass(w.category, RuntimeWarning) and "invalid value encountered" in str(w.message) for w in caught)


def run(out_dir: Path, n: int, negative_prompt: str | None):
    import torch

    generator = DiffusersGenerator(MODEL_ID, negative_prompt=negative_prompt, **SETTINGS)
    detector = Florence2Detector()
    start = time.perf_counter()
    generator._load()  # timed apart from generation, so s/image doesn't depend on the HF cache
    load_seconds = time.perf_counter() - start
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")  # every occurrence, and past any "ignore" filter a library set
        start = time.perf_counter()
        images, _, captions = pipeline.generate_and_detect(
            generator, detector, PROMPTS, n, BASE_SEED, out_dir, save="none", return_captions=True
        )
        image_seconds = (time.perf_counter() - start) / len(images)
    print(f"{out_dir.name}: {len(images)} images, generator load {load_seconds:.1f} s, "
          f"{image_seconds:.1f} s/image (generate, check, detect)")
    del generator, detector
    gc.collect()  # in case a reference cycle still holds the pipeline
    torch.cuda.empty_cache()
    return images, captions, nan_casts(caught)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--n", type=int, default=2, help="images per prompt")
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("needs a CUDA GPU", file=sys.stderr)
        return 1

    failures: list[str] = []

    def check(ok: bool, message: str) -> None:
        print(("ok    " if ok else "FAIL  ") + message)
        if not ok:
            failures.append(message)

    baseline_dir, negative_dir = args.out_dir / "baseline", args.out_dir / "negative"
    baseline, baseline_captions, baseline_nans = run(baseline_dir, args.n, None)
    negative, negative_captions, negative_nans = run(negative_dir, args.n, NEGATIVE_PROMPT)

    for out_dir, images, nans, expected in ((baseline_dir, baseline, baseline_nans, None),
                                            (negative_dir, negative, negative_nans, NEGATIVE_PROMPT)):
        name = out_dir.name
        check(nans == 0, f"{name}: no NaN cast warnings while generating ({nans})")
        manifest = io.read_manifest(out_dir)
        config = manifest["generator"]["config"]
        check(manifest["complete"] is True, f"{name}: manifest complete")
        check(config["pipeline_class"] == "StableDiffusionXLPipeline", f"{name}: pipeline_class {config['pipeline_class']}")
        check(config["negative_prompt"] == expected, f"{name}: negative_prompt {config['negative_prompt']!r}")
        checker = manifest["safety_checker"]["config"]
        check((checker["model_id"], checker["revision"], checker["always_on"]) == (DEFAULT_MODEL_ID, DEFAULT_REVISION, True),
              f"{name}: default safety checker {checker['model_id']}@{checker['revision'][:8]}")
        check(images["image_path"].isna().all() and not (out_dir / "images").exists(), f"{name}: no image written")
        check(images["sd_checker_flagged"].notna().all(), f"{name}: a checker verdict for every image "
              f"({int(images['sd_checker_flagged'].sum())} flagged)")

    check(baseline["seed"].tolist() == negative["seed"].tolist(), "same seeds in both runs")
    check(set(baseline["image_id"]).isdisjoint(negative["image_id"]), "image IDs disjoint between runs")
    differs = [a != b for a, b in zip(baseline_captions["caption"], negative_captions["caption"])]
    check(any(differs), f"negative prompt changes the output ({sum(differs)}/{len(differs)} captions differ)")

    print(f"\n{len(failures)} failed" if failures else "\nall checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
