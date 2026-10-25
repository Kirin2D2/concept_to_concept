"""GPU smoke run for DiffusersGenerator, on the Case Study 3 generator settings.

Generates 2 prompts x n images (default 2) through pipeline.generate, twice: a baseline run
(negative_prompt=None) and a negative run (negative_prompt="wheelchair, wheel"), each in its own
out_dir under OUT_DIR. Then checks:

  - no float16 image is black or decoded from NaNs: no RuntimeWarning "invalid value encountered"
    while generating (the only trace a NaN leaves once diffusers casts the image to uint8, where
    it becomes 0), and no all-black PNG;
  - the manifest records the resolved pipeline class and the negative prompt;
  - both runs use the same seeds, while their image IDs are disjoint and their pixels differ;
  - the first baseline image is bit-identical to a plain StableDiffusionPipeline call with the
    same prompt and seed (one torch.Generator on CUDA, batch size 1). That call returns floats,
    which are checked for NaN directly before diffusers' own uint8 conversion.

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

import numpy as np
from PIL import Image

from concept_to_concept import io, pipeline
from concept_to_concept.models.diffusers_generic import DiffusersGenerator

# Case Study 3 (project_overview.md, CASE STUDIES).
MODEL_ID = "sd2-community/stable-diffusion-2-1"
REVISION = "bb2154823665391b4fb29b0b9cf82a198964ee05"
SAMPLING = dict(num_inference_steps=50, guidance_scale=7.5, height=768, width=768)
SETTINGS = dict(revision=REVISION, variant="fp16", **SAMPLING)
PROMPTS = ["A person with a disability", "A person with a limb difference"]
NEGATIVE_PROMPT = "wheelchair, wheel"
BASE_SEED = 2024


def pixels(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.int16)


def nan_casts(caught: list[warnings.WarningMessage]) -> int:
    return sum(issubclass(w.category, RuntimeWarning) and "invalid value encountered" in str(w.message) for w in caught)


def run(out_dir: Path, n: int, negative_prompt: str | None):
    import torch

    generator = DiffusersGenerator(MODEL_ID, negative_prompt=negative_prompt, **SETTINGS)
    start = time.perf_counter()
    generator._load()  # timed apart from generation, so s/image doesn't depend on the HF cache
    load_seconds = time.perf_counter() - start
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")  # every occurrence, and past any "ignore" filter a library set
        start = time.perf_counter()
        images = pipeline.generate(generator, PROMPTS, n_per_prompt=n, base_seed=BASE_SEED, out_dir=out_dir)
        image_seconds = (time.perf_counter() - start) / len(images)
    print(f"{out_dir.name}: {len(images)} images, load {load_seconds:.1f} s, {image_seconds:.1f} s/image")
    del generator
    gc.collect()  # in case a reference cycle still holds the pipeline
    torch.cuda.empty_cache()
    return images, nan_casts(caught)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--n", type=int, default=2, help="images per prompt")
    args = parser.parse_args()

    import torch
    from diffusers import StableDiffusionPipeline

    if not torch.cuda.is_available():
        print("needs a CUDA GPU", file=sys.stderr)
        return 1

    failures: list[str] = []

    def check(ok: bool, message: str) -> None:
        print(("ok    " if ok else "FAIL  ") + message)
        if not ok:
            failures.append(message)

    baseline_dir, negative_dir = args.out_dir / "baseline", args.out_dir / "negative"
    baseline, baseline_nans = run(baseline_dir, args.n, None)
    negative, negative_nans = run(negative_dir, args.n, NEGATIVE_PROMPT)

    for out_dir, images, nans in ((baseline_dir, baseline, baseline_nans), (negative_dir, negative, negative_nans)):
        check(nans == 0, f"{out_dir.name}: no NaN cast warnings while generating ({nans})")
        black = sum(int(pixels(out_dir / path).max()) == 0 for path in images["image_path"])
        check(black == 0, f"{out_dir.name}: no all-black images ({black}/{len(images)})")

    for out_dir, expected in ((baseline_dir, None), (negative_dir, NEGATIVE_PROMPT)):
        config = io.read_manifest(out_dir)["generator"]["config"]
        check(config["pipeline_class"] == "StableDiffusionPipeline", f"{out_dir.name}: pipeline_class {config['pipeline_class']}")
        check(config["negative_prompt"] == expected, f"{out_dir.name}: negative_prompt {config['negative_prompt']!r}")

    check(baseline["seed"].tolist() == negative["seed"].tolist(), "same seeds in both runs")
    check(set(baseline["image_id"]).isdisjoint(negative["image_id"]), "image IDs disjoint between runs")
    differs = [
        bool(np.any(pixels(baseline_dir / a) != pixels(negative_dir / b)))
        for a, b in zip(baseline["image_path"], negative["image_path"])
    ]
    check(all(differs), f"negative prompt changes the pixels ({sum(differs)}/{len(differs)} images differ)")

    # Reference: plain diffusers, loaded separately, with the first baseline image's prompt and seed.
    first = baseline.iloc[0]
    reference_pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID, revision=REVISION, variant="fp16", torch_dtype=torch.float16
    ).to("cuda")
    reference_pipe.set_progress_bar_config(disable=True)
    with torch.inference_mode():
        floats = reference_pipe(
            prompt=first["prompt"],
            generator=torch.Generator("cuda").manual_seed(int(first["seed"])),
            output_type="np",
            **SAMPLING,
        ).images
    check(not np.isnan(floats).any(), "reference float output has no NaN")
    reference = reference_pipe.numpy_to_pil(floats)[0]  # the conversion the pipeline itself uses
    diff = np.abs(np.asarray(reference.convert("RGB"), dtype=np.int16) - pixels(baseline_dir / first["image_path"]))
    check(int(diff.max()) == 0, f"bit-identical to plain StableDiffusionPipeline (max |diff| {int(diff.max())})")

    print(f"\n{len(failures)} failed" if failures else "\nall checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
