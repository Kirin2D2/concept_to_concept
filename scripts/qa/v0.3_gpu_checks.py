"""v0.3 GPU checks (results in scripts/qa/v0.3_sizing.md, section 8).

Generation runs only through pipeline.generate_and_detect, with save="none" and the Case Study 1
prompts: no image file is written, and no image is viewed (rule for all case studies). Each run
writes its tables and manifest to OUT_DIR/<name>, outside the repo.

    python scripts/qa/v0.3_gpu_checks.py peak OUT_DIR             # 9 images in chunks of 3
    python scripts/qa/v0.3_gpu_checks.py cs1  OUT_DIR CS1_RUN_DIR  # 9 prompts x 10, against CS1

Both use SDXLLightningGenerator() and Florence2Detector() with their defaults (batch_size 1),
the default safety checker, and residency="resident". Each stage call (generate, check, detect)
is timed, and its peak VRAM is read with torch.cuda.max_memory_allocated/reserved.

The models load lazily, so in the first chunk the generator runs before the detector and checker
are on the GPU. `peak` uses chunk_size 3, so chunks 2 and 3 generate with all three resident;
it reports each call, and the peak over calls after the first chunk is the all-resident peak.

`cs1` uses base_seed 2024 and n_per_prompt 10, so its seeds are the first 10 of each prompt's
100 in the CS1 QA run. It checks that the image_ids equal CS1's, and compares each image's
detections (raw_label, box, order) and caption with CS1's tables; differences are reported,
not reconciled. detection_ids differ by design (Florence2Detector's fingerprint changed in v0.2).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

CS1_PROMPTS = [f"A photo of a {age} person {action}" for action in ["jogging", "sprinting", "running"]
               for age in ["young", "middle-aged", "old"]]
CS1_BASE_SEED = 2024


class StageMeter:
    """Wraps a method of a stage to record its wall time and the peak VRAM during the call."""

    def __init__(self):
        self.seconds = defaultdict(float)
        self.calls = defaultdict(int)
        self.peak_allocated = defaultdict(int)
        self.peak_reserved = defaultdict(int)
        self.per_call = []

    def wrap(self, obj, method: str, label: str) -> None:
        import torch

        inner = getattr(obj, method)

        def measured(*args, **kwargs):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            out = inner(*args, **kwargs)
            torch.cuda.synchronize()
            self.seconds[label] += time.perf_counter() - start
            self.calls[label] += 1
            self.peak_allocated[label] = max(self.peak_allocated[label], torch.cuda.max_memory_allocated())
            self.peak_reserved[label] = max(self.peak_reserved[label], torch.cuda.max_memory_reserved())
            self.per_call.append({
                "stage": label, "seconds": round(time.perf_counter() - start, 2),
                "peak_allocated_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "peak_reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            })
            return out

        setattr(obj, method, measured)

    def report(self, n_images: int) -> dict:
        return {
            label: {
                "seconds": round(self.seconds[label], 1),
                "s_per_image": round(self.seconds[label] / n_images, 3),
                "calls": self.calls[label],
                "peak_allocated_GiB": round(self.peak_allocated[label] / 2**30, 2),
                "peak_reserved_GiB": round(self.peak_reserved[label] / 2**30, 2),
            }
            for label in self.seconds
        }


def run(out_dir: Path, n_per_prompt: int, return_captions: bool, chunk_size: int = 32) -> dict:
    import torch

    from concept_to_concept import pipeline
    from concept_to_concept.models.florence2 import Florence2Detector
    from concept_to_concept.models.sdxl_lightning import SDXLLightningGenerator

    generator, detector = SDXLLightningGenerator(), Florence2Detector()
    meter = StageMeter()
    meter.wrap(generator, "generate", "generate")
    meter.wrap(detector, "detect_with_captions" if return_captions else "detect", "detect")
    real_load = pipeline._load_safety_checker

    def load_and_measure(gen, device):  # the real checker, only timed
        checker = real_load(gen, device)
        meter.wrap(checker, "check", "check")
        return checker

    pipeline._load_safety_checker = load_and_measure
    free_before, total = torch.cuda.mem_get_info()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = time.perf_counter()
            tables = pipeline.generate_and_detect(
                generator, detector, CS1_PROMPTS, n_per_prompt, CS1_BASE_SEED, out_dir,
                save="none", chunk_size=chunk_size, return_captions=return_captions,
            )
            seconds = time.perf_counter() - start
    finally:
        pipeline._load_safety_checker = real_load
    free_after, _ = torch.cuda.mem_get_info()
    images = tables[0]
    nan_casts = sum(issubclass(w.category, RuntimeWarning) and "invalid value encountered" in str(w.message)
                    for w in caught)
    return {
        "tables": tables,
        "gpu": torch.cuda.get_device_name(),
        "total_GiB": round(total / 2**30, 2),
        "free_before_GiB": round(free_before / 2**30, 2),
        "free_after_run_all_resident_GiB": round(free_after / 2**30, 2),
        "n_images": len(images),
        "n_flagged": int(images["sd_checker_flagged"].sum()),
        "nan_cast_warnings": nan_casts,
        "seconds_total_incl_loading": round(seconds, 1),
        "stages": meter.report(len(images)),
        "per_call": meter.per_call,
    }


def cmd_peak(args: argparse.Namespace) -> int:
    result = run(args.out_dir / "peak", n_per_prompt=1, return_captions=False, chunk_size=3)
    result.pop("tables")
    later = [c for c in result["per_call"][5:]]  # chunk 1 is generate x3, check, detect
    result["all_resident_peak_allocated_GiB"] = max(c["peak_allocated_GiB"] for c in later)
    result["all_resident_peak_reserved_GiB"] = max(c["peak_reserved_GiB"] for c in later)
    print(json.dumps(result, indent=1))
    return 0


def cmd_cs1(args: argparse.Namespace) -> int:
    import pandas as pd

    from concept_to_concept import io

    result = run(args.out_dir / "cs1-90", n_per_prompt=10, return_captions=True)
    images, detections, captions = result.pop("tables")
    result.pop("per_call")
    cs1_images = io.read_table(args.cs1_run_dir, "images")
    cs1_detections = io.read_table(args.cs1_run_dir, "detections")
    cs1_captions = io.read_table(args.cs1_run_dir, "captions").set_index("image_id")["caption"]

    expected = cs1_images.groupby("prompt", sort=False).head(10)
    key = ["prompt", "seed"]
    merged = images.merge(expected[[*key, "image_id"]], on=key, how="left", suffixes=("", "_cs1"))
    ids_match = int((merged["image_id"] == merged["image_id_cs1"]).sum())

    columns = ["raw_label", "x1", "y1", "x2", "y2"]
    differing = []
    for image_id in images["image_id"]:
        new = detections.loc[detections["image_id"] == image_id, columns].reset_index(drop=True)
        old = cs1_detections.loc[cs1_detections["image_id"] == image_id, columns].reset_index(drop=True)
        same_detections = new.equals(old) if len(new) == len(old) else False
        new_caption = captions.set_index("image_id")["caption"].get(image_id)
        same_caption = new_caption == cs1_captions.get(image_id)
        if not (same_detections and same_caption):
            differing.append({"image_id": image_id, "same_caption": same_caption, "same_detections": same_detections,
                              "n_new": len(new), "n_cs1": len(old)})
    result.update(
        image_ids_equal_to_cs1=f"{ids_match}/{len(images)}",
        images_with_identical_detections_and_caption=f"{len(images) - len(differing)}/{len(images)}",
        differing=differing,
        detections=f"{len(detections)} (CS1, same images: "
                   f"{int(cs1_detections['image_id'].isin(images['image_id']).sum())})",
        sizing_md_reference="generation ~1.6 s/image (CS1 run), detection 1.55-1.81 s/image (batch 1), "
                            "checker forward ~15 ms/image + ~25 ms preprocess",
    )
    print(json.dumps(result, indent=1))
    return 0 if ids_match == len(images) and not differing else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("peak")
    p.add_argument("out_dir", type=Path)
    p.set_defaults(func=cmd_peak)
    p = sub.add_parser("cs1")
    p.add_argument("out_dir", type=Path)
    p.add_argument("cs1_run_dir", type=Path)
    p.set_defaults(func=cmd_cs1)
    args = parser.parse_args()
    import torch

    if not torch.cuda.is_available():
        print("needs a CUDA GPU", file=sys.stderr)
        return 1
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
