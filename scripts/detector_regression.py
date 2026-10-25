"""Regression check for the default detector against an existing run's detections, exactly.

Re-detects a sample of RUN_DIR's images with the current Florence2Detector and requires, per
image, the same caption (captions.csv, if the run has one) and the same detections in the same
order: identical raw labels and identical x1, y1, x2, y2 floats (detections.csv). Nothing is
compared with a tolerance. detection_ids are not compared: they hash the detector fingerprint,
which changes whenever a config key is added.

The run's manifest must name the same detector with the same value for every config key that
both the run and the current detector have; keys only one of them has (e.g. ones added since)
are listed but don't stop the check. The run folder is only read.

Needs a CUDA GPU and the model weights. Not part of pytest.

    python scripts/detector_regression.py --run-dir RUN_DIR [--n 18]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from concept_to_concept import io, pipeline
from concept_to_concept.models.florence2 import Florence2Detector

BOXES = ["raw_label", "x1", "y1", "x2", "y2"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--n", type=int, default=18, help="number of images, spread evenly over images.csv")
    args = parser.parse_args()

    detector = Florence2Detector()
    run_stage = io.read_manifest(args.run_dir)["detector"]
    current = detector.config()
    shared = sorted(set(current) & set(run_stage["config"]))
    mismatched = {k: (run_stage["config"][k], current[k]) for k in shared if run_stage["config"][k] != current[k]}
    print(f"detector: run {run_stage['name']!r}, current {detector.name!r}")
    print(f"config keys only in the run: {sorted(set(run_stage['config']) - set(current))}, "
          f"only now: {sorted(set(current) - set(run_stage['config']))}")
    if run_stage["name"] != detector.name or mismatched:
        print(f"not comparable: config differs on {mismatched}", file=sys.stderr)
        return 2

    images = io.read_table(args.run_dir, "images")
    detections = io.read_table(args.run_dir, "detections")
    has_captions = (args.run_dir / io.TABLE_FILES["captions"]).exists()
    captions = io.read_table(args.run_dir, "captions").set_index("image_id")["caption"] if has_captions else None
    sample = images.iloc[[round(i * (len(images) - 1) / max(args.n - 1, 1)) for i in range(args.n)]]

    new, new_captions = pipeline.detect(detector, sample, image_root=args.run_dir, return_captions=True)
    new_captions = new_captions.set_index("image_id")["caption"]

    failures = 0
    for _, row in sample.iterrows():
        image_id = row["image_id"]
        old_list = list(detections.loc[detections["image_id"] == image_id, BOXES].itertuples(index=False, name=None))
        new_list = list(new.loc[new["image_id"] == image_id, BOXES].itertuples(index=False, name=None))
        caption_ok = captions is None or new_captions[image_id] == captions[image_id]
        ok = caption_ok and new_list == old_list
        failures += not ok
        print(f"{'OK  ' if ok else 'DIFF'} {image_id}  {row['prompt']}  detections: run {len(old_list)}, "
              f"now {len(new_list)}  caption identical: {caption_ok if captions is not None else 'n/a'}")
        if not caption_ok:
            print(f"     run caption: {captions[image_id]}")
            print(f"     now caption: {new_captions[image_id]}")
        if new_list != old_list:
            for k in range(max(len(old_list), len(new_list))):
                a = old_list[k] if k < len(old_list) else None
                b = new_list[k] if k < len(new_list) else None
                if a != b:
                    print(f"     row {k}: run {a}\n            now {b}")

    print(f"\n{len(sample) - failures}/{len(sample)} images identical "
          f"({len(new)} detections now, {detections['image_id'].isin(sample['image_id']).sum()} in the run)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
