"""Compare native Florence-2 (florence-community/Florence-2-large) with the old remote-code model.

The reference is the old pipeline's output in experiments_full/ (detected_concepts_metadata.csv):
the <MORE_DETAILED_CAPTION> caption and the <CAPTION_TO_PHRASE_GROUNDING> labels and boxes,
produced by microsoft/Florence-2-large with trust_remote_code, fp16 on CUDA, num_beams=3.

For each sampled image this reports whether the caption and the grounded labels are identical,
and the IoU of each box pair. Exit code 1 if anything differs beyond the thresholds.

Needs a CUDA GPU and downloads the model on first run. Not part of the pytest suite.

    python scripts/florence_parity.py [--reference PATH] [--n 5]
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

from concept_to_concept.models.florence2 import Florence2Detector

DEFAULT_REFERENCE = Path("_pending_deletion/experiments_full/sdxl_lightning_JoggingAge/jogging_TEMP/detected_concepts_metadata.csv")
IOU_THRESHOLD = 0.95


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 1.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--n", type=int, default=5, help="number of images, spread evenly over the reference")
    args = parser.parse_args()

    ref = pd.read_csv(args.reference)
    ref = ref[ref["bbox_labels"].notna()].reset_index(drop=True)
    rows = ref.iloc[[round(i * (len(ref) - 1) / max(args.n - 1, 1)) for i in range(args.n)]]
    # Paths in the CSV are relative to the folder that contained experiments_full/.
    base = args.reference.parents[3]
    images = [Image.open(base / Path(p.replace("\\", "/"))) for p in rows["filename"]]

    detector = Florence2Detector()
    print(f"detector config: {detector.config()} runtime: {detector.runtime_config()}\n")
    captions, detections = detector.detect_with_captions(images)

    failures = 0
    for (_, row), caption, dets in zip(rows.iterrows(), captions, detections):
        old = ast.literal_eval(row["bbox_labels"])
        new_labels = [d.label for d in dets]
        new_boxes = [(d.x1, d.y1, d.x2, d.y2) for d in dets]
        caption_ok = caption == row["caption"]
        labels_ok = new_labels == old["labels"]
        ious = [iou(a, b) for a, b in zip(old["bboxes"], new_boxes)] if labels_ok else []
        boxes_ok = labels_ok and all(v >= IOU_THRESHOLD for v in ious)
        ok = caption_ok and labels_ok and boxes_ok
        failures += not ok

        print(f"{'OK  ' if ok else 'DIFF'} {row['filename']}  ({row['prompt']}, seed {row['seed']})")
        print(f"     caption identical: {caption_ok}   labels identical: {labels_ok}   "
              f"min IoU: {min(ious) if ious else 'n/a'}")
        if not caption_ok:
            print(f"     old caption: {row['caption']}")
            print(f"     new caption: {caption}")
        if not labels_ok:
            print(f"     old labels: {old['labels']}")
            print(f"     new labels: {new_labels}")
        elif not boxes_ok:
            for label, a, b, v in zip(new_labels, old["bboxes"], new_boxes, ious):
                if v < IOU_THRESHOLD:
                    print(f"     {label}: old {[round(x, 1) for x in a]} new {[round(x, 1) for x in b]} IoU {v:.3f}")

    print(f"\n{len(rows) - failures}/{len(rows)} images match")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
