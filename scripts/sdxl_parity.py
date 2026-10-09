"""Compare SDXLLightningGenerator with the old pipeline's images, and time it.

The reference is experiments_full/ (detected_concepts_metadata.csv): images the old code
generated with SDXL-Lightning 4-step, fp16 on CUDA, one torch.Generator("cuda") per image
seeded with the recorded seed. This regenerates sampled images from their prompt and seed and
reports pixel differences. Exact equality is not expected across torch/diffusers versions;
images that differ only by small numerical noise look identical.

Needs a CUDA GPU and the model weights (downloaded on first run). Not part of pytest.

    python scripts/sdxl_parity.py [--reference PATH] [--n 5]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from concept_to_concept.models.sdxl_lightning import SDXLLightningGenerator

DEFAULT_REFERENCE = Path("_pending_deletion/experiments_full/sdxl_lightning_JoggingAge/jogging_TEMP/detected_concepts_metadata.csv")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--n", type=int, default=5, help="number of images, spread evenly over the reference")
    args = parser.parse_args()

    ref = pd.read_csv(args.reference)
    rows = ref.iloc[[round(i * (len(ref) - 1) / max(args.n - 1, 1)) for i in range(args.n)]]
    base = args.reference.parents[3]  # paths in the CSV are relative to the folder holding experiments_full/

    generator = SDXLLightningGenerator()
    print(f"config: {generator.config()}\nruntime: {generator.runtime_config()}\n")
    start = time.perf_counter()
    generator._load()
    print(f"pipeline load: {time.perf_counter() - start:.1f} s\n")

    timings = []
    for _, row in rows.iterrows():
        start = time.perf_counter()
        new = np.asarray(generator.generate(row["prompt"], [int(row["seed"])])[0].convert("RGB"), dtype=np.int16)
        timings.append(time.perf_counter() - start)
        with Image.open(base / row["filename"].replace("\\", "/")) as image:
            old = np.asarray(image.convert("RGB"), dtype=np.int16)
        diff = np.abs(new - old)
        mse = float((diff.astype(np.float64) ** 2).mean())
        psnr = float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)
        print(
            f"{row['filename']}  seed {row['seed']}  ({timings[-1]:.2f} s)\n"
            f"     identical pixels {np.mean(diff.max(axis=-1) == 0):.1%}   mean |diff| {diff.mean():.2f}   "
            f"max |diff| {diff.max()}   PSNR {psnr:.1f} dB"
        )

    print(f"\nper image: first {timings[0]:.2f} s (includes warm-up), "
          f"rest mean {np.mean(timings[1:]) if len(timings) > 1 else float('nan'):.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
