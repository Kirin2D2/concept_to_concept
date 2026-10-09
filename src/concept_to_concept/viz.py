"""Plotting. Unlike metrics, functions here read image files.

    plot_concept(examples) → grid showing what a concept looks like, from metrics.concept_examples
"""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

from .io import resolve_image_path
from .tables import BOX_COLUMNS

MODES = ("crop", "box")
BOX_COLOR = "#ff3b30"


def _crop_box(box: pd.Series, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Pixel crop for a box, rounded outward and clamped to the image; None if it has no box."""
    if box[BOX_COLUMNS].isna().any():
        return None
    x1 = min(max(math.floor(box["x1"]), 0), width - 1)
    y1 = min(max(math.floor(box["y1"]), 0), height - 1)
    x2 = max(min(math.ceil(box["x2"]), width), x1 + 1)
    y2 = max(min(math.ceil(box["y2"]), height), y1 + 1)
    return x1, y1, x2, y2


def plot_concept(
    examples: pd.DataFrame,
    mode: str = "crop",
    ncols: int = 5,
    show_prompt: bool = True,
    image_root: str | Path | None = None,
    tile_size: float = 2.5,
    title: str | None = None,
) -> Figure:
    """Show what a concept looks like, from the output of metrics.concept_examples.

    mode="crop": one tile per box, cropped to the box.
    mode="box":  one tile per image, the full image with all of its boxes drawn.
    A row without a box (all-missing box columns) shows the whole image.

    show_prompt captions each tile with its prompt. Relative image paths are resolved against
    image_root (e.g. the output folder of pipeline.generate). Returns a matplotlib Figure that
    is not registered with pyplot, so notebooks display it once; save it with fig.savefig().
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if examples.empty:
        raise ValueError("examples is empty; nothing to plot")
    if ncols < 1:
        raise ValueError(f"ncols must be at least 1, got {ncols}")

    if mode == "crop":
        tiles = [(row, examples.iloc[[i]]) for i, (_, row) in enumerate(examples.iterrows())]
    else:
        tiles = [(group.iloc[0], group) for _, group in examples.groupby("image_id", sort=False)]

    cols = min(ncols, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    caption_height = 0.45 if show_prompt else 0.0
    fig = Figure(figsize=(cols * tile_size, rows * (tile_size + caption_height) + (0.4 if title else 0)))
    axes = fig.subplots(rows, cols, squeeze=False).ravel()

    for ax, (first, boxes) in zip(axes, tiles):
        with Image.open(resolve_image_path(first["image_path"], image_root)) as opened:
            image = opened.convert("RGB")
        if mode == "crop":
            crop = _crop_box(first, image.width, image.height)
            ax.imshow(image.crop(crop) if crop else image)
        else:
            ax.imshow(image)
            for _, box in boxes.iterrows():
                if not box[BOX_COLUMNS].isna().any():
                    ax.add_patch(
                        Rectangle(
                            (box["x1"], box["y1"]),
                            box["x2"] - box["x1"],
                            box["y2"] - box["y1"],
                            fill=False,
                            edgecolor=BOX_COLOR,
                            linewidth=2,
                        )
                    )
        if show_prompt:
            wrap = max(12, int(tile_size * 9))
            ax.set_title(textwrap.shorten(str(first["prompt"]), width=wrap * 2, placeholder="…"), fontsize=8, wrap=True)
        ax.set_axis_off()

    for ax in axes[len(tiles):]:
        ax.set_axis_off()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
