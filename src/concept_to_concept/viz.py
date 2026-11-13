"""Plotting. Unlike metrics, functions here read image files.

    plot_concept(examples) → grid showing what a concept looks like, from metrics.concept_examples
    plot_top_concepts(df)  → bar chart of a metric's rows, in the order given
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
BAR_COLOR = "#3a6ea5"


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
    image_root (e.g. the output folder of pipeline.generate_and_detect). Returns a matplotlib
    Figure that is not registered with pyplot, so notebooks display it once; save it with
    fig.savefig(). ValueError for a row with no image_path (an image that wasn't saved).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if examples.empty:
        raise ValueError("examples is empty; nothing to plot")
    if ncols < 1:
        raise ValueError(f"ncols must be at least 1, got {ncols}")
    if examples["image_path"].isna().any():
        raise ValueError(
            f"{int(examples['image_path'].isna().sum())} rows have no image_path: those images were not "
            "saved (save=\"none\", or flagged by the safety checker)"
        )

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


def plot_top_concepts(
    df: pd.DataFrame,
    value: str = "frequency",
    label: str = "concept",
    top_k: int = 20,
    by: str | None = None,
    ncols: int = 3,
    title: str | None = None,
) -> Figure:
    """Bar chart of a metric's output: one bar per row, `label` below it, `value` as its height.

    Takes concept_frequency, concept_frequency_by_prompt (with by="prompt"), concept_stability
    (value="cv") or cooccurs_with(...).reset_index() (value="cooccurrence"). Plots the first
    top_k rows in the order given, never re-sorted. by= gives one panel per distinct value, in
    order of first appearance, ncols per row, sharing the y axis. Rows whose label is <NA> are
    skipped; a panel left with no rows is kept with a "no concepts" note. Returns a matplotlib
    Figure that is not registered with pyplot, as for plot_concept.
    """
    missing = [c for c in (value, label, by) if c is not None and c not in df.columns]
    if missing:
        raise ValueError(f"df has no column(s) {missing}")
    if df.empty:
        raise ValueError("df is empty; nothing to plot")
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")
    if ncols < 1:
        raise ValueError(f"ncols must be at least 1, got {ncols}")

    groups = [(None, df)] if by is None else list(df.groupby(by, sort=False, dropna=False))
    panels = []
    for key, group in groups:
        group = group[group[label].notna()]
        repeated = group.loc[group[label].duplicated(), label]
        if not repeated.empty:
            where = "" if by is None else f" in panel {by}={key!r}"
            raise ValueError(f"label {repeated.iloc[0]!r} is repeated{where}; one bar per {label} expected")
        panels.append((key, group.head(top_k)))

    cols = min(ncols, len(panels))
    rows = math.ceil(len(panels) / cols)
    panel_width = max(4.0, 0.25 * max(len(bars) for _, bars in panels))
    fig = Figure(figsize=(cols * panel_width, rows * 3.5 + (0.4 if title else 0)))
    axes = fig.subplots(rows, cols, squeeze=False, sharey=True).ravel()

    for i, (ax, (key, bars)) in enumerate(zip(axes, panels)):
        positions = range(len(bars))
        ax.bar(positions, bars[value].to_numpy(dtype=float), color=BAR_COLOR)
        ax.set_xticks(positions, [str(x) for x in bars[label]], rotation=90, fontsize=8)
        if bars.empty:
            ax.text(0.5, 0.5, "no concepts", transform=ax.transAxes, ha="center", va="center", color="gray")
        if by is not None:
            wrap = max(12, int(panel_width * 9))
            ax.set_title(textwrap.shorten(str(key), width=wrap * 2, placeholder="…"), fontsize=9, wrap=True)
        if i % cols == 0:
            ax.set_ylabel(value)

    for ax in axes[len(panels):]:
        ax.set_axis_off()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
