"""Concept statistics over the images and concepts tables.

All functions are pure: they take DataFrames and return DataFrames or Series, with no file I/O.
Formulas and notation follow functions_spec.md. Equation numbers refer to Abdel Magid et al.,
"Is What You Ask For What You Get?" (arXiv:2410.04634).

Common optional parameters:
    prompts:   restrict to images from these prompts (exact match).
    min_count: drop concepts with n(c) < min_count, where n(c) is counted over the
               restricted images.
    top_k:     keep only the top k rows (or concepts, for cooccurrence_matrix).
    strict:    concept rows whose image_id is not in `images` are dropped with a warning
               giving their count; strict=True raises ValueError instead.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .tables import BOX_COLUMNS

DENOMINATORS = ("images", "image_concept_pairs")


def _restrict(
    concepts: pd.DataFrame, images: pd.DataFrame, prompts: Sequence[str] | None, strict: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restrict both tables to `prompts`, and concepts to images present in `images`.

    Concept rows whose image_id is not in `images` are dropped with a warning, or raise
    ValueError if `strict`.
    """
    if isinstance(prompts, str):
        raise TypeError(f"prompts must be a list of prompt strings, not a single string: {prompts!r}")
    orphans = int((~concepts["image_id"].isin(images["image_id"])).sum())
    if orphans:
        message = f"{orphans} concept rows have an image_id that is not in images"
        if strict:
            raise ValueError(message)
        warnings.warn(f"{message}; ignoring them", stacklevel=3)
    if prompts is not None:
        images = images[images["prompt"].isin(list(prompts))]
    concepts = concepts[concepts["image_id"].isin(images["image_id"])]
    return concepts, images


def _image_concept_pairs(concepts: pd.DataFrame) -> pd.DataFrame:
    """Distinct (image_id, concept) pairs: the paper's indicator 1[c in C(x)]."""
    return concepts[["image_id", "concept"]].dropna().drop_duplicates()


def _concept_counts(pairs: pd.DataFrame, min_count: int) -> pd.Series:
    """n(c) for every concept with n(c) >= min_count."""
    counts = pairs["concept"].value_counts()
    return counts[counts >= min_count]


def _check_denominator(denominator: str) -> None:
    if denominator not in DENOMINATORS:
        raise ValueError(f"denominator must be one of {DENOMINATORS}, got {denominator!r}")


def _sort_by_frequency(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Sort by `by`, then frequency (highest first), then concept, for a deterministic order."""
    by = by or []
    return df.sort_values(
        [*by, "frequency", "concept"], ascending=[True] * len(by) + [False, True]
    ).reset_index(drop=True)


def concept_frequency(
    concepts: pd.DataFrame,
    images: pd.DataFrame,
    denominator: str = "images",
    prompts: Sequence[str] | None = None,
    min_count: int = 1,
    top_k: int | None = None,
    strict: bool = False,
) -> pd.DataFrame:
    """Unconditional concept distribution P(c).

    denominator="images" (default, paper Eq. 4): frequency = n(c) / M.
    denominator="image_concept_pairs": frequency = n(c) / sum over c' of n(c'),
    summed over all concepts before min_count is applied.

    Returns columns [concept, count, frequency], highest frequency first.
    """
    _check_denominator(denominator)
    concepts, images = _restrict(concepts, images, prompts, strict)
    counts = _image_concept_pairs(concepts)["concept"].value_counts()

    # Both denominators are fixed before min_count, so min_count only hides rows.
    total = len(images) if denominator == "images" else counts.sum()
    counts = counts[counts >= min_count]
    out = pd.DataFrame({"concept": counts.index, "count": counts.to_numpy()})
    out["frequency"] = out["count"] / total if total else 0.0
    out = _sort_by_frequency(out)
    return out if top_k is None else out.head(top_k)


def concept_frequency_by_prompt(
    concepts: pd.DataFrame,
    images: pd.DataFrame,
    denominator: str = "images",
    prompts: Sequence[str] | None = None,
    min_count: int = 1,
    top_k: int | None = None,
    strict: bool = False,
) -> pd.DataFrame:
    """Concept distribution conditional on prompt, P(c|t).

    denominator="images" (default, paper Eq. 3): frequency = n_t(c) / K_t.
    denominator="image_concept_pairs": frequency = n_t(c) / sum over c' of n_t(c'),
    summed over all concepts before min_count is applied.

    Returns columns [prompt, concept, count, n_images, frequency], sorted by prompt, then
    highest frequency first. top_k applies within each prompt.

    A prompt whose images have no concepts at all gets one placeholder row: concept=<NA>,
    count=0, n_images=K_t, frequency=0.0. min_count filters on n(c) over all restricted
    images, not per prompt; a prompt whose concepts are all removed by min_count gets no rows
    and no placeholder.
    """
    _check_denominator(denominator)
    concepts, images = _restrict(concepts, images, prompts, strict)
    pairs = _image_concept_pairs(concepts).merge(images[["image_id", "prompt"]], on="image_id")
    out = pairs.groupby(["prompt", "concept"]).size().rename("count").reset_index()
    n_images = images.groupby("prompt").size().rename("n_images")
    out = out.merge(n_images, left_on="prompt", right_index=True)

    # Both denominators are fixed before min_count, so min_count only hides rows.
    if denominator == "images":
        out["frequency"] = out["count"] / out["n_images"]
    else:
        out["frequency"] = out["count"] / out.groupby("prompt")["count"].transform("sum")
    has_concepts = set(out["prompt"])
    out = out[out["concept"].isin(_concept_counts(pairs, min_count).index)]

    empty = n_images[~n_images.index.isin(has_concepts)]
    if len(empty):
        filler = pd.DataFrame(
            {
                "prompt": empty.index,
                "concept": pd.NA,
                "count": 0,
                "n_images": empty.to_numpy(),
                "frequency": 0.0,
            }
        )
        out = pd.concat([out, filler], ignore_index=True) if len(out) else filler

    out = _sort_by_frequency(out[["prompt", "concept", "count", "n_images", "frequency"]], by=["prompt"])
    return out if top_k is None else out.groupby("prompt", sort=False).head(top_k).reset_index(drop=True)


def cooccurrence_matrix(
    concepts: pd.DataFrame,
    images: pd.DataFrame,
    prompts: Sequence[str] | None = None,
    min_count: int = 1,
    top_k: int | None = None,
    strict: bool = False,
) -> pd.DataFrame:
    """Joint co-occurrence matrix C[c, c'] = P(c, c') = n(c, c') / M (paper Eq. 5).

    Symmetric, with diagonal C[c, c] = P(c). Rows and columns are ordered by n(c), highest
    first; top_k keeps only the k most frequent concepts.

    The matrix is dense (vocabulary² cells), and min_count and top_k are applied before it
    is built. Use them to keep large raw vocabularies manageable.
    """
    concepts, images = _restrict(concepts, images, prompts, strict)
    pairs = _image_concept_pairs(concepts)
    counts = _concept_counts(pairs, min_count)
    counts = counts.sort_index().sort_values(ascending=False, kind="stable")
    if top_k is not None:
        counts = counts.head(top_k)
    vocab = counts.index

    pairs = pairs[pairs["concept"].isin(vocab)]
    joint = pairs.merge(pairs, on="image_id", suffixes=("", "_other"))
    n = joint.groupby(["concept", "concept_other"]).size().unstack(fill_value=0)
    n = n.reindex(index=vocab, columns=vocab, fill_value=0)

    matrix = n / len(images) if len(images) else n.astype(float)
    matrix.index.name = matrix.columns.name = "concept"
    return matrix


def cooccurs_with(
    concepts: pd.DataFrame,
    images: pd.DataFrame,
    concept: str,
    prompts: Sequence[str] | None = None,
    min_count: int = 1,
    top_k: int | None = None,
    strict: bool = False,
) -> pd.Series:
    """What co-occurs with `concept`? Row X of the co-occurrence matrix, without building it.

    For every c != X with n(c, X) > 0: P(c, X) = n(c, X) / M, highest first. v1 ranks by
    joint probability only. min_count filters the other concepts on n(c).

    Raises ValueError if X never appears in the restricted images.
    """
    concepts, images = _restrict(concepts, images, prompts, strict)
    pairs = _image_concept_pairs(concepts)
    with_x = pairs.loc[pairs["concept"] == concept, "image_id"]
    if with_x.empty:
        raise ValueError(f"concept {concept!r} does not appear in any image")

    keep = _concept_counts(pairs, min_count).index
    others = pairs[pairs["image_id"].isin(with_x) & (pairs["concept"] != concept) & pairs["concept"].isin(keep)]
    counts = others["concept"].value_counts()
    result = (counts / len(images)).sort_index().sort_values(ascending=False, kind="stable")
    result.index.name = "concept"
    result.name = "cooccurrence"
    return result if top_k is None else result.head(top_k)


def concept_examples(
    concepts: pd.DataFrame,
    images: pd.DataFrame,
    concept: str,
    n: int = 10,
    seed: int = 0,
    one_per_image: bool = True,
    prompts: Sequence[str] | None = None,
    strict: bool = False,
) -> pd.DataFrame:
    """Sample up to `n` distinct images containing `concept` (exact match), with their boxes.

    If one_per_image is True, each image contributes its highest-score box, or its
    largest-area box when that image's scores are all null. If False, every box of the
    concept in each sampled image is returned.

    Returns columns [image_id, prompt, image_path, x1, y1, x2, y2], in sampled order.
    Raises ValueError if the concept never appears in the restricted images.
    """
    concepts, images = _restrict(concepts, images, prompts, strict)
    boxes = concepts[concepts["concept"] == concept]
    if boxes.empty:
        raise ValueError(f"concept {concept!r} does not appear in any image")

    # Sort before sampling so the result depends only on the seed, not on row order.
    image_ids = np.sort(boxes["image_id"].unique())
    rng = np.random.default_rng(seed)
    sampled = rng.choice(image_ids, size=min(n, len(image_ids)), replace=False)
    order = pd.Series(range(len(sampled)), index=sampled)

    boxes = boxes[boxes["image_id"].isin(sampled)].copy()
    if one_per_image:
        boxes["_area"] = (boxes["x2"] - boxes["x1"]) * (boxes["y2"] - boxes["y1"])
        boxes["_has_score"] = boxes.groupby("image_id")["score"].transform(lambda s: s.notna().any())
        boxes["_rank"] = boxes["score"].where(boxes["_has_score"], boxes["_area"])
        boxes = boxes.sort_values(["_rank", "detection_id"], ascending=[False, True])
        boxes = boxes.drop_duplicates("image_id")

    boxes["_order"] = boxes["image_id"].map(order)
    boxes = boxes.sort_values(["_order", "detection_id"], kind="stable")
    out = boxes.merge(images[["image_id", "prompt", "image_path"]], on="image_id", how="left", sort=False)
    return out[["image_id", "prompt", "image_path", *BOX_COLUMNS]].reset_index(drop=True)
