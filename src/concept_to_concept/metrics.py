"""Concept statistics over the images and concepts tables.

All functions are pure: they take DataFrames and return DataFrames or Series, with no file I/O.
Formulas and notation follow docs/functions_spec.md. Equation numbers refer to Abdel Magid et al.,
"Is What You Ask For What You Get?" (arXiv:2410.04634).

Common optional parameters:
    prompts:   restrict to images from these prompts (exact match).
    min_count: drop concepts with n(c) < min_count, where n(c) is counted over the
               restricted images.
    top_k:     keep only the top k rows (or concepts, for cooccurrence_matrix).
    strict:    concept rows whose image_id is not in `images` are dropped with a warning
               giving their count; strict=True raises ValueError instead.
    measure:   for cooccurrence_matrix and cooccurs_with, "joint" (support, P(a, b); default),
               "conditional" (confidence, P(a | b)) or "lift" (P(a, b) / (P(a) P(b))).
               The paper names support, confidence and lift (§3) but gives no formulas for
               them, so these are the standard association-rule definitions, with images as
               transactions and concepts as items.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .tables import BOX_COLUMNS

DENOMINATORS = ("images", "image_concept_pairs")
MEASURES = ("joint", "conditional", "lift")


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


def _check_measure(measure: str) -> None:
    if measure not in MEASURES:
        raise ValueError(f"measure must be one of {MEASURES}, got {measure!r}")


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
    measure: str = "joint",
    prompts: Sequence[str] | None = None,
    min_count: int = 1,
    top_k: int | None = None,
    strict: bool = False,
) -> pd.DataFrame:
    """Co-occurrence matrix C[a, b] for concepts a (row) and b (column).

    measure="joint" (default, paper Eq. 5): C[a, b] = P(a, b) = n(a, b) / M. Symmetric,
    with diagonal C[a, a] = P(a).
    measure="conditional": C[a, b] = P(a | b) = n(a, b) / n(b). Column b reads "in images
    that contain b, how often does each concept appear?". Not symmetric; diagonal 1.
    measure="lift": C[a, b] = n(a, b) · M / (n(a) n(b)). Symmetric; diagonal M / n(a).
    Lift is unstable for rare concepts, so use it with min_count.

    Rows and columns are ordered by n(c), highest first, under every measure; top_k keeps
    only the k most frequent concepts.

    The matrix is dense (vocabulary² cells), and min_count and top_k are applied before it
    is built. Use them to keep large raw vocabularies manageable.
    """
    _check_measure(measure)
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

    # counts holds n(c) for exactly the concepts in vocab, unchanged by min_count and top_k.
    if measure == "conditional":
        matrix = n / counts
    elif measure == "lift":
        matrix = n.mul(len(images) / counts, axis=0) / counts
    else:
        matrix = n / len(images) if len(images) else n.astype(float)
    matrix.index.name = matrix.columns.name = "concept"
    return matrix


def cooccurs_with(
    concepts: pd.DataFrame,
    images: pd.DataFrame,
    concept: str,
    measure: str = "joint",
    prompts: Sequence[str] | None = None,
    min_count: int = 1,
    top_k: int | None = None,
    strict: bool = False,
) -> pd.Series:
    """What co-occurs with `concept`? Column X of the co-occurrence matrix, without building it.

    For every c != X with n(c, X) > 0, the value is C[c, X] under `measure`:
    P(c, X) = n(c, X) / M for "joint", P(c | X) = n(c, X) / n(X) for "conditional", and
    n(c, X) · M / (n(c) n(X)) for "lift". Highest first, ties by concept name. "conditional"
    ranks the same as "joint"; "lift" reorders. min_count filters the other concepts on n(c).

    Raises ValueError if X never appears in the restricted images.
    """
    _check_measure(measure)
    concepts, images = _restrict(concepts, images, prompts, strict)
    pairs = _image_concept_pairs(concepts)
    with_x = pairs.loc[pairs["concept"] == concept, "image_id"]
    if with_x.empty:
        raise ValueError(f"concept {concept!r} does not appear in any image")

    all_counts = _concept_counts(pairs, 1)
    keep = _concept_counts(pairs, min_count).index
    others = pairs[pairs["image_id"].isin(with_x) & (pairs["concept"] != concept) & pairs["concept"].isin(keep)]
    counts = others["concept"].value_counts()
    if measure == "conditional":
        values = counts / len(with_x)
    elif measure == "lift":
        values = counts * len(images) / (all_counts[counts.index] * len(with_x))
    else:
        values = counts / len(images)
    result = values.sort_index().sort_values(ascending=False, kind="stable")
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

    Only images with an image_path are sampled: unsaved images (save="none", or flagged by
    the safety checker) have no file to show.

    Returns columns [image_id, prompt, image_path, x1, y1, x2, y2], in sampled order.
    Raises ValueError if the concept never appears in the restricted images, or appears only
    in unsaved ones.
    """
    concepts, images = _restrict(concepts, images, prompts, strict)
    boxes = concepts[concepts["concept"] == concept]
    if boxes.empty:
        raise ValueError(f"concept {concept!r} does not appear in any image")
    saved = images.loc[images["image_path"].notna(), "image_id"]
    boxes = boxes[boxes["image_id"].isin(saved)]
    if boxes.empty:
        raise ValueError(f"concept {concept!r} appears only in images that were not saved (image_path is null)")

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


def concept_stability(
    concepts: pd.DataFrame,
    images: pd.DataFrame,
    prompts: Sequence[str] | None = None,
    tau: float = 0.0,
    min_count: int = 1,
    strict: bool = False,
) -> pd.DataFrame:
    """Coefficient of variation of each concept across prompts (paper Eq. 6, Appendix A.1).

    Over the N prompts t_i: P(c | t_i) = n_{t_i}(c) / K_{t_i}, with 0 for a prompt whose
    images never contain c. p is the mean of P(c | t_i) over prompts (not the pooled
    n(c) / M), sigma the population standard deviation (ddof=0), and cv = sigma / p.
    Small cv: a persistent concept; large cv: a triggered concept.

    Keeps concepts with p > tau. min_count only hides rows; it never changes p or sigma.
    Returns columns [concept, p, sigma, cv], sorted by cv ascending, ties by concept name;
    an empty frame with those columns if no concept remains.

    Raises ValueError if tau < 0, or if fewer than 2 prompts have images after the prompts
    restriction.
    """
    if not tau >= 0:  # also rejects NaN
        raise ValueError(f"tau must be >= 0, got {tau!r}")
    concepts, images = _restrict(concepts, images, prompts, strict)
    n_images = images.groupby("prompt").size()
    if len(n_images) < 2:
        raise ValueError(f"concept_stability needs at least 2 prompts with images, got {len(n_images)}")

    pairs = _image_concept_pairs(concepts).merge(images[["image_id", "prompt"]], on="image_id")
    concept_dtype = concepts["concept"].dtype
    if pairs.empty:
        return pd.DataFrame(
            {"concept": pd.Series(dtype=concept_dtype), **{c: pd.Series(dtype=float) for c in ("p", "sigma", "cv")}}
        )

    # A groupby count has rows only for (prompt, concept) pairs that occur; zero-fill the rest
    # so that every prompt contributes to the mean and the variance.
    grid = pd.MultiIndex.from_product([n_images.index, pairs["concept"].unique()], names=["prompt", "concept"])
    counts = pairs.groupby(["prompt", "concept"]).size().reindex(grid, fill_value=0)
    freq = counts.unstack("concept").div(n_images, axis=0)

    p = freq.mean()
    sigma = freq.std(ddof=0)
    out = pd.DataFrame({"concept": p.index.astype(concept_dtype), "p": p.to_numpy(), "sigma": sigma.to_numpy()})
    out["cv"] = out["sigma"] / out["p"]
    out = out[(out["p"] > tau) & out["concept"].isin(_concept_counts(pairs, min_count).index)]

    # Equal cvs can differ in the last bits (a concept seen under one prompt has cv = sqrt(N - 1)
    # whatever its count), so sort on a rounded copy for ties to fall back to concept name.
    out = out.assign(_cv=out["cv"].round(12)).sort_values(["_cv", "concept"])
    return out.drop(columns="_cv").reset_index(drop=True)
