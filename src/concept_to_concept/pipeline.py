"""Run the model-backed stages and turn their outputs into tables.

    generate(generator, prompts, n_per_prompt, base_seed, out_dir) → images table
    images_from_files(df, out_dir, prompt_col=, image_col=)        → images table
    detect(detector, images)                                       → detections table
    extract(extractor, detections)                                 → concepts table

Each stage takes and returns DataFrames (see functions_spec.md, TABLES), so any stage can be
run on its own or with a different model. generate and images_from_files write the images,
images.csv and manifest.json into out_dir; record_stage adds a detector or extractor to the
manifest.

generate and detect report progress through the logger "concept_to_concept" at INFO level,
so they are quiet unless logging is enabled, e.g. logging.basicConfig(level=logging.INFO).
"""

from __future__ import annotations

import logging
import platform
import subprocess
import warnings
from collections.abc import Sequence
from datetime import datetime, timezone
from importlib import metadata
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from . import __version__
from . import io as tables_io
from .ids import derive_seed, detection_id, file_image_id, fingerprint, generated_image_id
from .interfaces import ConceptExtractor, Detector, Generator
from .tables import (
    BOX_COLUMNS,
    CAPTIONS_COLUMNS,
    CONCEPTS_COLUMNS,
    DETECTIONS_COLUMNS,
    IMAGES_COLUMNS,
    validate_detections,
    validate_images,
)

IMAGE_DIR = "images"
logger = logging.getLogger("concept_to_concept")
_PACKAGE_DIR = Path(__file__).resolve().parent
_LIBRARIES = ("numpy", "pandas", "pillow", "torch", "diffusers", "transformers", "nltk", "spacy")


def _library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "concept_to_concept": __version__}
    for name in _LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return versions


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_state() -> dict[str, Any]:
    """git_commit and git_dirty of the git checkout the imported package lives in.

    Both are None unless the package's own files are tracked there: not for a pip install
    (even into a venv inside some other repo), and not when git is unavailable. git_dirty
    counts changes to tracked files only, so untracked outputs and notebooks don't set it.
    Computed on each call, since stages can run at different commits.
    """

    def git(*args: str) -> str:
        command = ["git", "-C", str(_PACKAGE_DIR), *args]
        return subprocess.run(command, capture_output=True, text=True, check=True, timeout=10).stdout

    try:
        git("ls-files", "--error-unmatch", "__init__.py")
        commit = git("rev-parse", "HEAD").strip()
        dirty = bool(git("status", "--porcelain", "--untracked-files=no").strip())
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "git_dirty": None}
    return {"git_commit": commit, "git_dirty": dirty}


def _stage_record(stage: Generator | Detector | ConceptExtractor, recorded_at: str | None = None) -> dict[str, Any]:
    """The stage's settings and fingerprint, plus when and at which commit it was recorded.

    recorded_at, git_commit and git_dirty never enter the fingerprint.
    """
    return {
        "name": stage.name,
        "config": stage.config(),
        "runtime_config": stage.runtime_config(),
        "fingerprint": fingerprint(stage.name, stage.config()),
        "recorded_at": recorded_at or _now(),
        **_git_state(),
    }


def _new_manifest(created_at: str | None = None, **fields: Any) -> dict[str, Any]:
    return {
        "created_at": created_at or _now(),
        **_git_state(),
        "versions": _library_versions(),
        **fields,
    }


def record_stage(out_dir: str | Path, role: str, stage: Detector | ConceptExtractor) -> dict[str, Any]:
    """Add `stage` to manifest.json in `out_dir` under `role` (e.g. "detector", "extractor").

    Stores its name, config, runtime_config and fingerprint, and recorded_at (now, ISO 8601
    UTC), git_commit and git_dirty. Returns the updated manifest.
    """
    manifest = tables_io.read_manifest(out_dir)
    manifest[role] = _stage_record(stage)
    tables_io.write_manifest(manifest, out_dir)
    return manifest


def _check_out_dir(out_dir: Path, overwrite: bool) -> None:
    """Refuse to start a run over an earlier one (v1 has no resume).

    With overwrite=True, images.csv and manifest.json are replaced. Image files already in
    out_dir/images are not deleted; images.csv lists only this run's images.
    """
    existing = [name for name in (tables_io.TABLE_FILES["images"], tables_io.MANIFEST_FILE) if (out_dir / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"{out_dir} already holds {' and '.join(existing)} from an earlier run; "
            "use a new out_dir or pass overwrite=True"
        )


def _unique_prompts(prompts: Sequence[str]) -> list[str]:
    if isinstance(prompts, str):
        raise TypeError(f"prompts must be a list of prompt strings, not a single string: {prompts!r}")
    unique = list(dict.fromkeys(prompts))
    if len(unique) < len(prompts):
        warnings.warn(
            f"dropped {len(prompts) - len(unique)} duplicate prompts; repeat images per prompt "
            "with n_per_prompt instead",
            stacklevel=3,
        )
    return unique


def generate(
    generator: Generator,
    prompts: Sequence[str],
    n_per_prompt: int,
    base_seed: int,
    out_dir: str | Path,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Generate n_per_prompt images for each prompt and return the images table.

    The k-th image of a prompt uses seed derive_seed(base_seed, prompt, k), and its ID depends
    only on the generator's fingerprint, the prompt and the seed (see functions_spec.md, IDS).
    Duplicate prompts are dropped with a warning.

    Writes out_dir/images/{image_id}.png, images.csv and manifest.json. image_path is relative
    to out_dir. Raises FileExistsError if out_dir already holds images.csv or manifest.json,
    unless overwrite=True (see _check_out_dir).
    """
    prompts = _unique_prompts(prompts)
    if n_per_prompt < 1:
        raise ValueError(f"n_per_prompt must be at least 1, got {n_per_prompt}")
    out_dir = Path(out_dir)
    _check_out_dir(out_dir, overwrite)
    (out_dir / IMAGE_DIR).mkdir(parents=True, exist_ok=True)
    generator_fp = fingerprint(generator.name, generator.config())

    rows = []
    for done, prompt in enumerate(prompts, start=1):
        seeds = [derive_seed(base_seed, prompt, k) for k in range(n_per_prompt)]
        images = generator.generate(prompt, seeds)
        if len(images) != len(seeds):
            raise ValueError(f"generator returned {len(images)} images for {len(seeds)} seeds")
        for seed, image in zip(seeds, images):
            image_id = generated_image_id(generator_fp, prompt, seed)
            image_path = f"{IMAGE_DIR}/{image_id}.png"
            image.save(out_dir / image_path)
            rows.append(
                {
                    "image_id": image_id,
                    "image_path": image_path,
                    "prompt": prompt,
                    "width": image.width,
                    "height": image.height,
                    "seed": seed,
                }
            )
        logger.info(
            "generate: prompt %d/%d done, %d/%d images",
            done, len(prompts), len(rows), len(prompts) * n_per_prompt,
        )

    out = pd.DataFrame(rows, columns=IMAGES_COLUMNS)
    out["seed"] = out["seed"].astype("Int64")
    tables_io.write_table(out, out_dir, "images")
    now = _now()
    tables_io.write_manifest(
        _new_manifest(
            now,
            source="generated",
            generator=_stage_record(generator, recorded_at=now),
            base_seed=int(base_seed),
            n_per_prompt=int(n_per_prompt),
            prompts=prompts,
        ),
        out_dir,
    )
    return out


def _image_bytes(value: Any) -> tuple[bytes, str | None]:
    """Content bytes of an image value, and its absolute file path if it is one."""
    if isinstance(value, (str, Path)):
        path = Path(value).resolve()
        return path.read_bytes(), str(path)
    if isinstance(value, (bytes, bytearray)):
        return bytes(value), None
    if isinstance(value, Image.Image):
        buffer = BytesIO()
        value.save(buffer, format="PNG")
        return buffer.getvalue(), None
    raise TypeError(f"image values must be a path, bytes or a PIL image, got {type(value).__name__}")


def images_from_files(
    df: pd.DataFrame,
    out_dir: str | Path,
    prompt_col: str = "prompt",
    image_col: str = "image",
    overwrite: bool = False,
) -> pd.DataFrame:
    """Build the images table from existing images and their prompts.

    `image_col` may hold file paths, bytes or PIL images. image_id is the hash of the content
    bytes: the file's bytes for paths and bytes. For a PIL image it is the hash of a PNG
    re-encoding made here, so it can change with the Pillow version and differs from the ID of
    the same picture given as a file. Paths are stored as absolute paths and the files are not
    copied. Bytes and PIL images are written to out_dir/images/{image_id}.png (bytes in another
    format are re-encoded as PNG) and stored relative to out_dir.

    Rows whose content duplicates an earlier row are dropped with a warning, which also counts
    dropped rows whose prompt differs from the kept row's. Repeated prompts are kept: a dataset
    may have several images per prompt. If df has a seed column it becomes images.seed (Int64);
    otherwise seed is missing. Other columns of `df` pass through.

    Writes images.csv and manifest.json into out_dir. Raises FileExistsError if out_dir already
    holds either, unless overwrite=True.
    """
    for col in (prompt_col, image_col):
        if col not in df.columns:
            raise ValueError(f"df has no column {col!r}")
    if df[prompt_col].isna().any():
        raise ValueError(f"{int(df[prompt_col].isna().sum())} rows have no prompt")
    out_dir = Path(out_dir)
    _check_out_dir(out_dir, overwrite)
    extra_cols = [c for c in df.columns if c not in (prompt_col, image_col, *IMAGES_COLUMNS)]
    has_seed = "seed" in df.columns and "seed" not in (prompt_col, image_col)

    rows = []
    kept_prompt: dict[str, Any] = {}
    duplicates = 0
    different_prompt = 0
    for record in df.to_dict("records"):
        data, path = _image_bytes(record[image_col])
        image_id = file_image_id(data)
        if image_id in kept_prompt:
            duplicates += 1
            different_prompt += record[prompt_col] != kept_prompt[image_id]
            continue
        kept_prompt[image_id] = record[prompt_col]
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
            if path is None:
                path = f"{IMAGE_DIR}/{image_id}.png"
                (out_dir / IMAGE_DIR).mkdir(parents=True, exist_ok=True)
                if image.format == "PNG":
                    (out_dir / path).write_bytes(data)
                else:
                    image.save(out_dir / path, format="PNG")
        rows.append(
            {
                "image_id": image_id,
                "image_path": path,
                "prompt": record[prompt_col],
                "width": width,
                "height": height,
                "seed": record["seed"] if has_seed else pd.NA,
                **{c: record[c] for c in extra_cols},
            }
        )
    if duplicates:
        warnings.warn(
            f"dropped {duplicates} images whose content duplicates an earlier image "
            f"({different_prompt} of them with a different prompt from the kept image)",
            stacklevel=2,
        )

    out = pd.DataFrame(rows, columns=[*IMAGES_COLUMNS, *extra_cols])
    # Element-wise, so large integer seeds don't pass through float64.
    out["seed"] = pd.array([pd.NA if pd.isna(s) else s for s in out["seed"]], dtype="Int64")
    tables_io.write_table(out, out_dir, "images")
    tables_io.write_manifest(_new_manifest(source="files", n_images=len(out), duplicates_dropped=duplicates), out_dir)
    return out


def detect(
    detector: Detector,
    images: pd.DataFrame,
    image_root: str | Path | None = None,
    chunk_size: int = 32,
    return_captions: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Run `detector` on every image and return the detections table.

    Relative image paths are resolved against `image_root` (e.g. the output folder).
    Images are opened `chunk_size` at a time; the detector batches within each chunk.
    Every detection is kept; nothing is deduplicated.

    return_captions=True also returns the captions table [image_id, caption, detector], for
    detectors that caption images (those with a detect_with_captions method, e.g. Florence-2
    with task="caption_grounding"). It then returns (detections, captions).
    """
    validate_images(images)
    if return_captions and not hasattr(detector, "detect_with_captions"):
        raise TypeError(f"detector {detector.name!r} does not produce captions (no detect_with_captions method)")
    detector_fp = fingerprint(detector.name, detector.config())
    rows = []
    caption_rows = []
    for start in range(0, len(images), chunk_size):
        chunk = images.iloc[start : start + chunk_size]
        opened = [Image.open(tables_io.resolve_image_path(p, image_root)) for p in chunk["image_path"]]
        try:
            if return_captions:
                captions, results = detector.detect_with_captions(opened)
                caption_rows += [
                    {"image_id": i, "caption": c, "detector": detector.name}
                    for i, c in zip(chunk["image_id"], captions)
                ]
            else:
                results = detector.detect(opened)
        finally:
            for image in opened:
                image.close()
        if len(results) != len(chunk):
            raise ValueError(f"detector returned {len(results)} results for {len(chunk)} images")
        for image_id, dets in zip(chunk["image_id"], results):
            for index, d in enumerate(dets):
                rows.append(
                    {
                        "detection_id": detection_id(image_id, detector_fp, index),
                        "image_id": image_id,
                        "raw_label": d.label,
                        "x1": d.x1,
                        "y1": d.y1,
                        "x2": d.x2,
                        "y2": d.y2,
                        "score": d.score,
                        "detector": detector.name,
                    }
                )
        logger.info("detect: %d/%d images", start + len(chunk), len(images))
    out = pd.DataFrame(rows, columns=DETECTIONS_COLUMNS)
    out["score"] = out["score"].astype(float)
    if return_captions:
        return out, pd.DataFrame(caption_rows, columns=CAPTIONS_COLUMNS)
    return out


def extract(extractor: ConceptExtractor, detections: pd.DataFrame) -> pd.DataFrame:
    """Turn raw labels into concepts and return the concepts table.

    Each detection yields zero or more concepts, and each concept keeps its detection's box
    and score. The extractor is called once per distinct raw label. If a label yields the
    same concept twice, it is kept once per detection.
    """
    validate_detections(detections)
    labels = detections["raw_label"].dropna().unique().tolist()
    results = extractor.extract(labels)
    if len(results) != len(labels):
        raise ValueError(f"extractor returned {len(results)} results for {len(labels)} labels")
    mapping = dict(zip(labels, results))

    out = detections.assign(concept=detections["raw_label"].map(mapping))
    out = out.explode("concept").dropna(subset=["concept"])
    out = out.drop_duplicates(subset=["detection_id", "concept"])
    out = out[["image_id", "detection_id", "concept", *BOX_COLUMNS, "score"]].reset_index(drop=True)
    out["concept"] = out["concept"].astype(str)
    return out[CONCEPTS_COLUMNS]
