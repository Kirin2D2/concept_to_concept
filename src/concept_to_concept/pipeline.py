"""Run the model-backed stages and turn their outputs into tables.

    generate_and_detect(generator, detector, prompts, n_per_prompt, base_seed, out_dir)
                                                        → images and detections tables
    images_from_files(df, out_dir, prompt_col=, image_col=) → images table
    detect(detector, images)                                → detections table
    extract(extractor, detections)                          → concepts table

Each stage takes and returns DataFrames (see docs/functions_spec.md, TABLES), so any stage can be
run on its own or with a different model. generate_and_detect is the only way to generate:
every image passes the safety checker, detection runs on the unfiltered image in memory, and
no flagged image is written (docs/functions_spec.md, SAFE GENERATION). It and images_from_files
write images.csv and manifest.json into out_dir; record_stage adds a detector or extractor to
the manifest.

generate_and_detect and detect report progress through the logger "concept_to_concept" at
INFO level, so they are quiet unless logging is enabled, e.g.
logging.basicConfig(level=logging.INFO).
"""

from __future__ import annotations

import logging
import platform
import re
import subprocess
import warnings
from collections.abc import Sequence
from datetime import datetime, timezone
from importlib import metadata
from io import BytesIO
from itertools import groupby
from operator import itemgetter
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


# images/{image_id}.png as the package writes it: image IDs are 16 hex digits (ids.py).
_IMAGE_FILE = re.compile(r"[0-9a-f]{16}\.png")


def _package_files(out_dir: Path) -> list[Path]:
    """The files in out_dir that the package writes: images.csv, detections.csv, concepts.csv,
    captions.csv, manifest.json, and images/{image_id}.png. Nothing else in out_dir is listed."""
    names = (*tables_io.TABLE_FILES.values(), tables_io.MANIFEST_FILE)
    found = [out_dir / name for name in names if (out_dir / name).is_file()]
    image_dir = out_dir / IMAGE_DIR
    if image_dir.is_dir():
        found += sorted(p for p in image_dir.iterdir() if p.is_file() and _IMAGE_FILE.fullmatch(p.name))
    return found


def _check_out_dir(out_dir: Path, overwrite: bool) -> list[Path]:
    """Refuse to start a run over an earlier one (v1 has no resume).

    Raises FileExistsError if out_dir holds any file the package writes (_package_files),
    unless overwrite=True. Returns those files; with overwrite=True the caller deletes them
    (_remove) before writing, so no table, manifest or image of the earlier run is left next
    to the new one. Other files in out_dir are never touched.
    """
    existing = _package_files(out_dir)
    if existing and not overwrite:
        incomplete = ""
        if (out_dir / tables_io.MANIFEST_FILE) in existing:
            try:
                if tables_io.read_manifest(out_dir).get("complete") is False:
                    incomplete = " (an incomplete run: its manifest says complete: false)"
            except ValueError:
                pass
        listed = [p.name for p in existing if p.parent == out_dir]
        n_images = len(existing) - len(listed)
        if n_images:
            listed.append(f"{n_images} image files in {IMAGE_DIR}/")
        raise FileExistsError(
            f"{out_dir} already holds {', '.join(listed)} from an earlier run{incomplete}; "
            "use a new out_dir or pass overwrite=True, which deletes them"
        )
    return existing


def _remove(files: Sequence[Path]) -> None:
    for path in files:
        path.unlink(missing_ok=True)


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


SAVE_OPTIONS = ("none", "unflagged")
RESIDENCY_OPTIONS = ("resident", "swap")


def _load_safety_checker(generator: Generator, device: str | None) -> Any:
    """The safety checker for `generator`: its model's own StableDiffusionSafetyChecker if it
    ships one (generator.safety_checker_source()), otherwise the default CompVis weights.

    Private on purpose: generate_and_detect has no parameter to replace or disable the checker.
    Tests monkeypatch this function to inject a fake one (docs/functions_spec.md, SAFE GENERATION).
    """
    from .models.sd_safety_checker import SDSafetyChecker

    source_of = getattr(generator, "safety_checker_source", None)
    source = source_of() if callable(source_of) else None
    if source is None:
        return SDSafetyChecker(device=device)
    return SDSafetyChecker(
        model_id=source["model_id"],
        revision=source["revision"],
        safety_checker_subfolder=source["subfolder"],
        variant=source.get("variant"),
        device=device,
    )


def _move_to_cpu(*stages: Any) -> None:
    """Best effort, after a failed swap-mode chunk: put every model back in CPU RAM, where swap
    keeps them between chunks. A failed move is logged, not raised, so it can't hide the error
    that stopped the run."""
    for stage in stages:
        try:
            stage.to("cpu")
        except Exception:
            logger.warning("generate_and_detect: couldn't move %s back to cpu", stage.name, exc_info=True)


def _swap_devices(generator: Generator, detector: Detector) -> tuple[str, str]:
    """The execution devices of generator and detector, checked for residency="swap"."""
    for role, stage in (("generator", generator), ("detector", detector)):
        if not callable(getattr(stage, "to", None)):
            raise TypeError(f'residency="swap" needs a {role} with a to(device) method; {stage.name!r} has none')
    if generator.runtime_config().get("cpu_offload"):
        raise ValueError('residency="swap" can\'t be combined with cpu_offload=True, which already moves modules')
    devices = (generator.runtime_config().get("device"), detector.runtime_config().get("device"))
    if not all(devices):
        raise TypeError('residency="swap" needs generator and detector whose runtime_config() names their device')
    return devices


def _is_black(image: Image.Image) -> bool:
    return max(high for _, high in image.convert("RGB").getextrema()) == 0


def _images_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=IMAGES_COLUMNS)
    # Missing paths as NaN, as io.read_table returns them (not None), so the returned table
    # equals the one on disk.
    out["image_path"] = out["image_path"].astype(object).where(out["image_path"].notna(), float("nan"))
    out["seed"] = out["seed"].astype("Int64")
    out["sd_checker_flagged"] = out["sd_checker_flagged"].astype("boolean")
    return out


def generate_and_detect(
    generator: Generator,
    detector: Detector,
    prompts: Sequence[str],
    n_per_prompt: int,
    base_seed: int,
    out_dir: str | Path,
    save: str = "none",
    chunk_size: int = 32,
    residency: str = "resident",
    return_captions: bool = False,
    overwrite: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame] | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate n_per_prompt images per prompt, check and detect them, and return the tables.

    The only way to generate (docs/functions_spec.md, SAFE GENERATION). The (prompt, seed) pairs
    are processed chunk_size at a time: generate, black-image check, safety checker, detect on
    the unfiltered images, save, append the chunk's rows to the table files, drop the chunk.
    The k-th image of a prompt uses seed derive_seed(base_seed, prompt, k), and its ID depends
    only on the generator's fingerprint, the prompt and the seed; the checker is recorded as its
    own manifest stage and doesn't enter it. Duplicate prompts are dropped with a warning.

    save="none" writes no image file; save="unflagged" writes images/{image_id}.png for
    unflagged images only. A flagged image is never written: its image_path is null and
    sd_checker_flagged is True. Its detections, from the unfiltered image, are kept.

    residency="resident" keeps every model on its device; "swap" moves the generator, then the
    checker and detector, between CPU RAM and their devices in each chunk. If a chunk fails
    under "swap", all three are moved back to CPU RAM before the error is raised.

    The checker's weights load before anything is written to out_dir, so a checker that can't
    load leaves out_dir unchanged. manifest.json says "complete": false until the last chunk is
    done, and the tables are appended chunk by chunk, so a crash leaves the chunks done so far.

    Raises FileExistsError if out_dir holds any file the package writes (images.csv,
    detections.csv, concepts.csv, captions.csv, manifest.json, images/{image_id}.png), unless
    overwrite=True, which deletes those files and nothing else in out_dir. Returns (images,
    detections), plus captions with return_captions=True.
    """
    prompts = _unique_prompts(prompts)
    if n_per_prompt < 1:
        raise ValueError(f"n_per_prompt must be at least 1, got {n_per_prompt}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be at least 1, got {chunk_size}")
    if save not in SAVE_OPTIONS:
        raise ValueError(f"save must be one of {SAVE_OPTIONS}, got {save!r}")
    if residency not in RESIDENCY_OPTIONS:
        raise ValueError(f"residency must be one of {RESIDENCY_OPTIONS}, got {residency!r}")
    _check_captioning(detector, return_captions)
    swap = _swap_devices(generator, detector) if residency == "swap" else None
    out_dir = Path(out_dir)
    earlier_run = _check_out_dir(out_dir, overwrite)

    generator_fp = fingerprint(generator.name, generator.config())
    detector_fp = fingerprint(detector.name, detector.config())
    checker_device = detector.runtime_config().get("device") or generator.runtime_config().get("device")
    checker = _load_safety_checker(generator, checker_device)
    # Load the checker's weights now, before anything is written or deleted, so a checker that
    # can't load leaves out_dir as it was. Swap mode then parks it in CPU RAM until step 3.
    load_checker = getattr(checker, "load", None)
    if callable(load_checker):
        load_checker()
        if swap:
            checker.to("cpu")
    pairs = [(prompt, derive_seed(base_seed, prompt, k)) for prompt in prompts for k in range(n_per_prompt)]

    # Start: an incomplete manifest and header-only tables, so the folder is valid from the start.
    _remove(earlier_run)
    if save == "unflagged":
        (out_dir / IMAGE_DIR).mkdir(parents=True, exist_ok=True)
    now = _now()
    manifest = _new_manifest(
        now,
        source="generated",
        complete=False,
        generator=_stage_record(generator, recorded_at=now),
        safety_checker=_stage_record(checker, recorded_at=now),
        detector=_stage_record(detector, recorded_at=now),
        base_seed=int(base_seed),
        n_per_prompt=int(n_per_prompt),
        prompts=prompts,
        save=save,
        chunk_size=int(chunk_size),
        residency=residency,
    )
    tables_io.write_manifest(manifest, out_dir)
    tables_io.write_table(_images_frame([]), out_dir, "images")
    tables_io.write_table(_detections_frame([]), out_dir, "detections")
    if return_captions:
        tables_io.write_table(pd.DataFrame(columns=CAPTIONS_COLUMNS), out_dir, "captions")

    image_rows: list[dict[str, Any]] = []
    detection_rows: list[dict[str, Any]] = []
    caption_rows: list[dict[str, Any]] = []
    try:
        for start in range(0, len(pairs), chunk_size):
            chunk = pairs[start : start + chunk_size]
            # 1. Generate, once per prompt in the chunk.
            if swap:
                generator.to(swap[0])
            images: list[Image.Image] = []
            for prompt, group in groupby(chunk, key=itemgetter(0)):
                seeds = [seed for _, seed in group]
                generated = generator.generate(prompt, seeds)
                if len(generated) != len(seeds):
                    raise ValueError(f"generator returned {len(generated)} images for {len(seeds)} seeds")
                images.extend(generated)
            if swap:
                generator.to("cpu")
                checker.to(swap[1])
                detector.to(swap[1])
            # 2. Black-image check on the unfiltered images: the checker never replaces pixels, so
            # black can only be a float16 NaN failure.
            for (prompt, seed), image in zip(chunk, images):
                if _is_black(image):
                    raise RuntimeError(
                        f"generated an all-black image for prompt {prompt!r}, seed {seed}: a NaN failure "
                        "(e.g. float16 overflow in the VAE decode)"
                    )
            # 3. Safety checker, 4. detect, both on the unfiltered images.
            flags = [bool(flag) for flag in checker.check(images)]
            if len(flags) != len(images):
                raise ValueError(f"safety checker returned {len(flags)} verdicts for {len(images)} images")
            image_ids = [generated_image_id(generator_fp, prompt, seed) for prompt, seed in chunk]
            chunk_detections, chunk_captions = _detect_rows(detector, detector_fp, image_ids, images, return_captions)
            if swap:
                checker.to("cpu")
                detector.to("cpu")
            # 5. Save unflagged images only, if asked; a flagged image is never written.
            chunk_images = []
            for image_id, (prompt, seed), image, flagged in zip(image_ids, chunk, images, flags):
                image_path = None
                if save == "unflagged" and not flagged:
                    image_path = f"{IMAGE_DIR}/{image_id}.png"
                    image.save(out_dir / image_path)
                chunk_images.append(
                    {
                        "image_id": image_id,
                        "image_path": image_path,
                        "prompt": prompt,
                        "width": image.width,
                        "height": image.height,
                        "seed": seed,
                        "sd_checker_flagged": flagged,
                    }
                )
            # 6. Append: detections and captions first, images last, so an image row is on disk only
            # once its file and all of its detections are.
            tables_io.append_table(_detections_frame(chunk_detections), out_dir, "detections")
            if return_captions:
                tables_io.append_table(pd.DataFrame(chunk_captions, columns=CAPTIONS_COLUMNS), out_dir, "captions")
            tables_io.append_table(_images_frame(chunk_images), out_dir, "images")
            image_rows += chunk_images
            detection_rows += chunk_detections
            caption_rows += chunk_captions
            # 7. Drop the chunk.
            del images
            logger.info(
                "generate_and_detect: %d/%d images, %d flagged",
                len(image_rows), len(pairs), sum(row["sd_checker_flagged"] for row in image_rows),
            )
    except BaseException:
        # A failed chunk can stop with any model on any device; swap mode's resting place is
        # CPU RAM, so a retry in the same session starts from the usual state.
        if swap:
            _move_to_cpu(generator, checker, detector)
        raise

    out = _images_frame(image_rows)
    manifest.update(
        complete=True,
        n_images=len(out),
        n_flagged=int(out["sd_checker_flagged"].sum()),
        n_saved=int(out["image_path"].notna().sum()),
    )
    tables_io.write_manifest(manifest, out_dir)
    detections = _detections_frame(detection_rows)
    if return_captions:
        return out, detections, pd.DataFrame(caption_rows, columns=CAPTIONS_COLUMNS)
    return out, detections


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
    otherwise seed is missing. If df has an sd_checker_flagged column it becomes
    images.sd_checker_flagged (nullable boolean), e.g. when re-importing a generate_and_detect
    images table; otherwise it is missing, since images_from_files runs no checker. Other
    columns of `df` pass through.

    Writes images.csv and manifest.json into out_dir. Raises FileExistsError if out_dir holds
    any file the package writes (as in generate_and_detect), unless overwrite=True, which
    deletes those files and nothing else once the new images are read. ValueError if an input
    path is one of the files overwrite=True would delete.
    """
    for col in (prompt_col, image_col):
        if col not in df.columns:
            raise ValueError(f"df has no column {col!r}")
    if df[prompt_col].isna().any():
        raise ValueError(f"{int(df[prompt_col].isna().sum())} rows have no prompt")
    out_dir = Path(out_dir)
    earlier_run = _check_out_dir(out_dir, overwrite)
    doomed = {p.resolve() for p in earlier_run}
    inputs = [v for v in df[image_col] if isinstance(v, (str, Path)) and Path(v).resolve() in doomed]
    if inputs:
        raise ValueError(
            f"{len(inputs)} input images are files of the earlier run in {out_dir} (e.g. {inputs[0]}), "
            "which overwrite=True would delete; copy them elsewhere first"
        )
    extra_cols = [c for c in df.columns if c not in (prompt_col, image_col, *IMAGES_COLUMNS)]
    has_seed = "seed" in df.columns and "seed" not in (prompt_col, image_col)
    has_flag = "sd_checker_flagged" in df.columns and "sd_checker_flagged" not in (prompt_col, image_col)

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
                # Kept if given; otherwise missing: datasets are not checked (v2: optional check).
                "sd_checker_flagged": record["sd_checker_flagged"] if has_flag else pd.NA,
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
    out["sd_checker_flagged"] = pd.array(
        [pd.NA if pd.isna(f) else f for f in out["sd_checker_flagged"]], dtype="boolean"
    )
    # The earlier run's files go only now, once every input has been read; this run's own PNGs
    # (same names, same content) are kept.
    written = {(out_dir / p).resolve() for p in out["image_path"] if not Path(p).is_absolute()}
    _remove([p for p in earlier_run if p.resolve() not in written])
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
    Every detection is kept; nothing is deduplicated. Raises ValueError for images without an
    image_path (generated with save="none", or flagged), which have no file to read.

    return_captions=True also returns the captions table [image_id, caption, detector], for
    detectors that caption images (those with a detect_with_captions method, e.g. Florence-2
    with task="caption_grounding"). It then returns (detections, captions).
    """
    validate_images(images)
    _check_captioning(detector, return_captions)
    unsaved = images["image_path"].isna()
    if unsaved.any():
        raise ValueError(
            f"{int(unsaved.sum())} images have no image_path (not saved, or flagged by the safety "
            "checker); detect needs image files"
        )
    detector_fp = fingerprint(detector.name, detector.config())
    rows = []
    caption_rows = []
    for start in range(0, len(images), chunk_size):
        chunk = images.iloc[start : start + chunk_size]
        opened = [Image.open(tables_io.resolve_image_path(p, image_root)) for p in chunk["image_path"]]
        try:
            chunk_rows, chunk_captions = _detect_rows(
                detector, detector_fp, list(chunk["image_id"]), opened, return_captions
            )
        finally:
            for image in opened:
                image.close()
        rows += chunk_rows
        caption_rows += chunk_captions
        logger.info("detect: %d/%d images", start + len(chunk), len(images))
    out = _detections_frame(rows)
    if return_captions:
        return out, pd.DataFrame(caption_rows, columns=CAPTIONS_COLUMNS)
    return out


def _check_captioning(detector: Detector, return_captions: bool) -> None:
    if return_captions and not hasattr(detector, "detect_with_captions"):
        raise TypeError(f"detector {detector.name!r} does not produce captions (no detect_with_captions method)")


def _detect_rows(
    detector: Detector,
    detector_fp: str,
    image_ids: Sequence[str],
    images: Sequence[Image.Image],
    return_captions: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run `detector` on one chunk of images; return its detection rows and caption rows."""
    if return_captions:
        captions, results = detector.detect_with_captions(images)
        caption_rows = [{"image_id": i, "caption": c, "detector": detector.name} for i, c in zip(image_ids, captions)]
    else:
        results = detector.detect(images)
        caption_rows = []
    if len(results) != len(image_ids):
        raise ValueError(f"detector returned {len(results)} results for {len(image_ids)} images")
    rows = [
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
        for image_id, dets in zip(image_ids, results)
        for index, d in enumerate(dets)
    ]
    return rows, caption_rows


def _detections_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=DETECTIONS_COLUMNS)
    # Always float, so a chunk whose boxes happen to be integers is written as 0.0, not 0, and
    # appended files don't depend on how the run was chunked.
    out[[*BOX_COLUMNS, "score"]] = out[[*BOX_COLUMNS, "score"]].astype(float)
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
