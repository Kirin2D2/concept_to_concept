"""Deterministic seeds and IDs. See docs/functions_spec.md, IDS.

Every ID is a hash of its inputs, so IDs don't change when prompts are reordered or added,
and don't collide across runs or generators. Inputs are encoded as a JSON list before
hashing, so no choice of prompt text can make two different inputs encode the same way.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def _sha256(parts: list[Any]) -> str:
    return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()


def fingerprint(name: str, config: dict[str, Any]) -> str:
    """Identify a stage by its name and its model and sampling settings.

    `config` must hold only settings that define the model and sampling (model ID, revision,
    dtype, steps, ...), never runtime settings such as device, batch size or paths, so the
    fingerprint is stable across machines. Values must be JSON-serializable.
    """
    return json.dumps([name, config], sort_keys=True, separators=(",", ":"))


def derive_seed(base_seed: int, prompt: str, k: int) -> int:
    """Seed for the k-th image of `prompt`, in [0, 2**32)."""
    return int(_sha256([int(base_seed), prompt, int(k)]), 16) % 2**32


def generated_image_id(generator_fingerprint: str, prompt: str, seed: int) -> str:
    return _sha256([generator_fingerprint, prompt, int(seed)])[:16]


def file_image_id(data: bytes) -> str:
    """ID of a user-supplied image: a hash of its file bytes."""
    return hashlib.sha256(data).hexdigest()[:16]


def detection_id(image_id: str, detector_fingerprint: str, index: int) -> str:
    """ID of the `index`-th detection in the detector's output for `image_id`."""
    return _sha256([image_id, detector_fingerprint, int(index)])[:16]
