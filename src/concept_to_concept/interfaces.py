"""Interfaces for the model-backed pipeline stages.

Each interface is named after its stage in docs/project_overview.md:
    Generator        → MODE / inference time
    Detector         → DETECT & LOCALIZE CONCEPTS
    ConceptExtractor → FILTER + CLEAN

Any class with the right attributes and methods satisfies an interface; no subclassing needed.

config() returns only settings that define the model and sampling (model ID, revision, dtype,
steps, task, ...). It feeds the fingerprint, and therefore the IDs. runtime_config() returns
settings that don't change what is requested (device, batch size, paths). Both are recorded
in manifest.json. Values must be JSON-serializable.

Optional methods, outside the Protocols (pipeline.generate_and_detect looks them up):
    Generator.to(device), Detector.to(device): move the weights, for residency="swap".
    Generator.safety_checker_source() -> dict | None: the model's own
        StableDiffusionSafetyChecker as {"model_id", "revision", "subfolder"}, or None for the
        default checker. A missing method means the default.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from PIL import Image


@dataclass(frozen=True)
class RawDetection:
    """One raw detector output: a label and its xyxy box in absolute pixels."""

    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    score: float | None = None


@runtime_checkable
class Generator(Protocol):
    name: str

    def config(self) -> dict[str, Any]: ...

    def runtime_config(self) -> dict[str, Any]: ...

    def generate(self, prompt: str, seeds: Sequence[int]) -> list[Image.Image]:
        """One image per seed, in the same order, unfiltered.

        Internal, not public API: this is the method a generator implements, and only
        pipeline.generate_and_detect calls it. Users generate with generate_and_detect, which
        runs the safety checker and never writes a flagged image.
        """
        ...


@runtime_checkable
class Detector(Protocol):
    name: str

    def config(self) -> dict[str, Any]: ...

    def runtime_config(self) -> dict[str, Any]: ...

    def detect(self, images: Sequence[Image.Image]) -> list[list[RawDetection]]:
        """Detections for each image, in the same order. An image may have none."""
        ...


@runtime_checkable
class ConceptExtractor(Protocol):
    name: str

    def config(self) -> dict[str, Any]: ...

    def runtime_config(self) -> dict[str, Any]: ...

    def extract(self, raw_labels: Sequence[str]) -> list[list[str]]:
        """Zero or more concepts for each raw label, in the same order."""
        ...
