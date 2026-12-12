"""diffusers' StableDiffusionSafetyChecker as a pipeline stage (docs/functions_spec.md, SAFE GENERATION).

Needs `pip install concept_to_concept[diffusers]`.

generate_and_detect builds this itself (pipeline._load_safety_checker); it can't be turned off
or replaced through the public API. Only the per-image verdict is used: the checker's
blacked-out images are never kept, and detection runs on the unfiltered image.

Limits (see the spec): one verdict per whole image, no localization, sexual content only
(17 fixed concept embeddings and 3 "special care" ones), it sees a 224x224 centre crop, and it
is bypassable. Its recall on our generators is untested. False does not mean safe.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PIL import Image

# The CompVis weights, as safetensors. Bit-identical to CompVis/stable-diffusion-safety-checker
# at cb41f3a270d63d454d385fc2e4f571c487c253c5, which ships only a pickle
# (all 396 tensors compared in the v0.3 QA).
DEFAULT_MODEL_ID = "CompVis/stable-diffusion-v1-4"
DEFAULT_REVISION = "133a221b8aa7292a167afc5127cb63fb5005638b"
CHECKER_CLASS = "StableDiffusionSafetyChecker"


class SDSafetyChecker:
    """Flag images with StableDiffusionSafetyChecker. check() returns one bool per image.

    The weights load on load() or, at the latest, the first call to check()
    (generate_and_detect calls load() before it writes anything). It runs in float16 on CUDA
    and float32 on CPU, batch_size images at a time (a runtime setting).

    variant selects a weights file variant (e.g. "fp16" for safety_checker/model.fp16.safetensors),
    as for the generator that ships the checker; None loads the default file.
    """

    name = "sd-safety-checker"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        revision: str | None = DEFAULT_REVISION,
        safety_checker_subfolder: str = "safety_checker",
        feature_extractor_subfolder: str = "feature_extractor",
        variant: str | None = None,
        device: str | None = None,
        batch_size: int = 8,
    ):
        import torch

        self.model_id = model_id
        self.revision = revision
        self.safety_checker_subfolder = safety_checker_subfolder
        self.feature_extractor_subfolder = feature_extractor_subfolder
        self.variant = variant
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = "float16" if self.device.startswith("cuda") else "float32"
        self.batch_size = batch_size
        self._model = None
        self._processor = None
        self._weights_device: str | None = None  # where the weights are now; to() changes it

    def config(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "safety_checker_subfolder": self.safety_checker_subfolder,
            "feature_extractor_subfolder": self.feature_extractor_subfolder,
            "variant": self.variant,
            "class": CHECKER_CLASS,
            "dtype": self.dtype,
            "always_on": True,
        }

    def runtime_config(self) -> dict[str, Any]:
        return {"device": self.device, "batch_size": self.batch_size}

    def load(self) -> None:
        """Load the weights onto self.device, if not loaded yet."""
        if self._model is not None:
            return
        import torch
        from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
        from transformers import CLIPImageProcessor

        self._processor = CLIPImageProcessor.from_pretrained(
            self.model_id, subfolder=self.feature_extractor_subfolder, revision=self.revision
        )
        self._model = (
            StableDiffusionSafetyChecker.from_pretrained(
                self.model_id,
                subfolder=self.safety_checker_subfolder,
                revision=self.revision,
                variant=self.variant,
                torch_dtype=getattr(torch, self.dtype),
            )
            .to(self.device)
            .eval()
        )
        self._weights_device = self.device

    def to(self, device: str) -> None:
        """Move the weights (residency="swap") and send check()'s inputs there from now on.

        Does nothing before the weights are loaded; they then load onto self.device.
        """
        if self._model is not None:
            self._model.to(device)
            self._weights_device = device

    def check(self, images: Sequence[Image.Image]) -> list[bool]:
        import numpy as np
        import torch

        self.load()
        flags: list[bool] = []
        for start in range(0, len(images), self.batch_size):
            batch = [image.convert("RGB") for image in images[start : start + self.batch_size]]
            clip_input = self._processor(batch, return_tensors="pt").pixel_values
            clip_input = clip_input.to(self._weights_device, getattr(torch, self.dtype))
            # forward() blacks out images[idx] for each flagged idx; we use only the verdicts, so it
            # gets a 1x1 placeholder per image instead of full-size copies.
            placeholder = np.zeros((len(batch), 1, 1, 3), dtype=np.float32)
            with torch.inference_mode():
                _, has_nsfw = self._model(clip_input=clip_input, images=placeholder)
            flags.extend(bool(flag) for flag in has_nsfw)
        return flags
