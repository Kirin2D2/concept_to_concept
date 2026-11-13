"""Generic text-to-image Generator for diffusers models, alongside SDXLLightningGenerator.

Needs `pip install concept_to_concept[diffusers]`.

The pipeline class is the one diffusers' AutoPipelineForText2Image would pick for the model:
it is read from model_index.json and mapped with AutoPipelineForText2Image's own table.
SDXLLightningGenerator stays separate (and unchanged, so CS1 image IDs stay stable): it swaps
in a UNet and a scheduler that a model_index.json can't express.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Sequence
from typing import Any

from PIL import Image

from ._diffusers import show_float32_warning_once


class DiffusersGenerator:
    """Generate images with any diffusers text-to-image model on the Hugging Face Hub.

    num_inference_steps, guidance_scale, height and width have no defaults: good values differ
    by model, and a hidden default would be fingerprinted without anyone choosing it.

    Seeding is as in SDXLLightningGenerator: one torch.Generator per image, on
    generator_device, so the initial noise of an image doesn't depend on its batch.
    generator_device is part of config(); the execution device, batch size and offloading are
    runtime settings.

    negative_prompt applies to every prompt. None and "" are recorded as different values; SDXL
    generates differently for them (zero negative embeddings for None), SD 1.x/2.x do not.

    config() needs the pipeline class before the weights load. It reads model_index.json from
    the Hub (or the HF cache) on the first call and caches the class. The pipeline loads on the
    first call to generate().

    Generate with pipeline.generate_and_detect. generate() is internal: it is the Generator
    method that generate_and_detect calls, and it returns unfiltered images. A model that
    ships a safety checker is loaded without it (safety_checker=None), so the pipeline can't
    black out images before detection; safety_checker_source() tells generate_and_detect
    which checker to run instead.
    """

    name = "diffusers"

    def __init__(
        self,
        model_id: str,
        *,
        revision: str | None = None,
        num_inference_steps: int,
        guidance_scale: float,
        height: int,
        width: int,
        dtype: str | None = None,
        variant: str | None = None,
        negative_prompt: str | None = None,
        generator_device: str | None = None,
        device: str | None = None,
        batch_size: int = 1,
        cpu_offload: bool = False,
    ):
        import torch

        # diffusers applies classifier-free guidance only when guidance_scale > 1; below that the
        # negative prompt would be ignored without warning.
        if negative_prompt is not None and guidance_scale <= 1:
            raise ValueError(
                f"negative_prompt needs guidance_scale > 1 (got {guidance_scale}); "
                "diffusers ignores it without classifier-free guidance"
            )
        self.model_id = model_id
        self.revision = revision
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = float(guidance_scale)
        self.height = height
        self.width = width
        self.variant = variant
        self.negative_prompt = negative_prompt
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or ("float16" if self.device.startswith("cuda") else "float32")
        # Only the device type matters for the noise, not the index ("cuda:1" draws like "cuda").
        self.generator_device = (generator_device or self.device).split(":")[0]
        self.batch_size = batch_size
        self.cpu_offload = cpu_offload
        self._pipeline_cls = None
        self._safety_checker_entry = None
        self._pipe = None

    def config(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "variant": self.variant,
            "dtype": self.dtype,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "height": self.height,
            "width": self.width,
            "negative_prompt": self.negative_prompt,
            "generator_device": self.generator_device,
            "pipeline_class": self._pipeline_class().__name__,
        }

    def runtime_config(self) -> dict[str, Any]:
        return {"device": self.device, "batch_size": self.batch_size, "cpu_offload": self.cpu_offload}

    def _pipeline_class(self) -> type:
        if self._pipeline_cls is None:
            cls, self._safety_checker_entry = _resolve_pipeline_class(self.model_id, self.revision)
            if self.negative_prompt is not None:
                params = inspect.signature(cls.__call__).parameters
                if "negative_prompt" not in params:
                    raise ValueError(f"{cls.__name__} takes no negative_prompt; use negative_prompt=None")
                if "true_cfg_scale" in params:
                    raise ValueError(
                        f"{cls.__name__} uses negative_prompt only with true_cfg_scale > 1, which "
                        "DiffusersGenerator doesn't set, so it would be ignored; use negative_prompt=None"
                    )
            self._pipeline_cls = cls
        return self._pipeline_cls

    def safety_checker_source(self) -> dict[str, Any] | None:
        """The model's own StableDiffusionSafetyChecker ({model_id, revision, subfolder, variant}),
        or None.

        Read from model_index.json. variant is this generator's, so the checker loads the same
        weights file variant as the pipeline. NotImplementedError for a checker of another class.
        """
        self._pipeline_class()
        entry = self._safety_checker_entry
        if not entry or entry[-1] is None:
            return None
        if entry[-1] != "StableDiffusionSafetyChecker":
            raise NotImplementedError(
                f"{self.model_id} ships a {entry[-1]} safety checker; v0.3 supports only StableDiffusionSafetyChecker"
            )
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "subfolder": "safety_checker",
            "variant": self.variant,
        }

    def to(self, device: str) -> None:
        """Move the loaded pipeline's weights (pipeline.generate_and_detect, residency="swap").

        Does nothing before the pipeline is loaded; it then loads onto `device` as configured.
        """
        if self._pipe is not None:
            self._pipe.to(device)

    def _load(self) -> None:
        if self._pipe is not None:
            return
        import torch

        show_float32_warning_once()  # before the first cast below
        cls = self._pipeline_class()
        # A pipeline's own checker would black out flagged images before detection sees them;
        # generate_and_detect runs the checker itself (safety_checker_source).
        no_checker = (
            {"safety_checker": None, "requires_safety_checker": False}
            if "safety_checker" in inspect.signature(cls.__init__).parameters
            else {}
        )
        pipe = cls.from_pretrained(
            self.model_id,
            revision=self.revision,
            variant=self.variant,
            torch_dtype=getattr(torch, self.dtype),
            **no_checker,
        )
        pipe.set_progress_bar_config(disable=True)
        if self.cpu_offload:
            pipe.enable_model_cpu_offload(device=self.device)
        else:
            pipe.to(self.device)
        self._pipe = pipe

    def generate(self, prompt: str, seeds: Sequence[int]) -> list[Image.Image]:
        """Internal: called by pipeline.generate_and_detect. Returns unfiltered images."""
        import torch

        self._load()
        images: list[Image.Image] = []
        for start in range(0, len(seeds), self.batch_size):
            batch = [int(s) for s in seeds[start : start + self.batch_size]]
            generators = [torch.Generator(self.generator_device).manual_seed(s) for s in batch]
            # Pipelines without a negative_prompt parameter get none. It is passed as a list
            # because SD 1.x/2.x reject a str negative prompt next to a list of prompts.
            extra = {} if self.negative_prompt is None else {"negative_prompt": [self.negative_prompt] * len(batch)}
            with torch.inference_mode():
                result = self._pipe(
                    prompt=[prompt] * len(batch),
                    num_inference_steps=self.num_inference_steps,
                    guidance_scale=self.guidance_scale,
                    height=self.height,
                    width=self.width,
                    generator=generators,
                    **extra,
                )
            images.extend(result.images)
        return images


def _resolve_pipeline_class(model_id: str, revision: str | None) -> tuple[type, list | None]:
    """The pipeline class AutoPipelineForText2Image would load for model_id at revision, and
    model_index.json's safety_checker entry (e.g. ["stable_diffusion", "StableDiffusionSafetyChecker"],
    [null, null], or None when absent)."""
    import diffusers
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        from diffusers.pipelines.auto_pipeline import AUTO_TEXT2IMAGE_PIPELINES_MAPPING, _get_task_class
    except ImportError as e:
        raise ImportError(
            "DiffusersGenerator maps pipeline classes with AutoPipelineForText2Image's internal "
            f"_get_task_class, which the installed diffusers {diffusers.__version__} doesn't have"
        ) from e
    try:
        path = hf_hub_download(model_id, "model_index.json", revision=revision)
    except LocalEntryNotFoundError as e:
        raise OSError(
            f"can't resolve the pipeline class of {model_id} (revision {revision}): the Hugging Face Hub "
            "can't be reached (offline?) and model_index.json is not in the HF cache"
        ) from e
    with open(path, encoding="utf-8") as f:
        model_index = json.load(f)
    cls = _get_task_class(AUTO_TEXT2IMAGE_PIPELINES_MAPPING, model_index["_class_name"])
    return cls, model_index.get("safety_checker")
