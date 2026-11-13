"""SDXL-Lightning Generator (4-step), through diffusers.

Needs `pip install concept_to_concept[diffusers]`.

Settings follow the paper (Table 3: ByteDance/SDXL-Lightning 4-step, 4 inference steps,
guidance 0), the old codebase's sdxl_lightning generator and the model card: the SDXL base
pipeline with its UNet replaced by the Lightning 4-step UNet, and an Euler scheduler with
trailing timesteps.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PIL import Image

from ._diffusers import show_float32_warning_once


class SDXLLightningGenerator:
    """Generate images with SDXL-Lightning.

    Each image gets its own torch.Generator seeded with its seed, so its initial noise is
    batch-independent. The final pixels can still differ slightly with batch_size (fp16 batched
    kernels; visually identical). batch_size=1 (the default) reproduces the old pipeline's
    images exactly.

    generator_device is the device the initial noise is drawn on. It changes the noise for a
    given seed (CUDA and CPU generators differ), so it is part of config() and the fingerprint.
    It defaults to the execution device. The execution device, batch size and offloading are
    runtime settings and are not fingerprinted.

    The pipeline loads on the first call to generate().

    Generate with pipeline.generate_and_detect. generate() is internal: it is the Generator
    method that generate_and_detect calls, and it returns unfiltered images.
    """

    name = "sdxl-lightning"

    def __init__(
        self,
        base_model: str = "stabilityai/stable-diffusion-xl-base-1.0",
        base_revision: str | None = None,
        base_variant: str | None = "fp16",
        unet_repo: str = "ByteDance/SDXL-Lightning",
        unet_filename: str = "sdxl_lightning_4step_unet.safetensors",
        unet_revision: str | None = None,
        num_inference_steps: int = 4,
        guidance_scale: float = 0.0,
        height: int = 1024,
        width: int = 1024,
        dtype: str | None = None,
        generator_device: str | None = None,
        device: str | None = None,
        batch_size: int = 1,
        cpu_offload: bool = False,
    ):
        import torch

        self.base_model = base_model
        self.base_revision = base_revision
        self.base_variant = base_variant
        self.unet_repo = unet_repo
        self.unet_filename = unet_filename
        self.unet_revision = unet_revision
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = float(guidance_scale)
        self.height = height
        self.width = width
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or ("float16" if self.device.startswith("cuda") else "float32")
        # Only the device type matters for the noise, not the index ("cuda:1" draws like "cuda").
        self.generator_device = (generator_device or self.device).split(":")[0]
        self.batch_size = batch_size
        self.cpu_offload = cpu_offload
        self._pipe = None

    def config(self) -> dict[str, Any]:
        return {
            "base_model": self.base_model,
            "base_revision": self.base_revision,
            "base_variant": self.base_variant,
            "unet_repo": self.unet_repo,
            "unet_filename": self.unet_filename,
            "unet_revision": self.unet_revision,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "scheduler": {"class": "EulerDiscreteScheduler", "timestep_spacing": "trailing"},
            "height": self.height,
            "width": self.width,
            "dtype": self.dtype,
            "generator_device": self.generator_device,
        }

    def runtime_config(self) -> dict[str, Any]:
        return {"device": self.device, "batch_size": self.batch_size, "cpu_offload": self.cpu_offload}

    def safety_checker_source(self) -> None:
        """SDXL ships no safety checker, so generate_and_detect uses the default one."""
        return None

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
        from diffusers import EulerDiscreteScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        show_float32_warning_once()  # before the first cast below
        torch_dtype = getattr(torch, self.dtype)
        unet_config = UNet2DConditionModel.load_config(self.base_model, subfolder="unet", revision=self.base_revision)
        unet = UNet2DConditionModel.from_config(unet_config)
        weights = hf_hub_download(self.unet_repo, self.unet_filename, revision=self.unet_revision)
        unet.load_state_dict(load_file(weights, device="cpu"))
        unet.to(dtype=torch_dtype)

        pipe = StableDiffusionXLPipeline.from_pretrained(
            self.base_model,
            unet=unet,
            torch_dtype=torch_dtype,
            variant=self.base_variant,
            revision=self.base_revision,
        )
        pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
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
            with torch.inference_mode():
                result = self._pipe(
                    prompt=[prompt] * len(batch),
                    num_inference_steps=self.num_inference_steps,
                    guidance_scale=self.guidance_scale,
                    height=self.height,
                    width=self.width,
                    generator=generators,
                )
            images.extend(result.images)
        return images
