"""Florence-2 Detector, loaded natively through transformers (no trust_remote_code).

Needs `pip install concept_to_concept[florence]` (transformers>=4.56,<5).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PIL import Image

from ..interfaces import RawDetection

CAPTION_GROUNDING = "caption_grounding"
CAPTION_TASK = "<MORE_DETAILED_CAPTION>"
GROUNDING_TASK = "<CAPTION_TO_PHRASE_GROUNDING>"
# Single-pass tasks whose output is {"bboxes": [...], "labels": [...]}.
BOX_TASKS = ("<OD>", "<DENSE_REGION_CAPTION>")


def _use_float_coordinates(post_processor: Any) -> None:
    """Make `post_processor` return box coordinates as floats at bin centres.

    The native Florence2PostProcessor.dequantize (transformers 4.56–4.57) computes
    (bin + 0.5) * size / bins, like the original Microsoft code, but then truncates the result
    to int, shifting every coordinate down by up to one pixel. This replaces the method on this
    one instance with the original float behaviour.
    """
    import torch

    bins_w, bins_h = post_processor.quantize_bins

    def dequantize(locations: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        # float32, as in the original code, so coordinates match it exactly.
        scale = torch.tensor([size[0] / bins_w, size[1] / bins_h], dtype=torch.float32)
        if locations.shape[-1] == 4:
            scale = scale.repeat(2)
        elif locations.shape[-1] != 2:
            raise ValueError(f"last dim must be 2 or 4, got {locations.shape[-1]}")
        return (locations.to(torch.float32) + 0.5) * scale

    post_processor.dequantize = dequantize


def _load_processor(model_id: str, revision: str | None, use_fast: bool) -> Any:
    """Florence2Processor with the image processor picked by use_fast and a fast tokenizer.

    Both components are loaded explicitly. Florence2Processor.from_pretrained(use_fast=...) passes
    use_fast to the tokenizer too, and the slow BartTokenizer decodes grounding output with spaces
    between the <loc_*> tokens, which post-processing doesn't parse, so every image gets no boxes.
    """
    from transformers import AutoImageProcessor, AutoTokenizer, Florence2Processor

    image_processor = AutoImageProcessor.from_pretrained(model_id, revision=revision, use_fast=use_fast)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, use_fast=True)
    processor = Florence2Processor.from_pretrained(
        model_id, revision=revision, image_processor=image_processor, tokenizer=tokenizer
    )
    _use_float_coordinates(processor.post_processor)
    return processor


class Florence2Detector:
    """Detect and localize concepts with Florence-2.

    task="caption_grounding" (default) runs two passes per image: <MORE_DETAILED_CAPTION>,
    then <CAPTION_TO_PHRASE_GROUNDING> on that caption, giving one detection per grounded
    phrase box. task="<OD>" or "<DENSE_REGION_CAPTION>" runs a single pass.
    Florence-2 gives no confidence scores, so score is always None.

    use_fast picks the image processor. It is pinned to False (the slow processor, which
    v0.1.0 also used) and fingerprinted, because transformers warns that its default will
    change to the fast one, which gives slightly different outputs. The tokenizer is always
    the fast one, as in v0.1.0 (the slow one breaks grounding; see _load_processor), and
    config() records that as tokenizer_use_fast.

    The model loads on the first call to detect().
    """

    name = "florence2"

    def __init__(
        self,
        model_id: str = "florence-community/Florence-2-large",
        revision: str | None = None,
        task: str = CAPTION_GROUNDING,
        dtype: str | None = None,
        num_beams: int = 3,
        max_new_tokens: int = 1024,
        use_fast: bool = False,
        device: str | None = None,
        batch_size: int = 1,
    ):
        if task != CAPTION_GROUNDING and task not in BOX_TASKS:
            raise ValueError(f"task must be {CAPTION_GROUNDING!r} or one of {BOX_TASKS}, got {task!r}")
        import torch

        self.model_id = model_id
        self.revision = revision
        self.task = task
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # float16 is the reference setting on GPU; CPUs run Florence-2 in float32.
        self.dtype = dtype or ("float16" if self.device.startswith("cuda") else "float32")
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self.use_fast = use_fast
        self.batch_size = batch_size
        self._model = None
        self._processor = None

    def config(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "task": self.task,
            "dtype": self.dtype,
            "num_beams": self.num_beams,
            "max_new_tokens": self.max_new_tokens,
            "use_fast": self.use_fast,
            "tokenizer_use_fast": True,
        }

    def runtime_config(self) -> dict[str, Any]:
        return {"device": self.device, "batch_size": self.batch_size}

    def to(self, device: str) -> None:
        """Move the loaded model's weights (pipeline.generate_and_detect, residency="swap").

        Does nothing before the model is loaded. Inputs still go to self.device, so the model
        must be back there before detect() is called.
        """
        if self._model is not None:
            self._model.to(device)

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import Florence2ForConditionalGeneration

        self._torch_dtype = getattr(torch, self.dtype)
        self._model = (
            Florence2ForConditionalGeneration.from_pretrained(
                self.model_id, revision=self.revision, dtype=self._torch_dtype
            )
            .to(self.device)
            .eval()
        )
        self._processor = _load_processor(self.model_id, self.revision, self.use_fast)

    def _run(self, images: list[Image.Image], task: str, texts: list[str] | None = None) -> list[Any]:
        """Run one Florence-2 task on a batch and return each image's parsed answer."""
        import torch

        prompts = [task + text for text in texts] if texts is not None else [task] * len(images)
        inputs = self._processor(text=prompts, images=images, return_tensors="pt", padding=True)
        inputs = inputs.to(self.device, self._torch_dtype)
        with torch.inference_mode():
            generated = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                num_beams=self.num_beams,
                do_sample=False,
                early_stopping=False,
            )
        texts_out = self._processor.batch_decode(generated, skip_special_tokens=False)
        return [
            self._processor.post_process_generation(text, task=task, image_size=(image.width, image.height))[task]
            for text, image in zip(texts_out, images)
        ]

    def detect_with_captions(
        self, images: Sequence[Image.Image]
    ) -> tuple[list[str | None], list[list[RawDetection]]]:
        """Like detect(), but also return each image's caption (None for single-pass tasks)."""
        self._load()
        captions: list[str | None] = []
        detections: list[list[RawDetection]] = []
        for start in range(0, len(images), self.batch_size):
            batch = [image.convert("RGB") for image in images[start : start + self.batch_size]]
            if self.task == CAPTION_GROUNDING:
                batch_captions = self._run(batch, CAPTION_TASK)
                answers = self._run(batch, GROUNDING_TASK, batch_captions)
            else:
                batch_captions = [None] * len(batch)
                answers = self._run(batch, self.task)
            captions.extend(batch_captions)
            detections.extend(
                [RawDetection(label, *box) for label, box in zip(answer["labels"], answer["bboxes"])]
                for answer in answers
            )
        return captions, detections

    def detect(self, images: Sequence[Image.Image]) -> list[list[RawDetection]]:
        return self.detect_with_captions(images)[1]
