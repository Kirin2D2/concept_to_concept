"""Florence-2 detector pieces that run without downloading the model."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from concept_to_concept.models.florence2 import Florence2Detector, _use_float_coordinates  # noqa: E402


class FakePostProcessor:
    quantize_bins = (1000, 1000)

    def dequantize(self, locations, size):  # the native behaviour: truncate to int
        return ((locations + 0.5) * torch.tensor([size[0] / 1000, size[1] / 1000] * 2)).int()


def test_float_coordinates_at_bin_centres():
    post = FakePostProcessor()
    _use_float_coordinates(post)
    boxes = post.dequantize(torch.tensor([[292, 204, 710, 751]]), size=(1024, 1024))
    assert boxes.dtype == torch.float32
    # Values the original microsoft/Florence-2-large code produced for these bins.
    assert boxes[0].tolist() == pytest.approx([299.52, 209.408, 727.552, 769.536], abs=1e-4)
    points = post.dequantize(torch.tensor([[0, 999]]), size=(500, 200))
    assert points[0].tolist() == pytest.approx([0.25, 199.9])


def test_config_excludes_runtime_settings():
    detector = Florence2Detector(device="cpu", batch_size=8)
    assert "device" not in detector.config() and "batch_size" not in detector.config()
    assert detector.runtime_config() == {"device": "cpu", "batch_size": 8}
    assert detector.config()["dtype"] == "float32"  # CPU default
    assert detector.config()["task"] == "caption_grounding"


def test_use_fast_pinned_and_fingerprinted():
    from concept_to_concept.ids import fingerprint

    detector = Florence2Detector(device="cpu")
    assert detector.config()["use_fast"] is False
    assert detector.config()["tokenizer_use_fast"] is True
    fast = Florence2Detector(device="cpu", use_fast=True)
    assert fingerprint(fast.name, fast.config()) != fingerprint(detector.name, detector.config())


def test_use_fast_reaches_only_the_image_processor(monkeypatch):
    import sys

    import transformers

    # Resolve the lazy names first: the first lookup replaces sys.modules["transformers"], so a
    # patch made before it would land on a module object that _load no longer imports from.
    for name in ("AutoImageProcessor", "AutoTokenizer", "Florence2Processor", "Florence2ForConditionalGeneration"):
        getattr(transformers, name)
    transformers = sys.modules["transformers"]
    calls = []

    def recorder(kind, result=None):
        class Fake:
            post_processor = FakePostProcessor()

            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                calls.append((kind, kwargs))
                return result or cls()

            def to(self, device):
                return self

            def eval(self):
                return self

        return Fake

    monkeypatch.setattr(transformers, "Florence2ForConditionalGeneration", recorder("model"))
    monkeypatch.setattr(transformers, "AutoImageProcessor", recorder("image_processor", "IP"))
    monkeypatch.setattr(transformers, "AutoTokenizer", recorder("tokenizer", "TOK"))
    monkeypatch.setattr(transformers, "Florence2Processor", recorder("processor"))
    for use_fast in (False, True):
        Florence2Detector(device="cpu", use_fast=use_fast)._load()
    by_kind = {}
    for kind, kwargs in calls:
        by_kind.setdefault(kind, []).append(kwargs)
    assert [k["use_fast"] for k in by_kind["image_processor"]] == [False, True]
    assert [k["use_fast"] for k in by_kind["tokenizer"]] == [True, True]
    for kwargs in by_kind["processor"]:
        assert "use_fast" not in kwargs
        assert kwargs["image_processor"] == "IP" and kwargs["tokenizer"] == "TOK"


def test_real_processor_parses_grounding_output():
    """With the real processor files (small; skipped if not in the HF cache): the tokenizer is fast
    and a decoded grounding answer parses to boxes. The slow tokenizer, which use_fast=False used
    to load through Florence2Processor.from_pretrained, decodes this to no boxes at all."""
    from concept_to_concept.models.florence2 import GROUNDING_TASK, _load_processor

    try:
        processor = _load_processor("florence-community/Florence-2-large", None, use_fast=False)
    except OSError as e:
        pytest.skip(f"Florence-2 processor files not available: {e}")
    assert type(processor.image_processor).__name__ == "CLIPImageProcessor"  # slow, as in v0.1.0
    assert processor.tokenizer.is_fast
    answer = "</s><s>a young woman<loc_295><loc_154><loc_539><loc_937>path<loc_3><loc_482><loc_994><loc_995></s>"
    ids = processor.tokenizer([answer], add_special_tokens=False, return_tensors="pt").input_ids
    decoded = processor.batch_decode(ids, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(decoded, task=GROUNDING_TASK, image_size=(1024, 1024))[GROUNDING_TASK]
    assert parsed["labels"] == ["a young woman", "path"]
    assert parsed["bboxes"][0] == pytest.approx([302.592, 158.208, 552.448, 960.0], abs=1e-3)


def test_unknown_task():
    with pytest.raises(ValueError, match="task"):
        Florence2Detector(task="<CAPTION>")
