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
    fast = Florence2Detector(device="cpu", use_fast=True)
    assert fingerprint(fast.name, fast.config()) != fingerprint(detector.name, detector.config())


def test_load_passes_use_fast_to_the_processor(monkeypatch):
    import sys

    import transformers

    # Resolve the lazy names first: the first lookup replaces sys.modules["transformers"], so a
    # patch made before it would land on a module object that _load no longer imports from.
    transformers.Florence2Processor, transformers.Florence2ForConditionalGeneration
    transformers = sys.modules["transformers"]
    calls = []

    class FakeModel:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

    class FakeProcessor:
        post_processor = FakePostProcessor()

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            calls.append(kwargs)
            return cls()

    monkeypatch.setattr(transformers, "Florence2ForConditionalGeneration", FakeModel)
    monkeypatch.setattr(transformers, "Florence2Processor", FakeProcessor)
    for use_fast in (False, True):
        Florence2Detector(device="cpu", use_fast=use_fast)._load()
    assert [c["use_fast"] for c in calls] == [False, True]


def test_unknown_task():
    with pytest.raises(ValueError, match="task"):
        Florence2Detector(task="<CAPTION>")
