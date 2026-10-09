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


def test_unknown_task():
    with pytest.raises(ValueError, match="task"):
        Florence2Detector(task="<CAPTION>")
