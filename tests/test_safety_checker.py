"""SDSafetyChecker. CPU tests use a tiny, randomly initialised StableDiffusionSafetyChecker (no
download) to run diffusers' own forward(), including its black-out path. Recall is never tested:
no test uses real NSFW content, and positive examples are deliberately not generated."""

import colorsys

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")

from concept_to_concept.ids import fingerprint  # noqa: E402
from concept_to_concept.models.sd_safety_checker import (  # noqa: E402
    DEFAULT_MODEL_ID,
    DEFAULT_REVISION,
    SDSafetyChecker,
)

# 11 solid colours, spread in hue, so the tiny checker's embeddings are well apart (asserted below).
COLORS = [tuple(int(255 * v) for v in colorsys.hsv_to_rgb(k / 11, 1.0, 1.0 if k % 2 else 0.6)) for k in range(11)]


def tiny_checker(batch_size=8):
    """An SDSafetyChecker with a small random model and a local CLIP processor, on CPU."""
    from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
    from transformers import CLIPConfig, CLIPImageProcessor

    torch.manual_seed(0)
    config = CLIPConfig(
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                           image_size=224, patch_size=32),
        text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4),
        projection_dim=16,
    )
    checker = SDSafetyChecker(device="cpu", batch_size=batch_size)
    checker._model = StableDiffusionSafetyChecker(config).eval()
    checker._weights_device = "cpu"  # as load() records it
    checker._processor = CLIPImageProcessor(size={"shortest_edge": 224}, crop_size={"height": 224, "width": 224})
    # No concept or special-care hit unless a test arranges one (cosine distances are <= 1).
    with torch.no_grad():
        checker._model.concept_embeds_weights.fill_(2.0)
        checker._model.special_care_embeds_weights.fill_(2.0)
    return checker


def images():
    return [Image.new("RGB", (40, 30), color) for color in COLORS]


def embeddings(checker, ims):
    model = checker._model
    clip_input = checker._processor(ims, return_tensors="pt").pixel_values
    with torch.no_grad():
        return model.visual_projection(model.vision_model(clip_input)[1])


def test_config_and_stage():
    checker = SDSafetyChecker(device="cpu")
    assert checker.name == "sd-safety-checker"
    assert checker.config() == {
        "model_id": DEFAULT_MODEL_ID, "revision": DEFAULT_REVISION, "safety_checker_subfolder": "safety_checker",
        "feature_extractor_subfolder": "feature_extractor", "variant": None, "class": "StableDiffusionSafetyChecker",
        "dtype": "float32", "always_on": True,
    }
    assert checker.runtime_config() == {"device": "cpu", "batch_size": 8}
    assert SDSafetyChecker(device="cuda").config()["dtype"] == "float16"
    # Runtime settings stay out of the fingerprint.
    assert fingerprint(checker.name, checker.config()) == fingerprint(
        checker.name, SDSafetyChecker(device="cpu", batch_size=1).config()
    )


def test_no_flags():
    assert tiny_checker().check(images()) == [False] * 11


def test_every_image_flagged_runs_the_black_out_path():
    # Negative thresholds flag every image, so forward() writes a black placeholder at every index
    # of each batch (8, then 3). With a single shared placeholder, index 1 would raise IndexError.
    checker = tiny_checker()
    with torch.no_grad():
        checker._model.concept_embeds_weights.fill_(-1.0)
    assert checker.check(images()) == [True] * 11


@pytest.mark.parametrize("batch_size", [8, 1, 4])
def test_mixed_verdicts_land_on_the_right_images(batch_size):
    # Concept rows 0-2 are the embeddings of images 0, 8 and 10, with threshold 0.99, so exactly
    # those images flag. Position 8 is the first of the second batch, 10 its last (batch 8).
    checker = tiny_checker(batch_size)
    ims = images()
    emb = embeddings(checker, ims)
    chosen = [0, 8, 10]
    normed = torch.nn.functional.normalize(emb)
    cos = normed @ normed[chosen].T
    others = [i for i in range(11) if i not in chosen]
    assert cos[others].max() < 0.95 and (cos[chosen].diagonal() > 0.999).all()  # precondition
    with torch.no_grad():
        checker._model.concept_embeds[: len(chosen)] = emb[chosen]
        checker._model.concept_embeds_weights[: len(chosen)] = 0.99
    expected = [i in chosen for i in range(11)]
    assert checker.check(ims) == expected


def test_to_before_load_is_a_no_op():
    checker = SDSafetyChecker(device="cpu")
    checker.to("cpu")
    assert checker._model is None and checker._weights_device is None


def test_inputs_follow_the_weights_after_to():
    # Swap mode moves the weights away from self.device and back; check() must send its inputs
    # to wherever the weights are now. "meta" stands in for a second device on a CPU-only machine.
    class RecordingModel:
        def __init__(self):
            self.moves, self.input_devices = [], []

        def to(self, device):
            self.moves.append(device)
            return self

        def __call__(self, clip_input, images):
            self.input_devices.append(clip_input.device.type)
            return images, [False] * len(images)

    checker = tiny_checker()
    model = checker._model = RecordingModel()
    checker.check(images()[:2])
    checker.to("meta")
    checker.check(images()[:2])
    checker.to("cpu")
    checker.check(images()[:2])
    assert model.moves == ["meta", "cpu"]
    assert model.input_devices == ["cpu", "meta", "cpu"]
    assert checker.device == "cpu"  # the configured device is unchanged


@pytest.mark.gpu
def test_real_weights_on_synthetic_images():
    # Output shape and type only; verdicts are not asserted. On 2026-11-13 the real checker flagged
    # the solid dark red image and the all-black one: false positives on featureless images.
    checker = SDSafetyChecker()
    flags = checker.check(images()[:3] + [Image.fromarray(np.zeros((64, 48, 3), dtype=np.uint8))])
    assert len(flags) == 4 and all(type(f) is bool for f in flags)


def test_load_passes_the_variant(monkeypatch):
    # A model that ships only safety_checker/model.fp16.safetensors needs variant="fp16" to load;
    # DiffusersGenerator passes its own variant through safety_checker_source().
    from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
    from transformers import CLIPImageProcessor

    calls = {}

    class Loaded:
        def to(self, device):
            return self

        def eval(self):
            return self

    def fake_model(model_id, **kwargs):
        calls["model"] = kwargs
        return Loaded()

    monkeypatch.setattr(StableDiffusionSafetyChecker, "from_pretrained", staticmethod(fake_model))
    monkeypatch.setattr(CLIPImageProcessor, "from_pretrained", staticmethod(lambda *a, **k: object()))
    checker = SDSafetyChecker(model_id="org/sd15", revision="abc", variant="fp16", device="cpu")
    assert checker.config()["variant"] == "fp16"
    checker.load()
    assert calls["model"]["variant"] == "fp16" and checker._weights_device == "cpu"
    assert SDSafetyChecker(device="cpu").config()["variant"] is None
