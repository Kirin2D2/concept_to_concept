"""The shared diffusers helper: the float32 cast warning shown at most once per message."""

import logging

import pytest

from concept_to_concept.models import _diffusers


class Collect(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


@pytest.fixture
def diffusers_log():
    """Messages reaching diffusers' modeling_utils logger. diffusers turns off propagation to
    the root logger, so caplog can't see them; the handler sits on the logger itself. The
    helper's filter is removed afterwards so each test starts without it."""
    logger = logging.getLogger(_diffusers.FLOAT32_LOGGER)
    handler = Collect()
    logger.addHandler(handler)
    yield logger, handler.messages
    logger.removeHandler(handler)
    for f in [f for f in logger.filters if isinstance(f, _diffusers._Float32WarningOnce)]:
        logger.removeFilter(f)


def test_each_float32_message_once_other_messages_untouched(diffusers_log):
    logger, messages = diffusers_log
    _diffusers.show_float32_warning_once()
    _diffusers.show_float32_warning_once()  # idempotent: still one filter
    assert sum(isinstance(f, _diffusers._Float32WarningOnce) for f in logger.filters) == 1
    vae = "There are modules in AutoencoderKL that should be kept in float32: []."
    unet = "There are modules in UNet2DConditionModel that should be kept in float32: []."
    for message in [vae, unet, vae, "something else", vae, unet, "something else"]:
        logger.warning(message)
    assert messages == [vae, unet, "something else", "something else"]


def test_real_autoencoder_cast_warns_once(diffusers_log):
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    from diffusers import AutoencoderKL

    _, messages = diffusers_log
    # A tiny VAE from its config: no download. Casting it is what the SDXL pipeline does per image.
    vae = AutoencoderKL(
        block_out_channels=(8,),
        norm_num_groups=8,
        layers_per_block=1,
        latent_channels=4,
        down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",),
    )
    _diffusers.show_float32_warning_once()
    for dtype in (torch.float16, torch.float32, torch.float16, torch.float32):
        vae.to(dtype)
    float32_messages = [m for m in messages if _diffusers.FLOAT32_MARKER in m]
    assert len(float32_messages) == 1 and "AutoencoderKL" in float32_messages[0]
