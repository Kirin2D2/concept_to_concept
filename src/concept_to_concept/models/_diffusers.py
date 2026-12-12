"""Helpers shared by the diffusers-based generators."""

from __future__ import annotations

import logging

# diffusers (0.39) warns "There are modules in <class> that should be kept in float32: [...]"
# from ModelMixin.to() on every dtype cast, even when the list is empty. The SDXL pipeline casts
# its VAE up and back for each image, so a run printed it twice per image
# (1,800 times in the 900-image Case Study 1 QA run).
FLOAT32_LOGGER = "diffusers.models.modeling_utils"
FLOAT32_MARKER = "should be kept in float32"


class _Float32WarningOnce(logging.Filter):
    """Let each distinct float32 cast warning through once; other records pass unchanged."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: set[str] = set()

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if FLOAT32_MARKER not in message:
            return True
        if message in self.seen:
            return False
        self.seen.add(message)
        return True


def show_float32_warning_once() -> None:
    """Show each distinct diffusers float32 cast warning at most once per process.

    The message names the model class and the module list, so the UNet and the VAE each get
    one line. Safe to call more than once: the filter is added to diffusers' logger only once.
    """
    logger = logging.getLogger(FLOAT32_LOGGER)
    if not any(isinstance(f, _Float32WarningOnce) for f in logger.filters):
        logger.addFilter(_Float32WarningOnce())
