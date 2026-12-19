"""Backbone registry, adapters, losses, and process-isolated vendored DETR implementations."""
from __future__ import annotations

from .registry import (
    SPECS,
    Spec,
    activate,
    build,
    encoder_layers,
    encoder_root,
    forward,
    get_decoder_module,
    get_dmma_adapter,
    get_spec,
)

__all__ = [
    "Spec",
    "SPECS",
    "get_spec",
    "activate",
    "build",
    "forward",
    "encoder_root",
    "encoder_layers",
    "get_dmma_adapter",
    "get_decoder_module",
]
