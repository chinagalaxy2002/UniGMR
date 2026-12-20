"""Optional CLIP + SlowFast feature extraction utilities for UniGMR."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "FULL_DECODABLE_PROTOCOL": ("unigmr.features.extract", "FULL_DECODABLE_PROTOCOL"),
    "initialize_encoders": ("unigmr.features.extract", "initialize_encoders"),
    "prepare_extraction": ("unigmr.features.extract", "prepare_extraction"),
    "run_worker": ("unigmr.features.extract", "run_worker"),
    "source_hashes": ("unigmr.features.extract", "source_hashes"),
    "state_digest": ("unigmr.features.extract", "state_digest"),
    "validate_arrays": ("unigmr.features.extract", "validate_arrays"),
    "verify_extraction": ("unigmr.features.extract", "verify_extraction"),
    "verify_vendored_assets": ("unigmr.features.extract", "verify_vendored_assets"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        return getattr(import_module(module_name), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
