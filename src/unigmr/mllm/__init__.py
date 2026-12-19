"""Video MLLM benchmark evaluation utilities for Soccer-GMR (Table S5)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ARCHIVED_MLLM_MODELS": ("unigmr.mllm.evaluate", "ARCHIVED_MLLM_MODELS"),
    "TABLE_S5_ARCHIVED_REFERENCE": ("unigmr.mllm.evaluate", "TABLE_S5_ARCHIVED_REFERENCE"),
    "TABLE_S5_LITERATURE_MLLMS": ("unigmr.mllm.evaluate", "TABLE_S5_LITERATURE_MLLMS"),
    "compute_gmiou_k_auc": ("unigmr.mllm.evaluate", "compute_gmiou_k_auc"),
    "evaluate_archived_mllms": ("unigmr.mllm.evaluate", "evaluate_archived_mllms"),
    "evaluate_shards": ("unigmr.mllm.evaluate", "evaluate_shards"),
    "resolve_archived_shards": ("unigmr.mllm.evaluate", "resolve_archived_shards"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        return getattr(import_module(module_name), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
