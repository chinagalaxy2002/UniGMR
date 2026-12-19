"""Non-DETR FlashVTG-GMR Stage-2 Frozen GEQ transfer subsystem (Table 3(b))."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ALL_EVAL_SPLITS": ("unigmr.flashvtg.runner", "ALL_EVAL_SPLITS"),
    "DEFAULT_FLASHVTG_CFG": ("unigmr.flashvtg.runner", "DEFAULT_FLASHVTG_CFG"),
    "PAPER_TABLE3B_REFERENCE": ("unigmr.flashvtg.runner", "PAPER_TABLE3B_REFERENCE"),
    "STAGE2_PROTOCOL": ("unigmr.flashvtg.runner", "STAGE2_PROTOCOL"),
    "FlashVTGSoccerDataset": ("unigmr.flashvtg.runner", "FlashVTGSoccerDataset"),
    "FrozenFlashVTGGEQ": ("unigmr.flashvtg.runner", "FrozenFlashVTGGEQ"),
    "build_flashvtg_base": ("unigmr.flashvtg.runner", "build_flashvtg_base"),
    "export_flashvtg_windows": ("unigmr.flashvtg.runner", "export_flashvtg_windows"),
    "run_flashvtg_benchmark": ("unigmr.flashvtg.runner", "run_flashvtg_benchmark"),
    "run_flashvtg_eval": ("unigmr.flashvtg.runner", "run_flashvtg_eval"),
    "run_flashvtg_prepare": ("unigmr.flashvtg.runner", "run_flashvtg_prepare"),
    "run_flashvtg_replay": ("unigmr.flashvtg.runner", "run_flashvtg_replay"),
    "run_flashvtg_smoke": ("unigmr.flashvtg.runner", "run_flashvtg_smoke"),
    "run_flashvtg_train": ("unigmr.flashvtg.runner", "run_flashvtg_train"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        return getattr(import_module(module_name), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
