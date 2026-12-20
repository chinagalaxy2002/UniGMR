"""Cross-domain QV-M^2-GMR benchmark subsystem (Table 3(a) & Table S8)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "EXPECTED_SPLITS": ("unigmr.qvm2.prepare_data", "EXPECTED_SPLITS"),
    "SPLITS": ("unigmr.qvm2.prepare_data", "SPLITS"),
    "TIERS_5": ("unigmr.qvm2.prepare_data", "TIERS_5"),
    "build_base_splits": ("unigmr.qvm2.prepare_data", "build_base_splits"),
    "build_clean_5tier_disjoint": ("unigmr.qvm2.prepare_data", "build_clean_5tier_disjoint"),
    "prepare_rotations": ("unigmr.qvm2.prepare_data", "prepare_rotations"),
    "verify_disjoint_suite": ("unigmr.qvm2.prepare_data", "verify_disjoint_suite"),
    "prepare_qvm2_features": ("unigmr.qvm2.features", "prepare_qvm2_features"),
    "extract_qvm2_text_worker": ("unigmr.qvm2.features", "extract_qvm2_text_worker"),
    "verify_qvm2_features": ("unigmr.qvm2.features", "verify_qvm2_features"),
    "QVM2_ALL_BACKBONES": ("unigmr.qvm2.train_stage1", "QVM2_ALL_BACKBONES"),
    "QVM2_BACKBONE_GROUPS": ("unigmr.qvm2.train_stage1", "QVM2_BACKBONE_GROUPS"),
    "QVM2_METHODS": ("unigmr.qvm2.train_stage1", "QVM2_METHODS"),
    "QVM2GMRDataset": ("unigmr.qvm2.train_stage1", "QVM2GMRDataset"),
    "build_qvm2_backbone": ("unigmr.qvm2.train_stage1", "build_qvm2_backbone"),
    "build_qvm2_config": ("unigmr.qvm2.train_stage1", "build_qvm2_config"),
    "evaluate_qvm2_gmr": ("unigmr.qvm2.train_stage1", "evaluate_qvm2_gmr"),
    "predict_continuous": ("unigmr.qvm2.train_stage1", "predict_continuous"),
    "resolve_qvm2_data_root": ("unigmr.qvm2.train_stage1", "resolve_qvm2_data_root"),
    "train_stage1": ("unigmr.qvm2.train_stage1", "train_stage1"),
    "verify_qvm2_split_features": ("unigmr.qvm2.train_stage1", "verify_qvm2_split_features"),
    "FrozenGEQ": ("unigmr.qvm2.train_stage2", "FrozenGEQ"),
    "combine_stage1_windows": ("unigmr.qvm2.train_stage2", "combine_stage1_windows"),
    "train_stage2": ("unigmr.qvm2.train_stage2", "train_stage2"),
    "PAPER_TABLE3A_REFERENCE": ("unigmr.qvm2.evaluate", "PAPER_TABLE3A_REFERENCE"),
    "PAPER_TABLE_S8_REFERENCE": ("unigmr.qvm2.evaluate", "PAPER_TABLE_S8_REFERENCE"),
    "TIER_DEFINITIONS": ("unigmr.qvm2.evaluate", "TIER_DEFINITIONS"),
    "evaluate_rotations": ("unigmr.qvm2.evaluate", "evaluate_rotations"),
    "evaluate_trained_runs": ("unigmr.qvm2.evaluate", "evaluate_trained_runs"),
    "run_qvm2_eval": ("unigmr.qvm2.evaluate", "run_qvm2_eval"),
    "score_qvm2_17splits": ("unigmr.qvm2.evaluate", "score_qvm2_17splits"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr = _EXPORTS[name]
        return getattr(import_module(module_name), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
