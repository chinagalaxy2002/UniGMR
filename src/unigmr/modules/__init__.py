"""Core UniGMR neural modules: DMMA, binding loss, Stage-2 GEQ, and non-negative fusion."""
from __future__ import annotations

from .binding_loss import compute_binding_loss, span_cxw_to_xx
from .dmma import (
    DMMA,
    DMMAOutput,
    InterLayerBind,
    InterLayerBindOutput,
    ZeroInitMLPShell,
    build_dmma,
    build_interlayer_adapter,
    normalize_active_modules,
)
from .fusion import (
    FUSION_C,
    PROB_CLIP,
    apply_fusion,
    bounded_fit,
    fit_nonnegative_fusion,
    load_fusion_params,
    logit_feature,
)
from .geq import EvidenceRead, GEQFull, GlobalEventQueryHead

__all__ = [
    "DMMA",
    "DMMAOutput",
    "InterLayerBind",
    "InterLayerBindOutput",
    "ZeroInitMLPShell",
    "build_dmma",
    "build_interlayer_adapter",
    "normalize_active_modules",
    "compute_binding_loss",
    "span_cxw_to_xx",
    "EvidenceRead",
    "GlobalEventQueryHead",
    "GEQFull",
    "FUSION_C",
    "PROB_CLIP",
    "logit_feature",
    "bounded_fit",
    "fit_nonnegative_fusion",
    "apply_fusion",
    "load_fusion_params",
]
