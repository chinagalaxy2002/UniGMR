"""Validation-only non-negative local-global presence fusion [Eq. (6)].

Combines Stage-1 local presence ``p_dmma`` and Stage-2 global presence ``p_geq`` via:
    p_exist = sigmoid(w_dmma * logit(p_dmma) + w_geq * logit(p_geq) + intercept)
subject to ``w_dmma >= 0, w_geq >= 0``, fitted strictly on validation using
L2-regularized logistic regression with ``C = 0.01``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score

from ..io import read_json
from ..paths import BACKBONES, fusion_config_path

FUSION_C: float = 0.01
PROB_CLIP: float = 1e-6


def logit_feature(probs: Sequence[float] | np.ndarray, eps: float = PROB_CLIP) -> np.ndarray:
    """Clip probabilities to ``[eps, 1 - eps]`` and transform to log-odds."""
    arr = np.asarray(probs, dtype=np.float64)
    return logit(np.clip(arr, eps, 1.0 - eps))


def bounded_fit(features: np.ndarray, target: np.ndarray, c: float = FUSION_C) -> np.ndarray:
    """Fit non-negative L2-regularized logistic regression ``[w_dmma, w_geq, intercept]``."""
    x_mat = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64).reshape(-1)
    if x_mat.ndim != 2 or x_mat.shape[1] != 2:
        raise ValueError(f"Expected 2-column logit features, got shape {x_mat.shape}")
    if len(y) != x_mat.shape[0]:
        raise ValueError(f"Feature row count ({x_mat.shape[0]}) does not match target length ({len(y)})")

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        weights, intercept = parameters[:2], parameters[2]
        scores = x_mat @ weights + intercept
        residual = expit(scores) - y
        loss = float(np.sum(np.logaddexp(0.0, scores) - y * scores) + (weights @ weights) / (2.0 * c))
        gradient = np.r_[x_mat.T @ residual + weights / c, residual.sum()]
        return loss, gradient

    bounds = [(0.0, None), (0.0, None), (None, None)]
    last_msg = ""
    for method, opts in (
        ("L-BFGS-B", {"ftol": 1e-14, "gtol": 1e-9}),
        ("L-BFGS-B", {"ftol": 1e-10, "gtol": 1e-6}),
        ("L-BFGS-B", {"ftol": 1e-8, "gtol": 1e-4}),
        ("SLSQP", {"ftol": 1e-10, "maxiter": 500}),
    ):
        result = minimize(objective, np.zeros(3), method=method, jac=True, bounds=bounds, options=opts)
        if result.success and np.isfinite(result.x).all():
            params = result.x.copy()
            params[:2] = np.maximum(params[:2], 0.0)
            return params
        last_msg = str(result.message)
    raise RuntimeError(f"Non-negative fusion optimizer did not converge: {last_msg}")


def fit_nonnegative_fusion(
    p_dmma: Sequence[float] | np.ndarray,
    p_geq: Sequence[float] | np.ndarray,
    y_val: Sequence[int | float] | np.ndarray,
    c: float = FUSION_C,
) -> dict[str, Any]:
    """Fit constrained local-global fusion on validation probabilities and return full metadata."""
    y = np.asarray(y_val, dtype=np.float64).reshape(-1)
    features = np.column_stack((logit_feature(p_dmma).ravel(), logit_feature(p_geq).ravel()))
    params = bounded_fit(features, y, c=c)
    fused_prob = expit(features @ params[:2] + params[2])
    return {
        "C": float(c),
        "w_dmma": float(params[0]),
        "w_geq": float(params[1]),
        "intercept": float(params[2]),
        "constraint": "w_dmma >= 0, w_geq >= 0; intercept unrestricted",
        "validation_bce": float(log_loss(y, fused_prob)),
        "validation_auroc": float(100.0 * roc_auc_score(y, fused_prob)),
        "validation_queries": int(len(y)),
        "val_only": True,
        "test_used": False,
    }


def apply_fusion(
    p_dmma: Sequence[float] | np.ndarray,
    p_geq: Sequence[float] | np.ndarray,
    params: Mapping[str, Any] | Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Apply fitted non-negative local-global fusion weights to probabilities."""
    if isinstance(params, Mapping):
        raw_dmma = params.get("w_dmma", params.get("w_local"))
        if raw_dmma is None:
            raise KeyError("Fusion params mapping must contain 'w_dmma' (or legacy 'w_local')")
        w_dmma = float(raw_dmma)
        w_geq = float(params["w_geq"])
        intercept = float(params["intercept"])
    else:
        arr = np.asarray(params, dtype=np.float64).ravel()
        if arr.size != 3:
            raise ValueError(f"Expected 3 fusion parameters [w_dmma, w_geq, intercept], got {arr.size}")
        w_dmma, w_geq, intercept = float(arr[0]), float(arr[1]), float(arr[2])

    z_dmma = logit_feature(p_dmma).ravel()
    z_geq = logit_feature(p_geq).ravel()
    return expit(w_dmma * z_dmma + w_geq * z_geq + intercept)


def load_fusion_params(backbone_or_path: str | Path) -> dict[str, Any]:
    """Load validation-fitted non-negative fusion JSON by backbone name or explicit file path."""
    if isinstance(backbone_or_path, str) and backbone_or_path in BACKBONES:
        path = fusion_config_path(backbone_or_path)
    else:
        path = Path(backbone_or_path)
    data = read_json(path)
    if "w_dmma" not in data and "w_local" in data:
        data["w_dmma"] = float(data["w_local"])
    return data
