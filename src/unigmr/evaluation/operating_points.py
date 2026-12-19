"""Validation-only operating-point calibration and held-out GMR presence scoring.

Promoted cleanly from the operating-points evaluator: fits high-recall thresholds
(R85 for Soccer-GMR, R90 for QV-M^2-GMR), Youden's J, and unregularized Platt
calibration strictly on validation predictions, and evaluates N-Acc (TNR),
G@1 (G-mIoU@1), G-AUC (calibrated threshold-integrated G-mIoU@1 AUC), AUROC,
and ECE on held-out splits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from .official.metrics import _clean_pred_windows, _compute_set_iou_score

RECALLS: Tuple[int, ...] = (85, 90)
BINS: int = 10
EPS: float = 1e-6
GRID: np.ndarray = np.arange(101) / 100.0


def aligned_predictions(
    predictions: Sequence[Dict[str, Any]],
    labels: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray]:
    """Align predictions one-to-one with GT labels by qid and validate scores."""
    by_qid = {row["qid"]: row for row in predictions}
    truth_ids = {row["qid"] for row in labels}
    if len(by_qid) != len(predictions) or len(truth_ids) != len(labels) or by_qid.keys() != truth_ids:
        raise ValueError("Predictions must match labels one-to-one by qid")
    aligned = [by_qid[row["qid"]] for row in labels]
    if any("vid" in pred and "vid" in gt and pred["vid"] != gt["vid"] for pred, gt in zip(aligned, labels)):
        raise ValueError("Prediction video does not match label")
    p = np.array([row["pred_exist_score"] for row in aligned], dtype=float)
    y = np.array([bool(row["relevant_windows"]) for row in labels], dtype=bool)
    if not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("Expected finite existence probabilities in [0, 1]")
    if not y.any() or y.all():
        raise ValueError("Expected positive and negative queries in each split")
    return aligned, p, y


def confusion(accept: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Return (TPR, TNR) for boolean acceptance decisions and labels."""
    return float(accept[y].mean()), float((~accept[~y]).mean())


def logit_feature(p: Iterable[float]) -> np.ndarray:
    """Map probabilities in [0, 1] to clipped log-odds column vector (N, 1)."""
    arr = np.asarray(p, dtype=float)
    arr = np.clip(arr, EPS, 1.0 - EPS)
    return (np.log(arr) - np.log1p(-arr))[:, None]


def ece(p: np.ndarray, y: np.ndarray) -> float:
    """10-bin Expected Calibration Error (fraction in [0, 1])."""
    bins = np.searchsorted(np.linspace(0.0, 1.0, BINS + 1)[1:-1], p, side="right")
    gaps = np.bincount(bins, weights=y.astype(float) - p, minlength=BINS)
    return float(np.abs(gaps).sum() / len(p))


def compute_auroc_pct(y: np.ndarray, p: np.ndarray) -> float:
    """Compute AUROC in percentage [0, 100]."""
    return 100.0 * float(roc_auc_score(np.asarray(y, dtype=bool), np.asarray(p, dtype=float)))


@dataclass
class WorkingPoints:
    """Validation-fitted operating points (R85/R90 thresholds, Youden J, Platt)."""

    recall: Dict[int, Dict[str, float]]
    youden: Dict[str, Any]
    platt: LogisticRegression

    def record(self) -> Dict[str, Any]:
        return {
            "recall": self.recall,
            "youden": self.youden,
            "platt": {
                "a": float(self.platt.coef_[0, 0]),
                "b": float(self.platt.intercept_[0]),
            },
        }


def fit(
    p: np.ndarray,
    y: np.ndarray,
    *,
    recalls: Sequence[int] = RECALLS,
    allow_platt_fallback: bool = False,
) -> WorkingPoints:
    """Fit high-recall thresholds, Youden J, and Platt scaling strictly on validation."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=bool)
    pos = p[y]
    recall: Dict[int, Dict[str, float]] = {}
    for target in recalls:
        # Integer arithmetic represents floor((1 - r) * (n - 1)) exactly.
        index = (100 - target) * (len(pos) - 1) // 100
        threshold = float(np.partition(pos, index)[index])
        tpr, tnr = confusion(p >= threshold, y)
        if tpr < target / 100.0:
            raise RuntimeError(f"Validation TPR at {target}% fell below target")
        recall[int(target)] = {"threshold": threshold, "val_tpr": tpr, "val_tnr": tnr}

    fpr, tpr_arr, thresholds = roc_curve(y, p, drop_intermediate=False)
    positives = int(y.sum())
    negatives = len(y) - positives
    tp = np.rint(tpr_arr * positives).astype(np.int64)
    fp = np.rint(fpr * negatives).astype(np.int64)
    index = int(np.argmax(tp * negatives - fp * positives))
    threshold = float(thresholds[index])
    val_tpr, val_tnr = confusion(p >= threshold, y)
    youden: Dict[str, Any] = {
        "threshold": threshold if np.isfinite(threshold) else "inf",
        "val_tpr": val_tpr,
        "val_tnr": val_tnr,
        "val_j": val_tpr + val_tnr - 1.0,
    }

    platt = LogisticRegression(penalty=None, solver="lbfgs", max_iter=2000, tol=1e-10)
    platt.fit(logit_feature(p), y)
    converged = (
        platt.n_iter_[0] < platt.max_iter
        and np.isfinite(platt.coef_).all()
        and np.isfinite(platt.intercept_).all()
    )
    if not converged:
        if not allow_platt_fallback:
            raise RuntimeError("Unregularized Platt fit did not converge")
        platt = LogisticRegression(C=100.0, solver="lbfgs", max_iter=2000)
        platt.fit(logit_feature(p), y)
    return WorkingPoints(recall=recall, youden=youden, platt=platt)


def localization_scores(
    predictions: Sequence[Dict[str, Any]],
    labels: Sequence[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-query (closed, top1, top3) set-IoU arrays."""
    closed, top1, top3 = [], [], []
    for pred, gt in zip(predictions, labels):
        windows = _clean_pred_windows(pred["pred_relevant_windows"], max_pred_windows=10)
        spans = [row[:2] for row in windows]
        truth = gt["relevant_windows"]
        closed.append(_compute_set_iou_score([], truth))
        top1.append(_compute_set_iou_score(spans[:1], truth))
        top3.append(_compute_set_iou_score(spans[:3], truth))
    return np.asarray(closed), np.asarray(top1), np.asarray(top3)


def auc(p: np.ndarray, closed: np.ndarray, opened: np.ndarray) -> float:
    """Threshold-integrated G-mIoU AUC over GRID = [0.00, 0.01, ..., 1.00]."""
    curve = np.where(p[:, None] >= GRID, opened[:, None], closed[:, None]).mean(axis=0)
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is None:
        trapezoid = np.trapz
    return float(trapezoid(curve, GRID))


def score(
    working_points: WorkingPoints,
    p: np.ndarray,
    y: np.ndarray,
    localization: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> Dict[str, float]:
    """Evaluate operating-point metrics in percentage [0, 100] on a held-out split."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=bool)
    closed, top1, top3 = localization
    result: Dict[str, float] = {}
    for target, point in working_points.recall.items():
        accept = p >= point["threshold"]
        tpr, tnr = confusion(accept, y)
        result.update(
            {
                f"r{target}_gmiou1": float(np.where(accept, top1, closed).mean()),
                f"r{target}_tnr": tnr,
                f"r{target}_tpr": tpr,
            }
        )

    accept = p >= float(working_points.youden["threshold"])
    tpr, tnr = confusion(accept, y)
    calibrated = working_points.platt.predict_proba(logit_feature(p))[:, 1]
    result.update(
        {
            "youden_gmiou1": float(np.where(accept, top1, closed).mean()),
            "youden_gmiou3": float(np.where(accept, top3, closed).mean()),
            "youden_balacc": (tpr + tnr) / 2.0,
            "youden_tpr": tpr,
            "youden_tnr": tnr,
            "raw_ece": ece(p, y),
            "raw_gmiou1_auc": auc(p, closed, top1),
            "cal_gmiou1_auc": auc(calibrated, closed, top1),
            "cal_gmiou1_at05": float(np.where(calibrated >= 0.5, top1, closed).mean()),
            "cal_ece": ece(calibrated, y),
            "oracle_gmiou1": float(np.where(y, top1, closed).mean()),
            "oracle_gmiou3": float(np.where(y, top3, closed).mean()),
        }
    )
    out = {key: 100.0 * float(value) for key, value in result.items()}
    out["auroc"] = compute_auroc_pct(y, p)
    return out


# Clean descriptive aliases
fit_operating_points = fit
score_operating_points = score

__all__ = [
    "BINS",
    "EPS",
    "GRID",
    "RECALLS",
    "WorkingPoints",
    "aligned_predictions",
    "auc",
    "compute_auroc_pct",
    "confusion",
    "ece",
    "fit",
    "fit_operating_points",
    "localization_scores",
    "logit_feature",
    "score",
    "score_operating_points",
]
