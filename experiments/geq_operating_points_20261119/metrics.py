"""Validation-only fitting and held-out scoring for presence gates."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

from soccergmr.evaluation.official.metrics import _clean_pred_windows, _compute_set_iou_score

RECALLS = (85, 90)
BINS = 10
EPS = 1e-6
GRID = np.arange(101) / 100


def aligned_predictions(predictions, labels):
    by_qid = {row["qid"]: row for row in predictions}
    truth_ids = {row["qid"] for row in labels}
    if len(by_qid) != len(predictions) or len(truth_ids) != len(labels) or by_qid.keys() != truth_ids:
        raise ValueError("Predictions must match labels one-to-one by qid")
    aligned = [by_qid[row["qid"]] for row in labels]
    if any(pred["vid"] != gt["vid"] for pred, gt in zip(aligned, labels)):
        raise ValueError("Prediction video does not match label")
    p = np.array([row["pred_exist_score"] for row in aligned], dtype=float)
    y = np.array([bool(row["relevant_windows"]) for row in labels])
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected finite existence probabilities in [0, 1]")
    if not y.any() or y.all():
        raise ValueError("Expected positive and negative queries in each split")
    return aligned, p, y


def confusion(accept, y):
    return float(accept[y].mean()), float((~accept[~y]).mean())


def logit_feature(p):
    p = np.clip(p, EPS, 1 - EPS)
    return (np.log(p) - np.log1p(-p))[:, None]


def ece(p, y):
    # Both endpoints are included, with each interior boundary in the upper bin.
    bins = np.searchsorted(np.linspace(0, 1, BINS + 1)[1:-1], p, side="right")
    gaps = np.bincount(bins, weights=y.astype(float) - p, minlength=BINS)
    return float(np.abs(gaps).sum() / len(p))


@dataclass
class WorkingPoints:
    recall: dict
    youden: dict
    platt: LogisticRegression

    def record(self):
        return {
            "recall": self.recall,
            "youden": self.youden,
            "platt": {"a": float(self.platt.coef_[0, 0]), "b": float(self.platt.intercept_[0])},
        }


def fit(p, y):
    pos = p[y]
    recall = {}
    for target in RECALLS:
        # Integer arithmetic represents exactly floor((1-r)*(n-1)).
        index = (100 - target) * (len(pos) - 1) // 100
        threshold = float(np.partition(pos, index)[index])
        tpr, tnr = confusion(p >= threshold, y)
        if tpr < target / 100:
            raise RuntimeError(f"Validation TPR at {target}% fell below target")
        recall[target] = {"threshold": threshold, "val_tpr": tpr, "val_tnr": tnr}

    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    # Use integer cross multiplication so mathematically tied J values tie exactly.
    positives = int(y.sum())
    negatives = len(y) - positives
    tp = np.rint(tpr * positives).astype(np.int64)
    fp = np.rint(fpr * negatives).astype(np.int64)
    # ROC lists thresholds in descending order, so ties favor more rejection.
    index = int(np.argmax(tp * negatives - fp * positives))
    threshold = float(thresholds[index])
    val_tpr, val_tnr = confusion(p >= threshold, y)
    youden = {
        "threshold": threshold if np.isfinite(threshold) else "inf",
        "val_tpr": val_tpr,
        "val_tnr": val_tnr,
        "val_j": val_tpr + val_tnr - 1,
    }
    platt = LogisticRegression(penalty=None, solver="lbfgs", max_iter=2000, tol=1e-10)
    platt.fit(logit_feature(p), y)
    if platt.n_iter_[0] >= platt.max_iter or not np.isfinite(platt.coef_).all() or not np.isfinite(platt.intercept_).all():
        raise RuntimeError("Unregularized Platt fit did not converge")
    return WorkingPoints(recall, youden, platt)


def localization_scores(predictions, labels):
    closed, top1, top3 = [], [], []
    for pred, gt in zip(predictions, labels):
        windows = _clean_pred_windows(pred["pred_relevant_windows"], max_pred_windows=10)
        spans = [row[:2] for row in windows]
        truth = gt["relevant_windows"]
        closed.append(_compute_set_iou_score([], truth))
        top1.append(_compute_set_iou_score(spans[:1], truth))
        top3.append(_compute_set_iou_score(spans[:3], truth))
    return np.asarray(closed), np.asarray(top1), np.asarray(top3)


def auc(p, closed, opened):
    curve = np.where(p[:, None] >= GRID, opened[:, None], closed[:, None]).mean(axis=0)
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapezoid(curve, GRID))


def score(working_points, p, y, localization):
    closed, top1, top3 = localization
    result = {}
    for target, point in working_points.recall.items():
        accept = p >= point["threshold"]
        tpr, tnr = confusion(accept, y)
        result.update({
            f"r{target}_gmiou1": np.where(accept, top1, closed).mean(),
            f"r{target}_tnr": tnr,
            f"r{target}_tpr": tpr,
        })

    accept = p >= float(working_points.youden["threshold"])
    tpr, tnr = confusion(accept, y)
    calibrated = working_points.platt.predict_proba(logit_feature(p))[:, 1]
    result.update({
        "youden_gmiou1": np.where(accept, top1, closed).mean(),
        "youden_gmiou3": np.where(accept, top3, closed).mean(),
        "youden_balacc": (tpr + tnr) / 2,
        "youden_tpr": tpr,
        "youden_tnr": tnr,
        "raw_ece": ece(p, y),
        "raw_gmiou1_auc": auc(p, closed, top1),
        "cal_gmiou1_auc": auc(calibrated, closed, top1),
        "cal_gmiou1_at05": np.where(calibrated >= 0.5, top1, closed).mean(),
        "cal_ece": ece(calibrated, y),
        "oracle_gmiou1": np.where(y, top1, closed).mean(),
        "oracle_gmiou3": np.where(y, top3, closed).mean(),
    })
    return {key: 100 * float(value) for key, value in result.items()}
