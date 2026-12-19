"""Strict official GMR evaluation, operating points, inference, diagnostics, latency, and visualization."""

from __future__ import annotations

import numpy as np

from .official.eval_main import evaluate_gmr
from .official.metrics import (
    _clean_pred_windows,
    _compute_set_iou_score,
    compute_G_mIoU,
    compute_gmr_cls,
    compute_mAP,
    get_existence_score,
    prepare_submission_for_gmiou,
)
from .operating_points import (
    WorkingPoints,
    aligned_predictions,
    compute_auroc_pct,
    ece,
    fit,
    fit_operating_points,
    localization_scores,
    logit_feature,
    score,
    score_operating_points,
)


def _trapz(y, x) -> float:
    fn = getattr(np, "trapezoid", None)
    if fn is None:
        fn = np.trapz
    return float(fn(y, x))


def compute_orc_gap(predictions, ground_truth):
    """Compute (G-mIoU@1 AUC %, Oracle G-mIoU@1 %, Oracle Gap %)."""
    by_qid = {p["qid"]: p for p in predictions}
    ordered = [by_qid[g["qid"]] for g in ground_truth if g["qid"] in by_qid]
    rejected, accepted, scores = [], [], []
    for p, g in zip(ordered, ground_truth):
        s, _ = get_existence_score(p)
        scores.append(float(s))
        rejected.append(_compute_set_iou_score([], g["relevant_windows"]))
        clean = _clean_pred_windows(p["pred_relevant_windows"], max_pred_windows=10)
        accepted.append(_compute_set_iou_score([w[:2] for w in clean[:1]], g["relevant_windows"]))
    thresholds = [round(t * 0.01, 2) for t in range(101)]
    scores_arr = np.array(scores)[:, None]
    mask = scores_arr > np.array(thresholds)
    acc_arr = np.array(accepted)[:, None]
    rej_arr = np.array(rejected)[:, None]
    ious = np.where(mask, acc_arr, rej_arr)
    curve = ious.mean(axis=0).tolist()
    auc_val = _trapz(curve, thresholds)

    truth = np.array([bool(g["relevant_windows"]) for g in ground_truth])
    oracle_val = float(np.where(truth, np.array(accepted), np.array(rejected)).mean())

    auc_pct = round(auc_val * 100.0, 2)
    oracle_pct = round(oracle_val * 100.0, 2)
    gap_pct = round(oracle_pct - auc_pct, 2)
    return auc_pct, oracle_pct, gap_pct


def evaluate(predictions, ground_truth):
    """Strict 1-to-1 qid official GMR evaluation returning full metrics + orc_gap."""
    qids = [p["qid"] for p in predictions]
    truth = [g["qid"] for g in ground_truth]
    if len(qids) != len(set(qids)) or len(truth) != len(set(truth)) or set(qids) != set(truth):
        raise ValueError("Prediction/GT qids must match exactly with no duplicates or drops")
    result = evaluate_gmr(
        predictions,
        ground_truth,
        cls_thresholds=(0.4, 0.5, 0.6),
        gmiou_cls_threshold=0.4,
        map_num_workers=1,
        verbose=False,
    )
    result["gmiou"] = {}
    for threshold in (0.4, 0.5, 0.6):
        gated, _ = prepare_submission_for_gmiou(
            predictions, cls_threshold=threshold, max_pred_windows=10
        )
        result["gmiou"][str(threshold)] = compute_G_mIoU(
            gated, ground_truth, k_list=(1, 3, 5)
        )
    auc_pct, oracle_pct, gap_pct = compute_orc_gap(predictions, ground_truth)
    result["orc_gap"] = dict(g1_auc_pct=auc_pct, oracle_g1_pct=oracle_pct, gap_pct=gap_pct)
    return result


__all__ = [
    "WorkingPoints",
    "aligned_predictions",
    "compute_auroc_pct",
    "compute_gmr_cls",
    "compute_mAP",
    "compute_orc_gap",
    "ece",
    "evaluate",
    "evaluate_gmr",
    "fit",
    "fit_operating_points",
    "localization_scores",
    "logit_feature",
    "score",
    "score_operating_points",
]
