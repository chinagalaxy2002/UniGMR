"""Strict official evaluation: require exactly one prediction for every GT qid."""
import numpy as np
if not hasattr(np, 'trapz'):
    np.trapz = np.trapezoid
trapz_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))

from .official.eval_main import evaluate_gmr
from .official.metrics import (
    prepare_submission_for_gmiou,
    compute_G_mIoU,
    _clean_pred_windows,
    _compute_set_iou_score,
    get_existence_score
)


def compute_orc_gap(predictions, ground_truth):
    by_qid = {p['qid']: p for p in predictions}
    ordered = [by_qid[g['qid']] for g in ground_truth if g['qid'] in by_qid]
    rejected, accepted, scores = [], [], []
    for p, g in zip(ordered, ground_truth):
        s, _ = get_existence_score(p)
        scores.append(float(s))
        rejected.append(_compute_set_iou_score([], g['relevant_windows']))
        clean = _clean_pred_windows(p['pred_relevant_windows'], max_pred_windows=10)
        accepted.append(_compute_set_iou_score([w[:2] for w in clean[:1]], g['relevant_windows']))
    thresholds = [round(t * 0.01, 2) for t in range(101)]
    scores_arr = np.array(scores)[:, None]
    mask = (scores_arr > np.array(thresholds))
    acc_arr = np.array(accepted)[:, None]
    rej_arr = np.array(rejected)[:, None]
    ious = np.where(mask, acc_arr, rej_arr)
    curve = ious.mean(axis=0).tolist()
    auc = float(trapz_fn(curve, thresholds))

    truth = np.array([bool(g['relevant_windows']) for g in ground_truth])
    oracle_val = float(np.where(truth, np.array(accepted), np.array(rejected)).mean())

    auc_pct = round(auc * 100, 2)
    oracle_pct = round(oracle_val * 100, 2)
    gap_pct = round(oracle_pct - auc_pct, 2)
    return auc_pct, oracle_pct, gap_pct


def evaluate(predictions, ground_truth):
    qids = [p['qid'] for p in predictions]
    truth = [g['qid'] for g in ground_truth]
    if len(qids) != len(set(qids)) or len(truth) != len(set(truth)) or set(qids) != set(truth):
        raise ValueError('Prediction/GT qids must match exactly with no duplicates or drops')
    result = evaluate_gmr(predictions, ground_truth, cls_thresholds=(.4, .5, .6),
                          gmiou_cls_threshold=.4, map_num_workers=1, verbose=False)
    result['gmiou'] = {}
    for threshold in (.4, .5, .6):
        gated, _ = prepare_submission_for_gmiou(predictions, cls_threshold=threshold, max_pred_windows=10)
        result['gmiou'][str(threshold)] = compute_G_mIoU(gated, ground_truth, k_list=(1, 3, 5))
    auc_pct, oracle_pct, gap_pct = compute_orc_gap(predictions, ground_truth)
    result['orc_gap'] = dict(g1_auc_pct=auc_pct, oracle_g1_pct=oracle_pct, gap_pct=gap_pct)
    return result
