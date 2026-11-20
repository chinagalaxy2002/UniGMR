"""Continuous-window localization metrics for the paper."""

import numpy as np
import torch
from soccergmr.evaluation.official.metrics import compute_mAP, compute_temporal_iou_batch_cross


def native_export(outputs, metas):
    # Preserve continuous boundaries for Multi.AP and Pred%, as in release native inference.
    spans = outputs["pred_spans"]
    boundaries = torch.stack((spans[..., 0] - spans[..., 1] / 2, spans[..., 0] + spans[..., 1] / 2), -1)
    durations = torch.tensor([meta["duration"] for meta in metas], device=spans.device)
    boundaries = boundaries.clamp(0, 1) * durations[:, None, None]
    scores = outputs["pred_quality"].squeeze(-1) if "pred_quality" in outputs else outputs["pred_logits"].softmax(-1)[..., 0]
    if "iou_scores" in outputs:
        scores = scores * outputs["iou_scores"].squeeze(-1).sigmoid()
    rows = []
    for meta, bounds, score in zip(metas, boundaries.cpu().numpy(), scores.cpu().numpy()):
        top = np.argsort(-score, kind="stable")[:10]
        rows.append({"qid": meta["qid"], "pred_relevant_windows": [
            [float(bounds[i, 0]), float(bounds[i, 1]), float(score[i])] for i in top
        ]})
    return rows


def multitarget_scores(predictions, truth):
    multi = [row for row in truth if len(row["relevant_windows"]) >= 2]
    lookup = {row["qid"]: row for row in predictions}
    hit_count = active_count = 0
    for row in multi:
        active = [p[:2] for p in lookup[row["qid"]]["pred_relevant_windows"] if p[2] > 0.1]
        if active:
            ious, _ = compute_temporal_iou_batch_cross(np.asarray(active), np.asarray(row["relevant_windows"]))
            active_count += len(active)
            hit_count += int((ious >= 0.5).any(axis=1).sum())
    return {
        "Multi.AP": compute_mAP(predictions, multi, num_workers=1)["mAP"],
        "Pred%": 100 * hit_count / active_count if active_count else None,
        "active_predictions": active_count,
        "hit_predictions": hit_count,
        "multi_target_queries": len(multi),
    }
