"""Official strict Soccer-GMR metric suite."""

from .eval_main import evaluate_gmr
from .metrics import (
    DEFAULT_IOU_THRESHOLDS,
    _clean_pred_windows,
    _compute_set_iou_score,
    compute_G_mIoU,
    compute_gmr_cls,
    compute_mAP,
    compute_mIoU,
    compute_mIoU_plus,
    compute_mR,
    compute_mR_plus,
    get_existence_score,
    greedy_match,
    prepare_submission_for_gmiou,
)
from .normalization import load_ts_window_cfg, normalize_ground_truth, sanitize_windows
from .utils import (
    compute_average_precision_detection,
    compute_temporal_iou_batch_cross,
    compute_temporal_iou_batch_paired,
    get_ap,
    interpolated_precision_recall,
    load_jsonl,
)

__all__ = [
    "DEFAULT_IOU_THRESHOLDS",
    "_clean_pred_windows",
    "_compute_set_iou_score",
    "compute_G_mIoU",
    "compute_average_precision_detection",
    "compute_gmr_cls",
    "compute_mAP",
    "compute_mIoU",
    "compute_mIoU_plus",
    "compute_mR",
    "compute_mR_plus",
    "compute_temporal_iou_batch_cross",
    "compute_temporal_iou_batch_paired",
    "evaluate_gmr",
    "get_ap",
    "get_existence_score",
    "greedy_match",
    "interpolated_precision_recall",
    "load_jsonl",
    "load_ts_window_cfg",
    "normalize_ground_truth",
    "prepare_submission_for_gmiou",
    "sanitize_windows",
]
