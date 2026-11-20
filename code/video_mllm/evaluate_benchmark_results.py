#!/usr/bin/env python3
"""Evaluate VideoJev / Video-ORA / TimeLens2 predictions on SoccerGMR benchmarks (Standard or Full)."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Ensure soccergmr library is in path
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from soccergmr.evaluation import evaluate, compute_orc_gap
from soccergmr.evaluation.official.metrics import (
    compute_mAP,
    compute_gmr_cls,
    compute_mR,
    compute_mIoU,
    prepare_submission_for_gmiou,
    compute_G_mIoU,
    get_existence_score,
    _clean_pred_windows,
    _compute_set_iou_score,
)

trapz_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))


def compute_gmiou_k_auc(predictions, ground_truth, k=3):
    """Compute G-mIoU@k AUC across decision thresholds [0, 1]."""
    by_qid = {p["qid"]: p for p in predictions}
    ordered = [by_qid[g["qid"]] for g in ground_truth if g["qid"] in by_qid]
    rejected, accepted, scores = [], [], []
    for p, g in zip(ordered, ground_truth):
        s, _ = get_existence_score(p)
        scores.append(float(s))
        rejected.append(_compute_set_iou_score([], g["relevant_windows"]))
        clean = _clean_pred_windows(p["pred_relevant_windows"], max_pred_windows=10)
        accepted.append(_compute_set_iou_score([w[:2] for w in clean[:k]], g["relevant_windows"]))
    thresholds = [round(t * 0.01, 2) for t in range(101)]
    scores_arr = np.array(scores)[:, None]
    mask = scores_arr > np.array(thresholds)
    acc_arr = np.array(accepted)[:, None]
    rej_arr = np.array(rejected)[:, None]
    ious = np.where(mask, acc_arr, rej_arr)
    curve = ious.mean(axis=0).tolist()
    auc = float(trapz_fn(curve, thresholds))
    return round(auc * 100, 2)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shard_files",
        nargs="+",
        required=True,
        help="Shard JSONL files to merge and evaluate",
    )
    parser.add_argument(
        "--ground_truth",
        required=True,
        help="Ground truth test jsonl file",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Output directory for evaluations",
    )
    parser.add_argument(
        "--score_type",
        choices=["max", "interval_max", "interval_mean"],
        default="max",
        help="Which probability to use as existence and window score",
    )
    parser.add_argument(
        "--model_name",
        default="VideoJev-4B",
        help="Name of model being evaluated",
    )
    parser.add_argument(
        "--split_name",
        default="Full",
        help="Name of benchmark split (Standard or Full)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load ground truth
    with open(args.ground_truth) as f:
        ground_truth = [json.loads(line) for line in f if line.strip()]
    gt_by_qid = {item["qid"]: item for item in ground_truth}
    print(f"Loaded {len(ground_truth)} ground truth queries from {args.ground_truth}")

    # 2. Merge shards
    raw_predictions = []
    seen_videos = set()
    for shard_file in args.shard_files:
        path = Path(shard_file)
        if not path.exists():
            print(f"Warning: shard file {shard_file} does not exist!")
            continue
        with open(path) as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    v_key = item["video_key"]
                    if v_key in seen_videos:
                        continue
                    seen_videos.add(v_key)
                    raw_predictions.append(item)

    print(f"Loaded {len(raw_predictions)} unique videos from shards.")

    # 3. Flatten questions into submission format
    preds_by_qid = {}
    for v_entry in raw_predictions:
        for q_pred in v_entry.get("predictions", []):
            qid = q_pred["qid"]
            interval = q_pred.get("interval")
            max_prob = q_pred.get("max_prob", 0.0)
            interval_max = q_pred.get("interval_max", max_prob)
            interval_mean = q_pred.get("interval_mean", max_prob)

            if args.score_type == "max":
                score = max_prob
            elif args.score_type == "interval_max":
                score = interval_max
            elif args.score_type == "interval_mean":
                score = interval_mean
            else:
                score = max_prob

            spans = q_pred.get("spans")
            if spans is not None and isinstance(spans, list) and len(spans) > 0:
                pred_windows = [
                    [float(s[0]), float(s[1]), float(score)]
                    for s in spans
                    if len(s) >= 2 and float(s[1]) > float(s[0])
                ]
            elif interval and float(interval[1]) > float(interval[0]):
                pred_windows = [[float(interval[0]), float(interval[1]), float(score)]]
            else:
                pred_windows = []

            preds_by_qid[qid] = {
                "qid": qid,
                "pred_relevant_windows": pred_windows,
                "pred_exist_score": float(score),
                "raw_info": {
                    "interval": interval,
                    "max_prob": max_prob,
                    "interval_max": interval_max,
                    "interval_mean": interval_mean,
                    "mean_prob": q_pred.get("mean_prob", 0.0),
                },
            }

    # Ensure all GT queries have predictions
    missing_qids = [qid for qid in gt_by_qid if qid not in preds_by_qid]
    if missing_qids:
        print(f"Warning: {len(missing_qids)} queries missing from predictions! (Total queries: {len(gt_by_qid)})")
        for qid in missing_qids:
            preds_by_qid[qid] = {
                "qid": qid,
                "pred_relevant_windows": [],
                "pred_exist_score": 0.0,
            }

    ordered_predictions = [preds_by_qid[gt["qid"]] for gt in ground_truth]

    # Save standardized submission file
    submission_path = out_dir / f"{args.split_name.lower()}_submission_{args.score_type}.jsonl"
    with open(submission_path, "w") as f:
        for p in ordered_predictions:
            f.write(json.dumps({
                "qid": p["qid"],
                "pred_relevant_windows": p["pred_relevant_windows"],
                "pred_exist_score": p["pred_exist_score"],
            }) + "\n")
    print(f"Saved submission file to {submission_path}")

    # 4. Run official evaluation
    print("\n" + "=" * 65)
    print(f"--- RUNNING OFFICIAL SOCCERGMR EVALUATION ({args.model_name} on {args.split_name}) ---")
    print("=" * 65)

    eval_result = evaluate(ordered_predictions, ground_truth)

    mR_res = compute_mR(ordered_predictions, ground_truth, k_list=(1, 3, 5))
    mIoU_res = compute_mIoU(ordered_predictions, ground_truth, k_list=(1, 3, 5))

    gmiou1_auc_pct = eval_result["orc_gap"]["g1_auc_pct"]
    gmiou3_auc_pct = compute_gmiou_k_auc(ordered_predictions, ground_truth, k=3)
    positive = [bool(item["relevant_windows"]) for item in ground_truth]

    results_summary = {
        "model": args.model_name,
        "split": args.split_name,
        "num_queries": len(ground_truth),
        "num_positive_queries": int(sum(positive)),
        "num_negative_queries": int(len(ground_truth) - sum(positive)),
        "score_type": args.score_type,
        "primary_metrics": {
            "mAP": eval_result["brief"]["mAP"],
            "AUROC": eval_result["brief"]["AUROC"],
            "Gmiou@1_AUC_pct": round(gmiou1_auc_pct, 2),
            "Gmiou@3_AUC_pct": round(gmiou3_auc_pct, 2),
            "Oracle_Gmiou@1_pct": eval_result["orc_gap"]["oracle_g1_pct"],
            "Oracle_Gap_pct": eval_result["orc_gap"]["gap_pct"],
        },
        "localization_metrics": {
            "mAP": eval_result["brief"]["mAP"],
            "mR@1": mR_res.get("mR@1"),
            "mR@3": mR_res.get("mR@3"),
            "mR@5": mR_res.get("mR@5"),
            "mIoU@1": mIoU_res.get("mIoU@1"),
            "mIoU@3": mIoU_res.get("mIoU@3"),
            "mIoU@5": mIoU_res.get("mIoU@5"),
        },
        "presence_metrics": {
            "AUROC": eval_result["brief"]["AUROC"],
            "GMR_CLS": eval_result.get("GMR-CLS", {}),
        },
        "gmiou_fixed_thresholds": eval_result.get("gmiou", {}),
    }

    summary_path = out_dir / f"evaluation_summary_{args.score_type}.json"
    with open(summary_path, "w") as f:
        json.dump(results_summary, f, indent=2)
    print(f"Saved evaluation summary to {summary_path}")

    print("\n" + "=" * 65)
    print(f"               BENCHMARK EVALUATION RESULTS")
    print("=" * 65)
    print(f"Model:                     {args.model_name}")
    print(f"Split:                     {args.split_name} ({len(ground_truth)} queries: {sum(positive)} positive, {len(ground_truth) - sum(positive)} negative)")
    print(f"Score Mode:                {args.score_type}")
    print("-" * 65)
    print(f"mAP (%):                   {results_summary['primary_metrics']['mAP']:.2f}%")
    print(f"AUROC (%):                 {results_summary['primary_metrics']['AUROC']:.2f}%")
    print(f"G-mIoU@1 AUC (%):          {results_summary['primary_metrics']['Gmiou@1_AUC_pct']:.2f}%")
    print(f"G-mIoU@3 AUC (%):          {results_summary['primary_metrics']['Gmiou@3_AUC_pct']:.2f}%")
    print(f"Oracle G-mIoU@1 (%):       {results_summary['primary_metrics']['Oracle_Gmiou@1_pct']:.2f}%")
    print(f"Oracle Gap (%):            {results_summary['primary_metrics']['Oracle_Gap_pct']:.2f}%")
    print("-" * 65)
    print(f"mR@1 (%):                  {results_summary['localization_metrics']['mR@1']:.2f}%")
    print(f"mR@3 (%):                  {results_summary['localization_metrics']['mR@3']:.2f}%")
    print(f"mIoU@1 (%):                {results_summary['localization_metrics']['mIoU@1']:.2f}%")
    print(f"mIoU@3 (%):                {results_summary['localization_metrics']['mIoU@3']:.2f}%")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
