"""Evaluate Video MLLM predictions on Soccer-GMR benchmarks (Table S5).

Supports both:
  1. Direct evaluation of arbitrary prediction shard JSONL files against a Soccer-GMR
     ground-truth split (`evaluate_shards`).
  2. Reproducible replay of the archived Video MLLM predictions in ``recorded/video_mllm/``
     for VideoJev-4B, Video-ORA-4B, and TimeLens2-4B on Standard and Full-Decodable
     splits (`evaluate_archived_mllms`), reporting AUROC and mAP for Table S5.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from unigmr.evaluation import evaluate
from unigmr.evaluation.official.metrics import (
    _clean_pred_windows,
    _compute_set_iou_score,
    compute_mIoU,
    compute_mR,
    get_existence_score,
)
from unigmr.io import dump_json, dump_jsonl, read_jsonl, write_csv
from unigmr.paths import ensure_output_dir, get_recorded_dir, label_path

ARCHIVED_MLLM_MODELS: dict[str, tuple[str, str]] = {
    "VideoJev-4B": ("videojev", ""),
    "Video-ORA-4B": ("video_ora", "_ora"),
    "TimeLens2-4B": ("timelens2", "_timelens2"),
}

# Published Table S5 reference values (Soccer-GMR Standard) for literature baselines
TABLE_S5_LITERATURE_MLLMS: list[dict[str, Any]] = [
    {"method": "TimeChat-7B", "split": "standard", "AUROC": 50.85, "mAP": 0.49, "source": "published"},
    {"method": "TRACE-7B", "split": "standard", "AUROC": 50.00, "mAP": 1.40, "source": "published"},
    {"method": "Qwen3-VL-4B (ZS)", "split": "standard", "AUROC": 47.66, "mAP": 2.15, "source": "published"},
    {"method": "Qwen3-VL-4B (GRPO)", "split": "standard", "AUROC": 53.21, "mAP": 2.91, "source": "published"},
]

# Reference values for archived local MLLM shards (Standard = Table S5, Full = Full-Decodable)
TABLE_S5_ARCHIVED_REFERENCE: dict[tuple[str, str], dict[str, float]] = {
    ("VideoJev-4B", "standard"): {"AUROC": 64.18, "mAP": 1.98},
    ("Video-ORA-4B", "standard"): {"AUROC": 62.44, "mAP": 1.61},
    ("TimeLens2-4B", "standard"): {"AUROC": 58.79, "mAP": 1.79},
    ("VideoJev-4B", "full"): {"AUROC": 63.35, "mAP": 2.58},
    ("Video-ORA-4B", "full"): {"AUROC": 61.86, "mAP": 1.62},
    ("TimeLens2-4B", "full"): {"AUROC": 58.41, "mAP": 2.37},
}


def _trapz(y: Any, x: Any) -> float:
    fn = getattr(np, "trapezoid", None)
    if fn is None:
        fn = np.trapz
    return float(fn(y, x))


def compute_gmiou_k_auc(
    predictions: Sequence[dict[str, Any]],
    ground_truth: Sequence[dict[str, Any]],
    k: int = 3,
) -> float:
    """Compute G-mIoU@k AUC (%) across decision thresholds [0.00, 0.01, ..., 1.00]."""
    if not ground_truth:
        raise ValueError("ground_truth must be non-empty")
    by_qid = {p["qid"]: p for p in predictions}
    missing = [g["qid"] for g in ground_truth if g["qid"] not in by_qid]
    if missing:
        raise ValueError(f"Missing predictions for {len(missing)} ground-truth qid(s), e.g. {missing[:5]}")
    ordered = [by_qid[g["qid"]] for g in ground_truth]
    rejected, accepted, scores = [], [], []
    for pred, gt in zip(ordered, ground_truth, strict=True):
        score_val, _ = get_existence_score(pred)
        scores.append(float(score_val))
        rejected.append(_compute_set_iou_score([], gt["relevant_windows"]))
        clean = _clean_pred_windows(pred["pred_relevant_windows"], max_pred_windows=10)
        accepted.append(_compute_set_iou_score([w[:2] for w in clean[:k]], gt["relevant_windows"]))
    thresholds = [round(t * 0.01, 2) for t in range(101)]
    mask = np.asarray(scores)[:, None] > np.asarray(thresholds)
    ious = np.where(mask, np.asarray(accepted)[:, None], np.asarray(rejected)[:, None])
    curve = ious.mean(axis=0).tolist()
    return round(_trapz(curve, thresholds) * 100.0, 2)


VALID_SCORE_TYPES: tuple[str, ...] = ("max", "interval_max", "interval_mean")


def _merge_shard_predictions(
    shard_files: Sequence[str | Path],
    ground_truth: Sequence[dict[str, Any]],
    score_type: str = "max",
) -> list[dict[str, Any]]:
    if not shard_files:
        raise ValueError("At least one MLLM prediction shard file is required")
    if score_type not in VALID_SCORE_TYPES:
        raise ValueError(f"Unsupported score_type {score_type!r}; expected one of {VALID_SCORE_TYPES}")

    raw_predictions: list[dict[str, Any]] = []
    seen_videos: set[str] = set()
    for shard_file in shard_files:
        path = Path(shard_file)
        if not path.is_file():
            raise FileNotFoundError(f"MLLM prediction shard not found: {path}")
        for line_idx, item in enumerate(read_jsonl(path), start=1):
            if not isinstance(item, dict) or "video_key" not in item:
                raise ValueError(f"Malformed MLLM shard entry at {path}:{line_idx} (missing 'video_key')")
            v_key = str(item["video_key"])
            if v_key in seen_videos:
                continue
            seen_videos.add(v_key)
            raw_predictions.append(item)

    if not raw_predictions:
        raise ValueError(f"No prediction records found across shard file(s): {[str(p) for p in shard_files]}")

    preds_by_qid: dict[Any, dict[str, Any]] = {}
    for v_entry in raw_predictions:
        preds = v_entry.get("predictions", [])
        if not isinstance(preds, list):
            raise ValueError(f"Expected list for 'predictions' on video_key={v_entry['video_key']!r}")
        for q_pred in preds:
            if "qid" not in q_pred:
                raise ValueError(f"Missing 'qid' in prediction entry for video_key={v_entry['video_key']!r}")
            qid = q_pred["qid"]
            interval = q_pred.get("interval")
            max_prob = q_pred.get("max_prob", 0.0)
            interval_max = q_pred.get("interval_max", max_prob)
            interval_mean = q_pred.get("interval_mean", max_prob)

            if score_type == "interval_max":
                prob = float(interval_max)
            elif score_type == "interval_mean":
                prob = float(interval_mean)
            else:
                prob = float(max_prob)
            if not math.isfinite(prob):
                raise ValueError(f"Non-finite MLLM existence score for qid={qid}: {prob}")

            spans = q_pred.get("spans")
            if spans is not None and isinstance(spans, list) and len(spans) > 0:
                pred_windows = [
                    [float(s[0]), float(s[1]), prob]
                    for s in spans
                    if len(s) >= 2 and float(s[1]) > float(s[0])
                ]
            elif interval and len(interval) >= 2 and float(interval[1]) > float(interval[0]):
                pred_windows = [[float(interval[0]), float(interval[1]), prob]]
            else:
                pred_windows = []

            preds_by_qid[qid] = {
                "qid": qid,
                "pred_relevant_windows": pred_windows,
                "pred_exist_score": prob,
            }

    matched_qids = sum(1 for gt in ground_truth if gt["qid"] in preds_by_qid)
    if matched_qids == 0:
        raise ValueError(
            "Zero ground-truth qids matched the provided MLLM prediction shards. "
            "Check that shard files correspond to the selected Soccer-GMR split."
        )

    for gt in ground_truth:
        qid = gt["qid"]
        if qid not in preds_by_qid:
            preds_by_qid[qid] = {
                "qid": qid,
                "pred_relevant_windows": [],
                "pred_exist_score": 0.0,
            }
    return [preds_by_qid[gt["qid"]] for gt in ground_truth]


def evaluate_shards(
    shard_files: Sequence[str | Path],
    ground_truth_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    score_type: str = "max",
    model_name: str = "VideoJev-4B",
    split_name: str = "Standard",
    quiet: bool = False,
) -> dict[str, Any]:
    """Evaluate merged Video MLLM prediction shards using the official GMR evaluator."""
    gt_path = Path(ground_truth_path)
    if not gt_path.is_file():
        raise FileNotFoundError(
            f"Ground-truth label file not found: {gt_path}. "
            "Run `bash scripts/setup_symlinks.sh <assets_root>` or set UNIGMR_ASSETS."
        )
    ground_truth = read_jsonl(gt_path)
    if not ground_truth:
        raise ValueError(f"Ground-truth label file is empty: {gt_path}")
    gt_qids = [row["qid"] for row in ground_truth]
    if len(gt_qids) != len(set(gt_qids)):
        raise ValueError(f"Duplicate qids in ground-truth label file: {gt_path}")
    ordered_predictions = _merge_shard_predictions(shard_files, ground_truth, score_type=score_type)

    eval_result = evaluate(ordered_predictions, ground_truth)
    mr_res = compute_mR(ordered_predictions, ground_truth, k_list=(1, 3, 5))
    miou_res = compute_mIoU(ordered_predictions, ground_truth, k_list=(1, 3, 5))

    gmiou1_auc_pct = eval_result["orc_gap"]["g1_auc_pct"]
    gmiou3_auc_pct = compute_gmiou_k_auc(ordered_predictions, ground_truth, k=3)
    positive = [bool(item["relevant_windows"]) for item in ground_truth]

    summary: dict[str, Any] = {
        "model": model_name,
        "split": split_name,
        "num_queries": len(ground_truth),
        "num_positive_queries": int(sum(positive)),
        "num_negative_queries": int(len(ground_truth) - sum(positive)),
        "score_type": score_type,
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
            "mR@1": mr_res.get("mR@1"),
            "mR@3": mr_res.get("mR@3"),
            "mR@5": mr_res.get("mR@5"),
            "mIoU@1": miou_res.get("mIoU@1"),
            "mIoU@3": miou_res.get("mIoU@3"),
            "mIoU@5": miou_res.get("mIoU@5"),
        },
        "presence_metrics": {
            "AUROC": eval_result["brief"]["AUROC"],
            "GMR_CLS": eval_result.get("GMR-CLS", {}),
        },
        "gmiou_fixed_thresholds": eval_result.get("gmiou", {}),
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        dump_jsonl(out / f"{split_name.lower()}_submission_{score_type}.jsonl", ordered_predictions)
        dump_json(out / f"evaluation_summary_{score_type}.json", summary)

    if not quiet:
        pm = summary["primary_metrics"]
        print(
            f"[MLLM] {model_name:14s} | {split_name:8s} (n={len(ground_truth):4d}) | "
            f"AUROC={pm['AUROC']:.2f}% | mAP={pm['mAP']:.2f}% | G@1-AUC={pm['Gmiou@1_AUC_pct']:.2f}%",
            flush=True,
        )
    return summary


def resolve_archived_shards(
    model_name: str,
    split: str,
    recorded_root: Path | None = None,
) -> list[Path]:
    """Resolve the two archived shard JSONL files in ``recorded/video_mllm/``."""
    if model_name not in ARCHIVED_MLLM_MODELS:
        raise ValueError(f"Unknown archived MLLM {model_name!r}; expected one of {tuple(ARCHIVED_MLLM_MODELS)}")
    if split not in ("standard", "full"):
        raise ValueError(f"Unknown split {split!r}; expected 'standard' or 'full'")
    script_key, suffix = ARCHIVED_MLLM_MODELS[model_name]
    tag = "_videojev" if split == "full" and script_key == "videojev" else suffix
    base = (Path(recorded_root) if recorded_root is not None else (get_recorded_dir() / "video_mllm")).resolve()
    shards = [base / f"eval_results_{split}{tag}" / f"shard_{idx}.jsonl" for idx in (0, 1)]
    missing = [str(p) for p in shards if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Archived Video MLLM shards missing for {model_name}/{split}: {missing}. "
            f"Run `bash scripts/setup_symlinks.sh <assets_root>` or set UNIGMR_ASSETS."
        )
    return shards


def evaluate_archived_mllms(
    *,
    models: Sequence[str] | str = "all",
    splits: Sequence[str] | str = ("standard",),
    output_dir: str | Path | None = None,
    recorded_root: str | Path | None = None,
    score_type: str = "max",
    verify: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    """Evaluate archived local Video MLLM predictions for Table S5 (and optional Full split)."""
    selected_models = (
        tuple(ARCHIVED_MLLM_MODELS)
        if models == "all"
        else ((models,) if isinstance(models, str) else tuple(models))
    )
    selected_splits = (
        ("standard", "full")
        if splits == "all"
        else ((splits,) if isinstance(splits, str) else tuple(splits))
    )
    out_root = ensure_output_dir(output_dir, "video_mllm_eval") if output_dir is not None else None
    rec_root = Path(recorded_root) if recorded_root is not None else None

    records: list[dict[str, Any]] = []
    details: dict[str, dict[str, Any]] = {}
    verification: dict[str, Any] = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}

    for model_name in selected_models:
        details[model_name] = {}
        for split in selected_splits:
            shards = resolve_archived_shards(model_name, split, recorded_root=rec_root)
            gt_path = label_path(f"test_{split}")
            sub_out = (out_root / model_name / split) if out_root is not None else None
            summary = evaluate_shards(
                shards,
                gt_path,
                output_dir=sub_out,
                score_type=score_type,
                model_name=model_name,
                split_name=split.title(),
                quiet=quiet,
            )
            details[model_name][split] = summary
            pm = summary["primary_metrics"]
            records.append(
                {
                    "method": model_name,
                    "split": split,
                    "AUROC": round(float(pm["AUROC"]), 2),
                    "mAP": round(float(pm["mAP"]), 2),
                    "Gmiou@1_AUC_pct": round(float(pm["Gmiou@1_AUC_pct"]), 2),
                    "Oracle_Gmiou@1_pct": round(float(pm["Oracle_Gmiou@1_pct"]), 2),
                    "source": "archived_shards",
                }
            )
            if verify and (model_name, split) in TABLE_S5_ARCHIVED_REFERENCE:
                ref = TABLE_S5_ARCHIVED_REFERENCE[(model_name, split)]
                for key, ref_val in ref.items():
                    got_val = round(float(pm[key]), 2)
                    diff = round(abs(got_val - ref_val), 4)
                    verification["checked"] += 1
                    verification["max_diff"] = max(verification["max_diff"], diff)
                    if diff > 0.02:
                        verification["passed"] = False
                        verification["mismatches"].append(
                            {
                                "model": model_name,
                                "split": split,
                                "metric": key,
                                "reproduced": got_val,
                                "reference": ref_val,
                                "diff": diff,
                            }
                        )

    table_s5_rows = [
        *TABLE_S5_LITERATURE_MLLMS,
        *[
            {"method": r["method"], "split": r["split"], "AUROC": r["AUROC"], "mAP": r["mAP"], "source": r["source"]}
            for r in records
            if r["split"] == "standard"
        ],
    ]

    result = {
        "table": "Table S5 (Video MLLM Comparison on Soccer-GMR)",
        "score_type": score_type,
        "records": records,
        "table_s5_standard": table_s5_rows,
        "details": details,
        "verification": verification,
    }

    if out_root is not None:
        write_csv(out_root / "table_s5_mllm.csv", records)
        dump_json(out_root / "table_s5_mllm.json", result)
        md_lines = [
            "# Table S5: Video MLLM Comparison on Soccer-GMR",
            "",
            "| Method | Split | AUROC ↑ | mAP ↑ | Source |",
            "|---|---|---:|---:|---|",
        ]
        for row in table_s5_rows:
            md_lines.append(
                f"| {row['method']} | {row['split']} | {row['AUROC']:.2f} | {row['mAP']:.2f} | {row['source']} |"
            )
        (out_root / "table_s5_mllm.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    if verify:
        if verification["checked"] == 0:
            verification["passed"] = False
            verification["mismatches"].append({"error": "zero_cells_checked"})
        if not verification["passed"]:
            raise RuntimeError(f"Video MLLM Table S5 verification failed: {verification['mismatches']}")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("archived", "shards"), default="archived")
    parser.add_argument("--model", choices=("all", *ARCHIVED_MLLM_MODELS), default="all")
    parser.add_argument("--split", choices=("all", "standard", "full"), default="standard")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--recorded-root", type=Path, default=None)
    parser.add_argument("--score-type", choices=("max", "interval_max", "interval_mean"), default="max")
    parser.add_argument("--verify", action="store_true", help="Verify reproduced metrics against Table S5 reference")
    # Direct shard-evaluation options (--mode shards)
    parser.add_argument("--shard-files", nargs="+", type=Path, default=None)
    parser.add_argument("--ground-truth", type=Path, default=None)
    parser.add_argument("--model-name", default="VideoJev-4B")
    parser.add_argument("--split-name", default="Standard")
    args = parser.parse_args(argv)

    if args.mode == "shards":
        if not args.shard_files or args.ground_truth is None:
            parser.error("--mode shards requires --shard-files and --ground-truth")
        summary = evaluate_shards(
            args.shard_files,
            args.ground_truth,
            output_dir=args.output,
            score_type=args.score_type,
            model_name=args.model_name,
            split_name=args.split_name,
        )
        print(json.dumps(summary["primary_metrics"], indent=2))
        return

    res = evaluate_archived_mllms(
        models=args.model,
        splits=args.split,
        output_dir=args.output,
        recorded_root=args.recorded_root,
        score_type=args.score_type,
        verify=args.verify,
    )
    if args.verify:
        v = res["verification"]
        print(f"[Table S5 Verify] PASS: checked {v['checked']} cells, max_diff={v['max_diff']:.4f}", flush=True)


if __name__ == "__main__":
    main()
