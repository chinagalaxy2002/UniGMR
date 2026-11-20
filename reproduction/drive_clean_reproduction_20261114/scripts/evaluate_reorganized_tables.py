#!/usr/bin/env python3
"""Recompute the ceiling-aware CSV values used by the existing reorganized tables."""

from __future__ import annotations

import argparse
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np

from soccergmr.evaluation import compute_orc_gap
from soccergmr.evaluation.official.metrics import (
    _clean_pred_windows,
    _compute_set_iou_score,
    get_existence_score,
)


BACKBONES = (
    "moment_detr", "qd_detr", "cg_detr", "sim_detr",
    "eatr", "bm_detr", "bam_detr", "uvcom",
)
METHODS = {"baseline": "baseline", "e9": "dmma", "e9_geq": "unigmr"}
SPLITS = ("test_full", "test_standard")
GROUPS = ("null", "single", "multi", "all")
THRESHOLDS = np.asarray([round(index * 0.01, 2) for index in range(101)])


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def round2(value: float) -> float:
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def mean(rows: list[dict], field: str) -> float:
    value = sum(Decimal(str(row[field])) for row in rows) / Decimal(len(rows))
    return float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def subset(rows: list[dict], group: str) -> list[dict]:
    if group == "null":
        return [row for row in rows if not row["relevant_windows"]]
    if group == "single":
        return [row for row in rows if len(row["relevant_windows"]) == 1]
    if group == "multi":
        return [row for row in rows if len(row["relevant_windows"]) >= 2]
    return rows


def triplet(predictions: list[dict], truth: list[dict], rank: int) -> dict[str, float]:
    if rank == 1:
        area, oracle, gap = compute_orc_gap(predictions, truth)
        return {"oracle": oracle, "auc": area, "gap": gap}

    by_qid = {row["qid"]: row for row in predictions}
    accepted, rejected, scores, positives = [], [], [], []
    for item in truth:
        prediction = by_qid[item["qid"]]
        score, _ = get_existence_score(prediction)
        windows = _clean_pred_windows(
            prediction.get("pred_relevant_windows", []), max_pred_windows=10
        )
        accepted.append(
            _compute_set_iou_score(
                [window[:2] for window in windows[:rank]], item["relevant_windows"]
            )
        )
        rejected.append(_compute_set_iou_score([], item["relevant_windows"]))
        scores.append(score)
        positives.append(bool(item["relevant_windows"]))
    curve = np.where(
        np.asarray(scores)[:, None] > THRESHOLDS[None, :],
        np.asarray(accepted)[:, None],
        np.asarray(rejected)[:, None],
    ).mean(axis=0)
    integrate = getattr(np, "trapezoid", np.trapz)
    area = round2(100.0 * float(integrate(curve, THRESHOLDS)))
    oracle = round2(
        100.0
        * float(
            np.where(
                np.asarray(positives), np.asarray(accepted), np.asarray(rejected)
            ).mean()
        )
    )
    return {"oracle": oracle, "auc": area, "gap": round2(oracle - area)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--basic-table1", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    labels = {
        "test_full": read_jsonl(args.data_root / "labels/Full/test.jsonl"),
        "test_standard": read_jsonl(args.data_root / "labels/Standard/test.jsonl"),
    }
    cardinality: list[dict] = []
    multitarget: list[dict] = []
    all_rank3: list[dict] = []

    for split in SPLITS:
        truth = labels[split]
        truth_by_group = {group: subset(truth, group) for group in GROUPS}
        for backbone in BACKBONES:
            for method, directory in METHODS.items():
                predictions = read_jsonl(
                    args.predictions
                    / "release" / split / backbone / directory / "predictions.jsonl"
                )
                by_qid = {row["qid"]: row for row in predictions}
                for group in GROUPS:
                    group_truth = truth_by_group[group]
                    group_predictions = [by_qid[row["qid"]] for row in group_truth]
                    values = triplet(group_predictions, group_truth, rank=1)
                    cardinality.append({
                        "split": split,
                        "backbone": backbone,
                        "method": method,
                        "group": group,
                        "num_queries": len(group_truth),
                        **values,
                        "utilization_pct": round2(100 * values["auc"] / values["oracle"]),
                    })
                rank3_values = triplet(predictions, truth, rank=3)
                all_rank3.append({
                    "split": split,
                    "backbone": backbone,
                    "method": method,
                    **rank3_values,
                })
                multi_truth = truth_by_group["multi"]
                multi_predictions = [by_qid[row["qid"]] for row in multi_truth]
                for rank in (1, 3, 5):
                    values = triplet(multi_predictions, multi_truth, rank=rank)
                    multitarget.append({
                        "split": split,
                        "backbone": backbone,
                        "method": method,
                        "k": rank,
                        "num_queries": len(multi_truth),
                        **values,
                        "utilization_pct": round2(100 * values["auc"] / values["oracle"]),
                    })

    cardinality_macro: list[dict] = []
    for split in SPLITS:
        for method in METHODS:
            for group in GROUPS:
                selected = [
                    row for row in cardinality
                    if row["split"] == split and row["method"] == method and row["group"] == group
                ]
                cardinality_macro.append({
                    "split": split,
                    "backbone": "macro",
                    "method": method,
                    "group": group,
                    "num_queries": selected[0]["num_queries"],
                    **{field: mean(selected, field) for field in ("oracle", "auc", "gap", "utilization_pct")},
                })
    cardinality.extend(cardinality_macro)

    for split in SPLITS:
        for method in METHODS:
            selected = [
                row for row in all_rank3
                if row["split"] == split and row["method"] == method
            ]
            all_rank3.append({
                "split": split,
                "backbone": "macro",
                "method": method,
                **{field: mean(selected, field) for field in ("oracle", "auc", "gap")},
            })

    all_lookup = {
        (row["split"], row["backbone"], row["method"]): row
        for row in cardinality if row["group"] == "all"
    }
    rank3_lookup = {
        (row["split"], row["backbone"], row["method"]): row
        for row in all_rank3
    }
    table1 = []
    for row in read_csv(args.basic_table1):
        backbone = "macro" if row["backbone"] == "eight_backbone_macro" else row["backbone"]
        values = all_lookup[(row["split"], backbone, row["method"])]
        rank3_values = rank3_lookup[(row["split"], backbone, row["method"])]
        table1.append({
            "split": row["split"],
            "backbone": row["backbone"],
            "method": row["method"],
            "mean_average_precision": row["mean_average_precision"],
            "existence_area_under_roc": row["existence_area_under_roc"],
            "oracle_localization_ceiling": values["oracle"],
            "end_to_end_curve_area": values["auc"],
            "unused_oracle_ceiling": values["gap"],
            "oracle_localization_ceiling_rank_3": rank3_values["oracle"],
            "end_to_end_curve_area_rank_3": rank3_values["auc"],
            "unused_oracle_ceiling_rank_3": rank3_values["gap"],
        })

    write_csv(args.output / "table1_ceiling_aware.csv", table1)
    write_csv(args.output / "table3_cardinality.csv", cardinality)
    write_csv(args.output / "table4_multitarget_gmiou.csv", multitarget)


if __name__ == "__main__":
    main()
