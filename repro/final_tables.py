#!/usr/bin/env python3
"""Reproducible audit script for ICME paper updates:
  1. 8-backbone macro `+ DMMA + GEQ (Replace + Platt)` row in Table II.
  2. Verified 8/8 `CG-DETR AC` cell & updated 8-backbone macro in Table IV / Table X.
"""

import argparse
from math import isclose
from pathlib import Path
import json
import sys
from statistics import mean
from zipfile import ZipFile

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from common import DELIVERY, EXPERIMENTS, RECORDED, RESULTS, label, output_dir, setup_sources

setup_sources()
sys.path.insert(0, str(EXPERIMENTS / "uvcom_unigmr_audit_20261119"))
from fusion_nonnegative import bounded_fit, load_pair
from metrics import fit, localization_scores, logit_feature, score
from soccergmr.evaluation.official.metrics import compute_mAP
from soccergmr.io import dump_json, read_json, read_jsonl, sha256


def audit_table2_replace_platt():
    splits = ("test_standard", "test_full", "verbose")
    labels = {sp: read_jsonl(label(sp)) for sp in ("val", *splits)}
    cols = (
        "auroc",
        "r85_gmiou1",
        "r85_tnr",
        "r85_tpr",
        "r90_gmiou1",
        "r90_tnr",
        "r90_tpr",
        "raw_ece",
        "cal_gmiou1_auc",
    )
    with ZipFile(DELIVERY / "DMMA_GEQ_AUROC_test_results_20261119.zip") as arc:
        backbones = json.loads(arc.read("results/summary_complete.json"))["backbones"]
        per_split = {sp: {m: [] for m in ("dmma", "replace", "replace_platt", "unigmr")} for sp in splits}
        for bb in backbones:
            _, x_val, y_val = load_pair(arc, labels, bb, "val")
            p_val_dmma = expit(x_val[:, 0])
            p_val_geq = expit(x_val[:, 1])
            params = bounded_fit(x_val, y_val)
            p_val_fused = expit(x_val @ params[:2] + params[2])

            wp_dmma = fit(p_val_dmma, y_val)
            wp_geq = fit(p_val_geq, y_val)
            p_val_geq_platt = wp_geq.platt.predict_proba(logit_feature(p_val_geq))[:, 1]
            wp_geq_platt = fit(p_val_geq_platt, y_val)
            wp_fused = fit(p_val_fused, y_val)

            for sp in splits:
                rows, x_sp, y_sp = load_pair(arc, labels, bb, sp)
                loc = localization_scores(rows, labels[sp])
                p_dmma = expit(x_sp[:, 0])
                p_geq = expit(x_sp[:, 1])
                p_geq_platt = wp_geq.platt.predict_proba(logit_feature(p_geq))[:, 1]
                p_fused = expit(x_sp @ params[:2] + params[2])
                for m, p, wp in (
                    ("dmma", p_dmma, wp_dmma),
                    ("replace", p_geq, wp_geq),
                    ("replace_platt", p_geq_platt, wp_geq_platt),
                    ("unigmr", p_fused, wp_fused),
                ):
                    s = score(wp, p, y_sp, loc)
                    s["auroc"] = 100.0 * float(roc_auc_score(y_sp, p))
                    per_split[sp][m].append({"backbone": bb, **{c: s[c] for c in cols}})

    macro = {}
    for sp in splits:
        macro[sp] = {
            m: {c: round(mean(r[c] for r in per_split[sp][m]), 4) for c in cols}
            for m in ("dmma", "replace", "replace_platt", "unigmr")
        }
    return {"backbones": backbones, "macro": macro, "per_backbone": per_split}


def audit_table4_cg_detr_ac():
    root = RECORDED / "dmma_abc"
    bbs = ("moment_detr", "qd_detr", "cg_detr", "sim_detr", "eatr", "bm_detr", "bam_detr", "uvcom")
    gt = {sp: read_jsonl(label(sp)) for sp in ("test_standard", "test_full")}
    abc = {
        "moment_detr": (13.35, 12.99),
        "qd_detr": (17.41, 14.57),
        "cg_detr": (19.38, 17.12),
        "sim_detr": (21.69, 20.31),
        "eatr": (17.54, 15.59),
        "bm_detr": (14.23, 12.38),
        "bam_detr": (24.21, 22.17),
        "uvcom": (21.29, 19.48),
    }
    rows = []
    for bb in bbs:
        res_dir = root / f"{bb}/AC/seed2023/e9"
        p_std = read_json(res_dir / "test_standard/provenance.json")
        p_full = read_json(res_dir / "test_full/provenance.json")
        for split, record in (("test_standard", p_std), ("test_full", p_full)):
            if sha256(label(split)) != record["labels_sha256"]:
                raise ValueError(f"Label SHA-256 mismatch for {bb}/{split}")
            if sha256(res_dir / split / "predictions.jsonl") != record["artifacts"]["predictions.jsonl"]:
                raise ValueError(f"Prediction SHA-256 mismatch for {bb}/{split}")
        m_std = compute_mAP(read_jsonl(res_dir / "test_standard/predictions.jsonl"), gt["test_standard"], num_workers=1)["mAP"]
        m_full = compute_mAP(read_jsonl(res_dir / "test_full/predictions.jsonl"), gt["test_full"], num_workers=1)["mAP"]
        rows.append(
            {
                "backbone": bb,
                "std_mAP": m_std,
                "full_mAP": m_full,
                "abc_minus_ac_std": round(abc[bb][0] - m_std, 4),
                "abc_minus_ac_full": round(abc[bb][1] - m_full, 4),
                "best_epoch": p_std["best_epoch"],
                "checkpoint_sha256": p_std["checkpoint_sha256"],
                "std_labels_sha256": p_std["labels_sha256"],
                "full_labels_sha256": p_full["labels_sha256"],
                "source_identity": p_std["source_identity"],
            }
        )
    return {
        "per_backbone": rows,
        "macro_ac_std": round(mean(r["std_mAP"] for r in rows), 4),
        "macro_ac_full": round(mean(r["full_mAP"] for r in rows), 4),
        "macro_abc_minus_ac_std": round(mean(r["abc_minus_ac_std"] for r in rows), 4),
        "macro_abc_minus_ac_full": round(mean(r["abc_minus_ac_full"] for r in rows), 4),
        "wins_std": sum(r["abc_minus_ac_std"] > 0 for r in rows),
        "wins_full": sum(r["abc_minus_ac_full"] > 0 for r in rows),
    }


def matches(actual, expected):
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(matches(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(matches(a, b) for a, b in zip(actual, expected))
    if isinstance(expected, float):
        return isclose(actual, expected, rel_tol=0, abs_tol=1e-6)
    return actual == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = output_dir(args.output, "final_tables")
    for name, result in (
        ("table2_replace_platt_audit.json", audit_table2_replace_platt()),
        ("table4_cg_detr_ac_audit.json", audit_table4_cg_detr_ac()),
    ):
        if not matches(result, read_json(RESULTS / "final_audits" / name)):
            raise ValueError(f"Replay differs from {name}")
        dump_json(output / name, result)
    print(f"Replayed Table II Replace + Platt and Table IV AC in {output}")


if __name__ == "__main__":
    main()
