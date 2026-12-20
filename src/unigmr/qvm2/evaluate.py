"""17-split & 5-tier evaluation on QV-M^2-GMR (Table 3(a) & Table S8).

Loads Stage-1 and Stage-2 checkpoints under ``checkpoints/qvm2/`` and the
strictly video-disjoint 17-split evaluation suite under ``data/qvm2_gmr/``,
runs process-isolated inference on ``val.jsonl``, ``test.jsonl`` (100% ID),
and ``clean_5tier_disjoint/union.jsonl``, fits validation-only non-negative
L2 fusion (C=0.01) and R90/R85 operating points strictly on ``val.jsonl``,
and computes both Table 3(a) (per-backbone & 3-BB macro) and Table S8
(5-tier ID/OOD breakdown) with optional exact verification.
"""

from __future__ import annotations

import argparse
import copy
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from unigmr import checkpoint as ck
from unigmr.backbones.registry import get_spec
from unigmr.evaluation.operating_points import (
    aligned_predictions,
    fit,
    localization_scores,
    logit_feature,
    score,
)
from unigmr.io import dump_json, dump_jsonl, read_json, read_jsonl, sha256, write_csv
from unigmr.modules.fusion import FUSION_C, bounded_fit
from unigmr.paths import (
    QVM2_BACKBONES,
    ensure_output_dir,
    get_checkpoints_dir,
    qvm2_data_dir,
)
from unigmr.qvm2.prepare_data import COMPOSITIONS, ROTATIONS_PER_COMPOSITION
from unigmr.qvm2.train_stage1 import (
    QVM2_BACKBONE_GROUPS,
    QVM2_METHODS,
    QVM2GMRDataset,
    build_qvm2_backbone,
    build_qvm2_config,
    evaluate_qvm2_gmr,
    predict_continuous,
)
from unigmr.qvm2.train_stage2 import FrozenGEQ, combine_stage1_windows

DISPLAY_SHORT: dict[str, str] = {
    "moment_detr": "M-DETR",
    "cg_detr": "CG",
    "sim_detr": "Sim",
}

DISPLAY_FULL: dict[str, str] = {
    "moment_detr": "Moment-DETR",
    "bm_detr": "BM-DETR",
    "sim_detr": "Sim-DETR",
    "eatr": "EaTR",
    "qd_detr": "QD-DETR",
    "cg_detr": "CG-DETR",
    "bam_detr": "BAM-DETR",
    "uvcom": "UVCOM",
}

TIER_DEFINITIONS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("100% ID", "100% ID (1 split)", ("fixed_id100",)),
    ("75% ID", "75% ID / 25% OOD (4 splits)", ("clean_01", "clean_02", "clean_03", "clean_04")),
    ("50% ID", "50% ID / 50% OOD (4 splits)", ("clean_05", "clean_06", "clean_07", "clean_08")),
    ("25% ID", "25% ID / 75% OOD (4 splits)", ("clean_09", "clean_10", "clean_11", "clean_12")),
    ("0% ID", "0% ID / 100% OOD (4 splits)", ("clean_13", "clean_14", "clean_15", "clean_16")),
)

# Exact Table 3(a) reference values (v16 main paper)
PAPER_TABLE3A_REFERENCE: dict[tuple[str, str], dict[str, float]] = {
    ("moment_detr", "unigmr"): {"mAP": 16.81, "M.AP": 13.03, "N_Acc": 85.28, "G1": 50.96, "G_AUC": 47.79},
    ("cg_detr", "unigmr"): {"mAP": 28.73, "M.AP": 24.70, "N_Acc": 89.28, "G1": 55.72, "G_AUC": 52.17},
    ("sim_detr", "unigmr"): {"mAP": 33.37, "M.AP": 28.32, "N_Acc": 90.74, "G1": 57.55, "G_AUC": 54.61},
    ("macro", "baseline"): {"mAP": 25.36, "M.AP": 21.74, "N_Acc": 85.79, "G1": 53.45, "G_AUC": 50.42},
    ("macro", "dmma"): {"mAP": 26.30, "M.AP": 22.02, "N_Acc": 87.25, "G1": 54.12, "G_AUC": 51.32},
    ("macro", "unigmr"): {"mAP": 26.30, "M.AP": 22.02, "N_Acc": 88.43, "G1": 54.74, "G_AUC": 51.52},
}

# Exact Table S8 5-tier 3-backbone macro reference values (v16 supplement)
PAPER_TABLE_S8_REFERENCE: dict[str, dict[str, float]] = {
    "100% ID (1 split)": {"N_Acc": 91.04, "G1": 56.05, "G_AUC": 52.97, "d_N_Acc": 1.88, "d_G1": 0.91, "d_G_AUC": 0.77},
    "75% ID / 25% OOD (4 splits)": {"N_Acc": 90.03, "G1": 55.54, "G_AUC": 52.56, "d_N_Acc": 1.93, "d_G1": 0.94, "d_G_AUC": 0.93},
    "50% ID / 50% OOD (4 splits)": {"N_Acc": 88.86, "G1": 54.95, "G_AUC": 51.69, "d_N_Acc": 2.74, "d_G1": 1.34, "d_G_AUC": 1.15},
    "25% ID / 75% OOD (4 splits)": {"N_Acc": 87.24, "G1": 54.15, "G_AUC": 50.78, "d_N_Acc": 2.68, "d_G1": 1.32, "d_G_AUC": 0.98},
    "0% ID / 100% OOD (4 splits)": {"N_Acc": 86.95, "G1": 54.00, "G_AUC": 50.70, "d_N_Acc": 3.38, "d_G1": 1.66, "d_G_AUC": 1.45},
    "17-Split Mean": {"N_Acc": 88.43, "G1": 54.74, "G_AUC": 51.52, "d_N_Acc": 2.64, "d_G1": 1.29, "d_G_AUC": 1.10},
}


def _normalize_devices(devices: Sequence[str] | None) -> tuple[str, ...]:
    if not devices:
        return ("cuda:0",)
    out = [item.strip() for raw in devices for item in str(raw).split(",") if item.strip()]
    return tuple(out) if out else ("cuda:0",)


def _validate_eval_data_root(data_root: Path) -> None:
    required = (
        data_root / "annotations" / "val.jsonl",
        data_root / "annotations" / "test.jsonl",
        data_root / "clean_5tier_disjoint" / "AUDIT.json",
        data_root / "clean_5tier_disjoint" / "union.jsonl",
        data_root / "features",
    )
    missing = [p for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing QV-M^2-GMR evaluation assets under {data_root}: {[str(p) for p in missing]}. "
            "Run `bash scripts/setup_symlinks.sh <assets_root>`, set UNIGMR_ASSETS, or pass --data-root."
        )


# ---------------------------------------------------------------------------
# Process-Isolated Inference Worker
# ---------------------------------------------------------------------------
def infer_worker(
    backbone: str,
    method: str,
    ckpt_root: Path,
    data_root: Path,
    out_dir: Path,
    device: str,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Run live Stage-1 and Stage-2 inference for one (backbone, method) pair in an isolated process."""
    import torch

    torch.set_num_threads(2)
    pred_dir = out_dir / "predictions" / backbone / method
    marker = pred_dir / "done.json"
    if skip_existing and marker.is_file():
        print(f"[qvm2] reuse cached predictions for {backbone}/{method}", flush=True)
        return read_json(marker)

    _validate_eval_data_root(data_root)

    s1_path = ckpt_root / "stage1" / backbone / method / "best.pt"
    s2_path = ckpt_root / "stage2" / backbone / method / "best.pt"
    if not s1_path.is_file():
        raise FileNotFoundError(f"Missing QV-M^2 Stage-1 checkpoint: {s1_path}")
    if method == "dmma" and not s2_path.is_file():
        raise FileNotFoundError(f"Missing QV-M^2 Stage-2 checkpoint: {s2_path}")

    s1_sha = sha256(s1_path)
    saved_s1 = ck.load(s1_path, stage="gmr")
    cfg = build_qvm2_config(backbone, method, data_root, max_epochs=260, patience=50)
    cfg["data"]["features"]["standard"] = str(data_root / "features")
    cfg["data"]["features"]["full"] = str(data_root / "features")
    spec = get_spec(backbone)

    base, _ = build_qvm2_backbone(cfg, device)
    base.load_state_dict(saved_s1["model"], strict=True)
    base.eval()

    geq = None
    s2_sha = None
    try:
        if s2_path.is_file():
            saved_s2 = ck.load(s2_path, stage=f"frozen_{method}_geq")
            if saved_s2.get("s1_best_sha256") != s1_sha:
                raise ValueError(f"Stage-2 checkpoint SHA-256 mismatch for {backbone}/{method}")
            geq = FrozenGEQ(base, spec).to(device)
            geq.geq.load_state_dict(saved_s2["geq"], strict=True)
            geq.eval()
            s2_sha = sha256(s2_path)

        split_files = {
            "val": data_root / "annotations" / "val.jsonl",
            "fixed_id100": data_root / "annotations" / "test.jsonl",
            "union": data_root / "clean_5tier_disjoint" / "union.jsonl",
        }

        pred_dir.mkdir(parents=True, exist_ok=True)
        for split_name, split_path in split_files.items():
            cfg["data"]["splits"]["test_standard"] = str(split_path)
            ds = QVM2GMRDataset(cfg, "test_standard", spec)
            local_path = pred_dir / f"{split_name}_local.jsonl"
            s1_preds = predict_continuous(base, ds, cfg, device)
            dump_jsonl(local_path, s1_preds)
            if geq is not None:
                s2_raw = predict_continuous(geq, ds, cfg, device)
                s2_preds = combine_stage1_windows(local_path, s2_raw)
                dump_jsonl(pred_dir / f"{split_name}_geq.jsonl", s2_preds)
    finally:
        if geq is not None:
            geq.close()

    info = {
        "backbone": backbone,
        "method": method,
        "stage1_sha256": s1_sha,
        "stage2_sha256": s2_sha,
        "stage1_epoch": saved_s1.get("epoch"),
    }
    dump_json(marker, info)
    print(f"[qvm2] inferred {backbone}/{method} on {device}", flush=True)
    return info


# ---------------------------------------------------------------------------
# 17-Split & 5-Tier Aggregator (Table 3(a) & Table S8)
# ---------------------------------------------------------------------------
def score_qvm2_17splits(
    data_root: Path,
    out_dir: Path,
    *,
    backbones: Sequence[str] = QVM2_BACKBONES,
    verify: bool = False,
) -> dict[str, Any]:
    """Score cached 17-split predictions and write Table 3(a) & Table S8 summaries."""
    val_labels = read_jsonl(data_root / "annotations" / "val.jsonl")
    fixed_labels = read_jsonl(data_root / "annotations" / "test.jsonl")
    clean_dir = data_root / "clean_5tier_disjoint"
    audit = read_json(clean_dir / "AUDIT.json")

    all_sets: list[tuple[str, str, Path]] = [("fixed_id100", "100% ID", data_root / "annotations" / "test.jsonl")]
    for entry in audit["sets"]:
        all_sets.append((entry["name"], entry["tier"], clean_dir / entry["file"]))

    val_models: dict[tuple[str, str], dict[str, Any]] = {}
    fusion_records: dict[str, dict[str, float]] = {}
    pred_cache: dict[tuple[str, str], tuple[dict[Any, dict], dict[Any, dict] | None]] = {}
    loc_summary: dict[tuple[str, str], dict[str, float]] = {}

    for bb in backbones:
        for method in QVM2_METHODS:
            pdir = out_dir / "predictions" / bb / method
            v_loc = read_jsonl(pdir / "val_local.jsonl")
            _, vl, vy = aligned_predictions(v_loc, val_labels)
            entry: dict[str, Any] = {"wp_local": fit(vl, vy)}
            if (pdir / "val_geq.jsonl").is_file():
                v_geq = read_jsonl(pdir / "val_geq.jsonl")
                _, vg, _ = aligned_predictions(v_geq, val_labels)
                vx = np.column_stack((logit_feature(vl), logit_feature(vg)))
                w = bounded_fit(vx, vy, c=FUSION_C)
                vf = expit(vx @ w[:2] + w[2])
                entry.update(w=w, wp_geq=fit(vg, vy), wp_fusion=fit(vf, vy))
                if method == "dmma":
                    fusion_records[bb] = {
                        "C": FUSION_C,
                        "w_dmma": float(w[0]),
                        "w_geq": float(w[1]),
                        "intercept": float(w[2]),
                    }
            val_models[bb, method] = entry

            # Override shared fixed_id100 qids inside union predictions with standalone fixed_id100 predictions
            u_loc = {r["qid"]: r for r in read_jsonl(pdir / "union_local.jsonl")}
            f_loc_rows = read_jsonl(pdir / "fixed_id100_local.jsonl")
            u_loc.update({r["qid"]: r for r in f_loc_rows})
            u_geq = None
            if (pdir / "union_geq.jsonl").is_file():
                u_geq = {r["qid"]: r for r in read_jsonl(pdir / "union_geq.jsonl")}
                u_geq.update({r["qid"]: r for r in read_jsonl(pdir / "fixed_id100_geq.jsonl")})
            pred_cache[bb, method] = (u_loc, u_geq)

            # Localization is identical across all 17 splits (shared 320 test positives)
            ev = evaluate_qvm2_gmr(f_loc_rows, fixed_labels)["brief"]
            loc_summary[bb, method] = {
                "mAP": float(ev["mAP"]),
                "M.AP": float(ev["Multi.AP"]),
                "Multi.AP": float(ev["Multi.AP"]),
                "Pred%": float(ev["Pred%"]),
            }

    # Evaluate all 17 video-disjoint ID/OOD splits
    per_set_rows: list[dict[str, Any]] = []
    for sname, tier, spath in all_sets:
        labels = read_jsonl(spath)
        for bb in backbones:
            rec: dict[str, Any] = {"set": sname, "tier": tier, "backbone": bb}
            for method, tag in (("baseline", "base"), ("dmma", "dmma"), ("dmma", "unigmr")):
                lmap, gmap = pred_cache[bb, method]
                s1_sub = [lmap[r["qid"]] for r in labels]
                aligned, p_loc, y = aligned_predictions(s1_sub, labels)
                vm = val_models[bb, method]
                if tag == "unigmr":
                    assert gmap is not None
                    s2_sub = [gmap[r["qid"]] for r in labels]
                    _, p_geq, _ = aligned_predictions(s2_sub, labels)
                    x = np.column_stack((logit_feature(p_loc), logit_feature(p_geq)))
                    p = expit(x @ vm["w"][:2] + vm["w"][2])
                    wp = vm["wp_fusion"]
                else:
                    p = p_loc
                    wp = vm["wp_local"]
                loc = localization_scores(aligned, labels)
                op = score(wp, p, y, loc)
                rec[f"{tag}_AUROC"] = round(100.0 * float(roc_auc_score(y, p)), 2)
                rec[f"{tag}_r85_g1"] = round(op["r85_gmiou1"], 2)
                rec[f"{tag}_r90_tnr"] = round(op["r90_tnr"], 2)
                rec[f"{tag}_r90_g1"] = round(op["r90_gmiou1"], 2)
                rec[f"{tag}_ece"] = round(op["raw_ece"], 2)
                rec[f"{tag}_cal_auc"] = round(op["cal_gmiou1_auc"], 2)
            per_set_rows.append(rec)

    # Table 3(a): Per-backbone 17-split mean + 3-backbone macro
    summary_rows: list[dict[str, Any]] = []
    for bb in backbones:
        sub = [r for r in per_set_rows if r["backbone"] == bb]
        for tag, method_name, loc_m in (
            ("base", "Baseline", "baseline"),
            ("dmma", "+ DMMA", "dmma"),
            ("unigmr", "UniGMR", "dmma"),
        ):
            summary_rows.append(
                {
                    "backbone": bb,
                    "display": DISPLAY_SHORT.get(bb, bb),
                    "method": method_name,
                    "mAP": round(loc_summary[bb, loc_m]["mAP"], 2),
                    "M.AP": round(loc_summary[bb, loc_m]["M.AP"], 2),
                    "Multi.AP": round(loc_summary[bb, loc_m]["Multi.AP"], 2),
                    "N_Acc": round(mean(r[f"{tag}_r90_tnr"] for r in sub), 2),
                    "G1": round(mean(r[f"{tag}_r90_g1"] for r in sub), 2),
                    "G_AUC": round(mean(r[f"{tag}_cal_auc"] for r in sub), 2),
                    "AUROC": round(mean(r[f"{tag}_AUROC"] for r in sub), 2),
                    "R85_G1": round(mean(r[f"{tag}_r85_g1"] for r in sub), 2),
                }
            )

    for method_name in ("Baseline", "+ DMMA", "UniGMR"):
        sub = [r for r in summary_rows if r["method"] == method_name]
        summary_rows.append(
            {
                "backbone": "macro",
                "display": f"{len(backbones)}-Backbone Macro",
                "method": method_name,
                "mAP": round(mean(r["mAP"] for r in sub), 2),
                "M.AP": round(mean(r["M.AP"] for r in sub), 2),
                "Multi.AP": round(mean(r["Multi.AP"] for r in sub), 2),
                "N_Acc": round(mean(r["N_Acc"] for r in sub), 2),
                "G1": round(mean(r["G1"] for r in sub), 2),
                "G_AUC": round(mean(r["G_AUC"] for r in sub), 2),
                "AUROC": round(mean(r["AUROC"] for r in sub), 2),
                "R85_G1": round(mean(r["R85_G1"] for r in sub), 2),
            }
        )

    # Table S8: 5-tier 3-backbone macro breakdown + 17-split mean
    tier_rows: list[dict[str, Any]] = []
    tier_specs_with_mean = [
        *[(label, set_ids) for _, label, set_ids in TIER_DEFINITIONS],
        ("17-Split Mean", tuple(sname for sname, _, _ in all_sets)),
    ]
    for tier_label, set_ids in tier_specs_with_mean:
        per_split_macros = []
        for sid in set_ids:
            sub = [r for r in per_set_rows if r["set"] == sid]
            per_split_macros.append(
                {
                    "base_N_Acc": mean(r["base_r90_tnr"] for r in sub),
                    "dmma_N_Acc": mean(r["dmma_r90_tnr"] for r in sub),
                    "unigmr_N_Acc": mean(r["unigmr_r90_tnr"] for r in sub),
                    "base_G1": mean(r["base_r90_g1"] for r in sub),
                    "dmma_G1": mean(r["dmma_r90_g1"] for r in sub),
                    "unigmr_G1": mean(r["unigmr_r90_g1"] for r in sub),
                    "base_G_AUC": mean(r["base_cal_auc"] for r in sub),
                    "dmma_G_AUC": mean(r["dmma_cal_auc"] for r in sub),
                    "unigmr_G_AUC": mean(r["unigmr_cal_auc"] for r in sub),
                }
            )
        base_n = mean(m["base_N_Acc"] for m in per_split_macros)
        unigmr_n = mean(m["unigmr_N_Acc"] for m in per_split_macros)
        base_g1 = mean(m["base_G1"] for m in per_split_macros)
        unigmr_g1 = mean(m["unigmr_G1"] for m in per_split_macros)
        base_auc = mean(m["base_G_AUC"] for m in per_split_macros)
        unigmr_auc = mean(m["unigmr_G_AUC"] for m in per_split_macros)
        tier_rows.append(
            {
                "tier": tier_label,
                "splits": len(set_ids),
                "base_N_Acc": round(base_n, 2),
                "dmma_N_Acc": round(mean(m["dmma_N_Acc"] for m in per_split_macros), 2),
                "N_Acc": round(unigmr_n, 2),
                "d_N_Acc": round(unigmr_n - base_n, 2),
                "base_G1": round(base_g1, 2),
                "dmma_G1": round(mean(m["dmma_G1"] for m in per_split_macros), 2),
                "G1": round(unigmr_g1, 2),
                "d_G1": round(unigmr_g1 - base_g1, 2),
                "base_G_AUC": round(base_auc, 2),
                "dmma_G_AUC": round(mean(m["dmma_G_AUC"] for m in per_split_macros), 2),
                "G_AUC": round(unigmr_auc, 2),
                "d_G_AUC": round(unigmr_auc - base_auc, 2),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "per_split_17.csv", per_set_rows)
    write_csv(out_dir / "table3a_summary.csv", summary_rows)
    write_csv(out_dir / "table_s8_5tier.csv", tier_rows)

    md = [
        "# Table 3(a): Open-Domain Generalization on QV-M^2-GMR (17 Video-Disjoint ID/OOD Splits, %)",
        "",
        "| Model | Method | mAP ↑ | M.AP ↑ | N-Acc ↑ | G@1 (R90) ↑ | G-AUC ↑ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        md.append(
            f"| {r['display']} | {r['method']} | {r['mAP']:.2f} | {r['M.AP']:.2f} | "
            f"{r['N_Acc']:.2f} | {r['G1']:.2f} | {r['G_AUC']:.2f} |"
        )
    md.extend(
        [
            "",
            "# Table S8: 5-Tier Negative-Mix Breakdown (3-Backbone Macro, %)",
            "",
            "| Negative-Mix Tier | N-Acc (Δ) ↑ | G@1 (Δ) ↑ | G-AUC (Δ) ↑ |",
            "|---|---:|---:|---:|",
        ]
    )
    for t in tier_rows:
        md.append(
            f"| {t['tier']} | {t['N_Acc']:.2f} ({t['d_N_Acc']:+.2f}) | "
            f"{t['G1']:.2f} ({t['d_G1']:+.2f}) | {t['G_AUC']:.2f} ({t['d_G_AUC']:+.2f}) |"
        )
    (out_dir / "table3a_s8.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    verification: dict[str, Any] = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}
    if verify:
        lookup3a = {(r["backbone"], r["method"].lower().replace("+ ", "")): r for r in summary_rows}
        for (bb, mkey), ref in PAPER_TABLE3A_REFERENCE.items():
            if (bb, mkey) not in lookup3a:
                continue
            got = lookup3a[(bb, mkey)]
            for k, rv in ref.items():
                gv = got[k]
                diff = round(abs(gv - rv), 4)
                verification["checked"] += 1
                verification["max_diff"] = max(verification["max_diff"], diff)
                if diff > 0.02:
                    verification["passed"] = False
                    verification["mismatches"].append(
                        {"table": "3a", "backbone": bb, "method": mkey, "metric": k, "reproduced": gv, "paper": rv, "diff": diff}
                    )
        lookups8 = {r["tier"]: r for r in tier_rows}
        for tlabel, ref in PAPER_TABLE_S8_REFERENCE.items():
            got = lookups8[tlabel]
            for k, rv in ref.items():
                gv = got[k]
                diff = round(abs(gv - rv), 4)
                verification["checked"] += 1
                verification["max_diff"] = max(verification["max_diff"], diff)
                if diff > 0.02:
                    verification["passed"] = False
                    verification["mismatches"].append(
                        {"table": "S8", "tier": tlabel, "metric": k, "reproduced": gv, "paper": rv, "diff": diff}
                    )
        if verification["checked"] == 0:
            verification["passed"] = False
            verification["mismatches"].append({"error": "zero_cells_checked"})

    result = {
        "table": "Table 3(a) & Table S8 (QV-M^2-GMR, 17 video-disjoint splits across 5 ID/OOD tiers)",
        "fusion_weights": fusion_records,
        "table3a_rows": summary_rows,
        "table_s8_rows": tier_rows,
        "verification": verification,
    }
    dump_json(out_dir / "table3a_s8.json", result)
    print("\n".join(md), flush=True)
    if verify:
        status = "PASS" if verification["passed"] else "FAIL"
        print(
            f"[Table 3(a) & S8 QV-M^2 Verify] {status}: checked {verification['checked']} cells, "
            f"max_diff={verification['max_diff']:.4f}",
            flush=True,
        )
        if not verification["passed"]:
            raise RuntimeError(f"QV-M^2 Table 3(a)/S8 verification failed: {verification['mismatches']}")
    return result


def run_qvm2_eval(
    *,
    checkpoints_dir: str | Path | None = None,
    data_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    backbones: Sequence[str] = QVM2_BACKBONES,
    devices: Sequence[str] = ("cuda:0",),
    jobs_per_device: int = 2,
    skip_existing: bool = False,
    verify: bool = False,
) -> dict[str, Any]:
    """Run full process-isolated QV-M^2-GMR inference and Table 3(a) + Table S8 evaluation."""
    ckpt_root = (Path(checkpoints_dir) if checkpoints_dir is not None else (get_checkpoints_dir() / "qvm2")).expanduser().resolve()
    d_root = (Path(data_root) if data_root is not None else qvm2_data_dir()).expanduser().resolve()
    _validate_eval_data_root(d_root)
    out_dir = ensure_output_dir(output_dir, "qvm2_table3a_s8")

    selected_devices = _normalize_devices(devices)
    jobs = [(bb, method) for bb in backbones for method in QVM2_METHODS]
    assignments: dict[str, list[tuple[str, str]]] = {d: [] for d in selected_devices}
    for idx, job in enumerate(jobs):
        assignments[selected_devices[idx % len(selected_devices)]].append(job)

    env = os.environ.copy()

    def run_sub(device: str, bb: str, method: str) -> None:
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "unigmr.qvm2.evaluate",
            "--worker",
            "--backbone",
            bb,
            "--method",
            method,
            "--checkpoints",
            str(ckpt_root),
            "--data-root",
            str(d_root),
            "--output",
            str(out_dir),
            "--devices",
            device,
        ]
        if skip_existing:
            cmd.append("--skip-existing")
        subprocess.run(cmd, check=True, env=env)

    max_workers = max(1, len(selected_devices) * max(1, jobs_per_device))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        def lane(device: str, lane_jobs: list[tuple[str, str]]) -> None:
            for bb, method in lane_jobs:
                run_sub(device, bb, method)

        futures = [
            pool.submit(lane, device, djobs[slot::jobs_per_device])
            for device, djobs in assignments.items()
            for slot in range(min(len(djobs), jobs_per_device))
        ]
        for fut in futures:
            fut.result()

    return score_qvm2_17splits(d_root, out_dir, backbones=backbones, verify=verify)


# ---------------------------------------------------------------------------
# Single-Split & Rotation Evaluation Helpers (for custom retrained workspaces)
# ---------------------------------------------------------------------------
def _load_stage_pair(exp_root: Path, labels: list[dict], backbone: str, method: str, split_file: str):
    s1_rows = read_jsonl(exp_root / "runs" / "stage1" / backbone / method / split_file)
    s2_rows = read_jsonl(exp_root / "runs" / "stage2" / backbone / method / split_file)
    left, p_local, y = aligned_predictions(s1_rows, labels)
    right, p_geq, _ = aligned_predictions(s2_rows, labels)
    if any(a["pred_relevant_windows"] != b["pred_relevant_windows"] for a, b in zip(left, right)):
        raise ValueError(f"Localization differs between Stage-1 and Stage-2 for {backbone}/{method}/{split_file}")
    feats = np.column_stack((logit_feature(p_local), logit_feature(p_geq)))
    return left, p_local, p_geq, feats, y


def _eval_variant(val_p, val_y, test_aligned, test_p, test_y, test_loc, test_labels) -> dict[str, float]:
    wp = fit(val_p, val_y)
    op = score(wp, test_p, test_y, test_loc)
    auroc = 100.0 * float(roc_auc_score(test_y, test_p))
    loc_summary = evaluate_qvm2_gmr(test_aligned, test_labels)["brief"]
    return {
        "mAP": loc_summary["mAP"],
        "mR+@3": loc_summary["mR+@3"],
        "Multi.AP": loc_summary["Multi.AP"],
        "Single.AP": loc_summary["Single.AP"],
        "Pred%": loc_summary["Pred%"],
        "AUROC": round(auroc, 2),
        "r85_gmiou1": round(op["r85_gmiou1"], 2),
        "r85_tnr": round(op["r85_tnr"], 2),
        "r85_tpr": round(op["r85_tpr"], 2),
        "r90_gmiou1": round(op["r90_gmiou1"], 2),
        "r90_tnr": round(op["r90_tnr"], 2),
        "r90_tpr": round(op["r90_tpr"], 2),
        "raw_ece": round(op["raw_ece"], 2),
        "cal_ece": round(op["cal_ece"], 2),
        "cal_gmiou1_auc": round(op["cal_gmiou1_auc"], 2),
        "raw_gmiou1_auc": round(op["raw_gmiou1_auc"], 2),
        "oracle_gmiou1": round(op["oracle_gmiou1"], 2),
    }


def evaluate_trained_runs(exp_root: str | Path, group: str = "original") -> dict[str, Any]:
    """Summarize retrained Stage-1 + Stage-2 runs inside a QV-M^2-GMR experiment workspace."""
    root = Path(exp_root).expanduser().resolve()
    backbones = QVM2_BACKBONE_GROUPS[group]
    n_bb = len(backbones)
    suffix = "" if group == "original" else f"_{n_bb}backbones"
    val_labels = read_jsonl(root / "data/annotations/val.jsonl")
    test_labels = read_jsonl(root / "data/annotations/test.jsonl")

    all_rows: list[dict[str, Any]] = []
    fusion_weights: list[dict[str, Any]] = []
    for bb in backbones:
        for method in QVM2_METHODS:
            first = root / "runs/stage1" / bb / method
            second = root / "runs/stage2" / bb / method
            s1 = read_json(first / "complete.json")
            s2 = read_json(second / "complete.json")
            if s1.get("status") != "complete" or s2.get("status") != "complete":
                raise ValueError(f"Incomplete checkpoints for {bb}/{method}")
            if (
                s2.get("exact_localization_parity") is not True
                or s1.get("best_sha256") != s2.get("s1_best_sha256")
                or s1.get("best_sha256") != sha256(first / "best.pt")
                or s2.get("best_sha256") != sha256(second / "best.pt")
            ):
                raise ValueError(f"Mismatched checkpoints for {bb}/{method}")

        _, val_b_loc, val_b_geq, val_b_x, val_y = _load_stage_pair(root, val_labels, bb, "baseline", "best_val_predictions.jsonl")
        te_b_rows, te_b_loc, te_b_geq, te_b_x, te_y = _load_stage_pair(root, test_labels, bb, "baseline", "test_predictions.jsonl")
        loc_b = localization_scores(te_b_rows, test_labels)

        _, val_d_loc, val_d_geq, val_d_x, _ = _load_stage_pair(root, val_labels, bb, "dmma", "best_val_predictions.jsonl")
        te_d_rows, te_d_loc, te_d_geq, te_d_x, _ = _load_stage_pair(root, test_labels, bb, "dmma", "test_predictions.jsonl")
        loc_d = localization_scores(te_d_rows, test_labels)

        w_base = bounded_fit(val_b_x, val_y, c=FUSION_C)
        val_b_fus = expit(val_b_x @ w_base[:2] + w_base[2])
        te_b_fus = expit(te_b_x @ w_base[:2] + w_base[2])

        w_dmma = bounded_fit(val_d_x, val_y, c=FUSION_C)
        val_d_fus = expit(val_d_x @ w_dmma[:2] + w_dmma[2])
        te_d_fus = expit(te_d_x @ w_dmma[:2] + w_dmma[2])

        fusion_weights.append(
            {
                "backbone": bb,
                "base_w_local": round(float(w_base[0]), 4),
                "base_w_geq": round(float(w_base[1]), 4),
                "base_intercept": round(float(w_base[2]), 4),
                "dmma_w_local": round(float(w_dmma[0]), 4),
                "dmma_w_geq": round(float(w_dmma[1]), 4),
                "dmma_intercept": round(float(w_dmma[2]), 4),
            }
        )

        variants = [
            ("Baseline", val_b_loc, te_b_rows, te_b_loc, loc_b),
            ("Baseline + GEQ (Replace)", val_b_geq, te_b_rows, te_b_geq, loc_b),
            ("Baseline + GEQ (Fusion)", val_b_fus, te_b_rows, te_b_fus, loc_b),
            ("+ DMMA", val_d_loc, te_d_rows, te_d_loc, loc_d),
            ("+ DMMA + GEQ (Replace)", val_d_geq, te_d_rows, te_d_geq, loc_d),
            ("UniGMR", val_d_fus, te_d_rows, te_d_fus, loc_d),
        ]
        for method_label, vp, trows, tp, tloc in variants:
            metrics = _eval_variant(vp, val_y, trows, tp, te_y, tloc, test_labels)
            all_rows.append({"backbone": bb, "method": method_label, **metrics})

    methods_order = [
        "Baseline",
        "Baseline + GEQ (Replace)",
        "Baseline + GEQ (Fusion)",
        "+ DMMA",
        "+ DMMA + GEQ (Replace)",
        "UniGMR",
    ]
    metric_keys = [k for k in all_rows[0] if k not in ("backbone", "method")]
    macro_rows = [
        {
            "backbone": f"{n_bb}-Backbone Macro",
            "method": m,
            **{k: round(mean(r[k] for r in all_rows if r["method"] == m), 2) for k in metric_keys},
        }
        for m in methods_order
    ]

    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    combined = all_rows + macro_rows
    write_csv(out_dir / f"summary_qvm2_gmr{suffix}.csv", combined)
    payload = {"rows": combined, "fusion_weights": fusion_weights}
    dump_json(out_dir / f"full_results{suffix}.json", payload)
    return payload


def evaluate_rotations(
    work_root: str | Path,
    backbone: str,
    *,
    rotation_root: str | Path | None = None,
    output: str | Path | None = None,
    device: str = "cpu",
    stage1_only: bool = False,
) -> dict[str, Any]:
    """Evaluate a trained QV-M^2-GMR backbone on the fixed ID test and 20 rotation splits."""
    root = Path(work_root).expanduser().resolve()
    rot_root = Path(rotation_root).expanduser().resolve() if rotation_root is not None else (root / "rotation20")
    out_dir = Path(output).expanduser().resolve() if output is not None else (rot_root / "results" / backbone)
    out_dir.mkdir(parents=True, exist_ok=True)

    val = read_jsonl(root / "data/annotations/val.jsonl")
    fixed = read_jsonl(root / "data/annotations/test.jsonl")
    union = read_jsonl(rot_root / "union.jsonl")
    manifest = read_json(rot_root / "manifest.json")
    union_index = {r["qid"]: r for r in union}
    if len(union_index) != len(union) or len(union_index) != manifest["unique"]:
        raise ValueError("Union JSONL contains duplicate or missing qids")

    rotations = []
    for spec_item in manifest["sets"]:
        path = rot_root / spec_item["file"]
        rows = read_jsonl(path)
        if sha256(path) != spec_item["sha256"] or any(union_index.get(r["qid"]) != r for r in rows):
            raise ValueError(f"Rotation data does not match manifest or union: {path}")
        rotations.append((spec_item, rows))

    expected_comp = [c for c in COMPOSITIONS for _ in range(ROTATIONS_PER_COMPOSITION)]
    if [item["id"] for item, _ in rotations] != expected_comp:
        raise ValueError("Expected 20 manifest entries in the published ID/OOD composition order")

    paired: dict[str, list[dict]] = {}
    geq_metrics: list[dict[str, Any]] = []
    input_hashes: dict[str, dict[str, str]] = {}

    for method in QVM2_METHODS:
        s1_dir = root / "runs/stage1" / backbone / method
        s1_meta = read_json(s1_dir / "complete.json")
        s1_ckpt = s1_dir / "best.pt"
        if s1_meta["status"] != "complete" or s1_meta["best_sha256"] != sha256(s1_ckpt):
            raise ValueError(f"Stage-1 checkpoint mismatch: {s1_ckpt}")
        input_hashes[method] = {"stage1": s1_meta["best_sha256"]}

        saved = ck.load(s1_ckpt, stage="gmr")
        cfg = copy.deepcopy(saved["config"])
        cfg["data"]["splits"]["test_standard"] = str(rot_root / "union.jsonl")
        cfg["data"]["features"]["standard"] = str(rot_root / "features")
        spec = get_spec(backbone)
        ds = QVM2GMRDataset(cfg, "test_standard", spec)
        base, _ = build_qvm2_backbone(cfg, device)
        base.load_state_dict(saved["model"], strict=True)
        local_rows = predict_continuous(base, ds, cfg, device)
        aligned_predictions(local_rows, union)
        dump_jsonl(out_dir / f"{method}_predictions.jsonl", local_rows)
        local_by_id = {r["qid"]: r for r in local_rows}
        paired[method] = [evaluate_qvm2_gmr([local_by_id[r["qid"]] for r in rows], rows)["brief"] for _, rows in rotations]
        if stage1_only:
            continue

        s2_dir = root / "runs/stage2" / backbone / method
        s2_meta = read_json(s2_dir / "complete.json")
        s2_ckpt = s2_dir / "best.pt"
        if s2_meta["status"] != "complete" or s2_meta["best_sha256"] != sha256(s2_ckpt):
            raise ValueError(f"Stage-2 checkpoint mismatch: {s2_ckpt}")
        head = ck.load(s2_ckpt, stage=f"frozen_{method}_geq")
        if not s2_meta["exact_localization_parity"] or s2_meta["s1_best_sha256"] != s1_meta["best_sha256"] or head["s1_best_sha256"] != s1_meta["best_sha256"]:
            raise ValueError("GEQ head requires exact frozen Stage-1 checkpoint")
        input_hashes[method]["stage2"] = s2_meta["best_sha256"]

        model = FrozenGEQ(base, spec).to(device)
        try:
            model.geq.load_state_dict(head["geq"], strict=True)
            raw_geq = predict_continuous(model, ds, cfg, device)
            aligned_geq, _, _ = aligned_predictions(raw_geq, union)
            geq_rows = [{**local_by_id[r["qid"]], "pred_exist_score": r["pred_exist_score"]} for r in aligned_geq]
            dump_jsonl(out_dir / f"{method}_geq_predictions.jsonl", geq_rows)
            geq_by_id = {r["qid"]: r for r in geq_rows}
        finally:
            model.close()

        _, val_loc, val_geq, val_feats, val_truth = _load_stage_pair(root, val, backbone, method, "best_val_predictions.jsonl")
        weights = bounded_fit(val_feats, val_truth, c=FUSION_C)
        points = tuple(fit(p, val_truth) for p in (val_loc, val_geq, expit(val_feats @ weights[:2] + weights[2])))
        dump_json(
            out_dir / f"{method}_validation_parameters.json",
            {"weights": weights.tolist(), "working_points": dict(zip(("local", "geq", "fusion"), (pt.record() for pt in points)))},
        )

        fixed_local = read_jsonl(s1_dir / "test_predictions.jsonl")
        fixed_geq = read_jsonl(s2_dir / "test_predictions.jsonl")
        for sname, labels, loc_in, geq_in in [
            ("fixed", fixed, fixed_local, fixed_geq),
            *[(Path(info["file"]).stem, labels, [local_by_id[r["qid"]] for r in labels], [geq_by_id[r["qid"]] for r in labels]) for info, labels in rotations],
        ]:
            al, lp, tr = aligned_predictions(loc_in, labels)
            _, gp, _ = aligned_predictions(geq_in, labels)
            loc_arr = localization_scores(al, labels)
            feats = np.column_stack((logit_feature(lp), logit_feature(gp)))
            fp = expit(feats @ weights[:2] + weights[2])
            row: dict[str, Any] = {"backbone": backbone, "method": method, "split": sname}
            for tag, prob, wp in zip(("local", "geq", "fusion"), (lp, gp, fp), points):
                sc = score(wp, prob, tr, loc_arr)
                for key in ("r85_gmiou1", "r85_tpr", "r85_tnr", "r90_gmiou1", "r90_tnr", "raw_ece", "cal_gmiou1_auc"):
                    row[f"{tag}_{key}"] = sc[key]
                row[f"{tag}_AUROC"] = 100.0 * float(roc_auc_score(tr, prob))
            geq_metrics.append(row)

    pair_rows = []
    for i, (item, _) in enumerate(rotations):
        base_b, dmma_b = paired["baseline"][i], paired["dmma"][i]
        for metric, val_b in base_b.items():
            if isinstance(val_b, (int, float)) and not metric.startswith("n_"):
                other = dmma_b[metric]
                pair_rows.append({"file": item["file"], "id": item["id"], "ood": item["ood"], "metric": metric, "baseline": val_b, "dmma": other, "delta": round(other - val_b, 5)})
    write_csv(out_dir / "paired.csv", pair_rows)
    if geq_metrics:
        write_csv(out_dir / "geq.csv", geq_metrics)
    summary = {"backbone": backbone, "checkpoints": input_hashes, "rotations": len(rotations), "stage1_only": stage1_only}
    dump_json(out_dir / "evaluation_inputs.json", summary)
    return summary


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=None, help="QV-M^2 checkpoints root (default: checkpoints/qvm2)")
    parser.add_argument("--data-root", type=Path, default=None, help="QV-M^2 data root (default: data/qvm2_gmr)")
    parser.add_argument("--output", type=Path, default=None, help="Output directory (default: runs/qvm2_table3a_s8)")
    parser.add_argument("--backbones", nargs="+", choices=QVM2_BACKBONES, default=list(QVM2_BACKBONES))
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--jobs-per-device", type=int, default=2)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--verify", action="store_true", help="Verify all Table 3(a) & Table S8 cells")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--backbone", choices=QVM2_BACKBONES, help=argparse.SUPPRESS)
    parser.add_argument("--method", choices=QVM2_METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.worker:
        if not args.backbone or not args.method:
            parser.error("--worker requires --backbone and --method")
        ckpt_root = (args.checkpoints or (get_checkpoints_dir() / "qvm2")).expanduser().resolve()
        d_root = (args.data_root or qvm2_data_dir()).expanduser().resolve()
        out_dir = ensure_output_dir(args.output, "qvm2_table3a_s8")
        infer_worker(args.backbone, args.method, ckpt_root, d_root, out_dir, _normalize_devices(args.devices)[0], skip_existing=args.skip_existing)
        return

    run_qvm2_eval(
        checkpoints_dir=args.checkpoints,
        data_root=args.data_root,
        output_dir=args.output,
        backbones=tuple(args.backbones),
        devices=_normalize_devices(args.devices),
        jobs_per_device=args.jobs_per_device,
        skip_existing=args.skip_existing,
        verify=args.verify,
    )


if __name__ == "__main__":
    main()
