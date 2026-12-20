#!/usr/bin/env python3
"""Reproduce Supplement Table S5 (Video MLLMs), Table S6 (Latency), and Table S7 (Query-Style).

Parts (`--part`):
  - `s5`:  Video MLLMs vs representative UniGMR backbones (UVCOM, AMR, BAM) on Soccer-GMR Standard.
  - `s6`:  Single-GPU 3-stage latency & parameter breakdown (M-DETR, CG, Sim, BAM) on Full-Decodable.
  - `s7`:  9-Backbone zero-shot query-style robustness on Standard (Original, Question, Noun Phrase, Keyword, Verbose).
  - `all`: Runs all three parts.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path
from statistics import mean
import sys

from sklearn.metrics import roc_auc_score

from unigmr.evaluation.inference import multitarget_scores, normalize_devices, run_isolated_inference
from unigmr.evaluation.latency import LATENCY_BACKBONES, profile_latency_table
from unigmr.evaluation.official.metrics import compute_mAP
from unigmr.evaluation.operating_points import (
    aligned_predictions,
    fit as fit_operating_points,
    localization_scores,
    score as score_operating_points,
)
from unigmr.io import dump_json, read_csv, read_jsonl, write_csv
from unigmr.mllm import evaluate_archived_mllms
from unigmr.modules.fusion import FUSION_C, apply_fusion, fit_nonnegative_fusion
from unigmr.paths import (
    BACKBONES,
    QUERY_STYLES,
    RESULTS_DIR,
    ensure_output_dir,
    label_path,
)

TABLE_S5_DETRS: tuple[tuple[str, str], ...] = (
    ("uvcom", "UVCOM+UniGMR"),
    ("amr", "AMR+UniGMR"),
    ("bam_detr", "BAM+UniGMR"),
)

STYLE_META: dict[str, tuple[str, str]] = {
    "test_standard": ("Original", "~7"),
    "question": ("Question", "~9"),
    "noun_phrase": ("Noun Phrase", "~8"),
    "keyword": ("Keyword", "~3"),
    "verbose": ("Verbose", "~28"),
}


def _find_pred_dir(out_root: Path, main_preds: Path | None, task: str, bb: str, required_split: str) -> Path | None:
    need_geq = task in ("dmma_pair", "base_pair")
    for root in (main_preds, out_root):
        if root is None:
            continue
        cand = root / "preds" / task / bb
        req_files = [f"{required_split}_local.jsonl", "val_local.jsonl"]
        if need_geq:
            req_files.extend([f"{required_split}_geq.jsonl", "val_geq.jsonl"])
        if all((cand / fname).is_file() and (cand / fname).stat().st_size > 0 for fname in req_files):
            return cand
    return None


def _s7_required_files(task: str, split: str) -> tuple[str, ...]:
    if split == "val":
        return ("val_local.jsonl", "val_geq.jsonl") if task == "dmma_pair" else ("val_local.jsonl",)
    if task == "dmma_pair":
        return (f"{split}_local.jsonl", f"{split}_native.jsonl", f"{split}_geq.jsonl")
    return (f"{split}_local.jsonl", f"{split}_native.jsonl")


def _has_valid_split_cache(pred_dir: Path, task: str, split: str, expected_count: int) -> bool:
    for fname in _s7_required_files(task, split):
        fpath = pred_dir / fname
        if not fpath.is_file() or fpath.stat().st_size == 0:
            return False
        try:
            if len(read_jsonl(fpath)) != expected_count:
                return False
        except Exception:
            return False
    return True


def _resolve_s7_split_dir(
    out_root: Path,
    main_preds: Path | None,
    task: str,
    bb: str,
    split: str,
    expected_count: int,
    *,
    allow_out_root: bool = True,
) -> Path | None:
    roots = (main_preds, out_root) if allow_out_root else (main_preds,)
    for root in roots:
        if root is None:
            continue
        cand = root / "preds" / task / bb
        if _has_valid_split_cache(cand, task, split, expected_count):
            return cand
    return None


def run_part_s5(
    out_root: Path,
    main_preds: Path | None,
    devices: list[str],
    jobs_per_device: int,
    skip_existing: bool,
    verify: bool,
) -> dict:
    print("[table_s5] Evaluating archived Video MLLM predictions on Standard...", flush=True)
    mllm_res = evaluate_archived_mllms(
        models="all",
        splits=("standard",),
        output_dir=out_root / "mllm",
        verify=verify,
    )

    # Ensure UVCOM, AMR, BAM UniGMR Standard predictions are available
    missing_tasks: list[tuple[str, str]] = []
    for bb, _ in TABLE_S5_DETRS:
        if _find_pred_dir(out_root, main_preds, "dmma_pair", bb, "test_standard") is None:
            missing_tasks.append(("dmma_pair", bb))
    if missing_tasks:
        run_isolated_inference(
            tasks=missing_tasks,
            output_root=out_root,
            devices=devices,
            jobs_per_device=jobs_per_device,
            skip_existing=skip_existing,
            splits=("val", "test_standard"),
        )

    truth_val = read_jsonl(label_path("val"))
    truth_std = read_jsonl(label_path("test_standard"))
    rows = [
        {
            "group": "Video MLLM",
            "method": r["method"],
            "AUROC": round(float(r["AUROC"]), 2),
            "mAP": round(float(r["mAP"]), 2),
            "source": r["source"],
        }
        for r in mllm_res["table_s5_standard"]
    ]

    for bb, disp in TABLE_S5_DETRS:
        ddir = _find_pred_dir(out_root, main_preds, "dmma_pair", bb, "test_standard")
        assert ddir is not None
        _, vd_l, vy = aligned_predictions(read_jsonl(ddir / "val_local.jsonl"), truth_val)
        _, vd_g, _ = aligned_predictions(read_jsonl(ddir / "val_geq.jsonl"), truth_val)
        w = fit_nonnegative_fusion(vd_l, vd_g, vy, c=FUSION_C)

        ad, pd_l, y = aligned_predictions(read_jsonl(ddir / "test_standard_local.jsonl"), truth_std)
        _, pd_g, _ = aligned_predictions(read_jsonl(ddir / "test_standard_geq.jsonl"), truth_std)
        pd_f = apply_fusion(pd_l, pd_g, w)
        auroc = 100.0 * float(roc_auc_score(y, pd_f))
        m_ap = float(compute_mAP(ad, truth_std, num_workers=1)["mAP"])
        rows.append(
            {
                "group": "DETR + UniGMR",
                "method": disp,
                "AUROC": round(auroc, 2),
                "mAP": round(m_ap, 2),
                "source": "live_checkpoint_eval",
            }
        )

    write_csv(out_root / "table_s5_video_mllm.csv", rows)
    verification = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}
    if verify:
        ref = {r["method"]: r for r in read_csv(RESULTS_DIR / "table_s5_video_mllm.csv")}
        for r in rows:
            if r["method"] not in ref:
                verification["passed"] = False
                verification["mismatches"].append({"row": r["method"], "error": "missing_in_ref"})
                continue
            for col in ("AUROC", "mAP"):
                rv = float(ref[r["method"]][col])
                diff = round(abs(float(r[col]) - rv), 4)
                verification["checked"] += 1
                verification["max_diff"] = max(verification["max_diff"], diff)
                if diff > 0.03:
                    verification["passed"] = False
                    verification["mismatches"].append({"row": r["method"], "col": col, "got": r[col], "ref": rv, "diff": diff})
        if verification["checked"] == 0:
            verification["passed"] = False
            verification["mismatches"].append({"error": "zero_cells_checked"})
        print(
            f"[Table S5 Verify] {'PASS' if verification['passed'] else 'FAIL'}: "
            f"{verification['checked']} cells, max_diff={verification['max_diff']:.4f}",
            flush=True,
        )
    return {"rows": rows, "verification": verification}


def run_part_s6(out_root: Path, device: str, queries: int, warmup: int, verify: bool = False) -> dict:
    print(f"[table_s6] Profiling 3-stage latency & parameters on {device}...", flush=True)
    res = profile_latency_table(
        backbones=LATENCY_BACKBONES,
        device=device,
        output_dir=out_root / "latency",
        n_queries=queries,
        warmup=warmup,
    )
    verification: dict = {"checked": 0, "passed": True, "max_param_diff": 0.0, "mismatches": []}
    if verify:
        ref = {r["backbone"]: r for r in read_csv(RESULTS_DIR / "table_s6_latency.csv")}
        got_by_bb = {r["backbone"]: r for r in res["summary"]}
        for bb in LATENCY_BACKBONES:
            if bb not in got_by_bb:
                verification["passed"] = False
                verification["mismatches"].append({"backbone": bb, "error": "missing_in_output"})
                continue
            if bb not in ref:
                verification["passed"] = False
                verification["mismatches"].append({"backbone": bb, "error": "missing_in_ref"})
                continue
            row = got_by_bb[bb]
            ref_row = ref[bb]
            for col in ("base_params_M", "dmma_delta_params_M", "geq_delta_params_M"):
                got_v = float(row[col])
                ref_v = float(ref_row[col])
                diff = round(abs(got_v - ref_v), 4)
                verification["checked"] += 1
                verification["max_param_diff"] = max(verification["max_param_diff"], diff)
                if not math.isfinite(got_v) or diff > 0.005:
                    verification["passed"] = False
                    verification["mismatches"].append(
                        {"backbone": bb, "col": col, "got": row[col], "ref": ref_row[col], "diff": diff}
                    )
            base_ms = float(row["base_ms"])
            dmma_ms = float(row["dmma_ms"])
            unigmr_ms = float(row["unigmr_ms"])
            for col, val in (("base_ms", base_ms), ("dmma_ms", dmma_ms), ("unigmr_ms", unigmr_ms)):
                verification["checked"] += 1
                if not math.isfinite(val) or val <= 0.0:
                    verification["passed"] = False
                    verification["mismatches"].append({"backbone": bb, "col": col, "got": val, "error": "non_positive_or_non_finite"})
            verification["checked"] += 1
            if not (base_ms < unigmr_ms):
                verification["passed"] = False
                verification["mismatches"].append(
                    {"backbone": bb, "check": "base_ms < unigmr_ms", "base_ms": base_ms, "unigmr_ms": unigmr_ms}
                )
        if verification["checked"] == 0:
            verification["passed"] = False
            verification["mismatches"].append({"error": "zero_checks_executed"})
        print(
            f"[Table S6 Verify] {'PASS' if verification['passed'] else 'FAIL'}: "
            f"{verification['checked']} checks, max_param_diff={verification['max_param_diff']:.4f}",
            flush=True,
        )
    res["verification"] = verification
    return res


def run_part_s7(
    out_root: Path,
    main_preds: Path | None,
    devices: list[str],
    jobs_per_device: int,
    skip_existing: bool,
    verify: bool,
) -> dict:
    eval_splits = ("val", "test_standard", *QUERY_STYLES)
    truth = {sp: read_jsonl(label_path(sp)) for sp in eval_splits}
    expected_counts = {sp: len(rows) for sp, rows in truth.items()}

    all_tasks = [("base_pair", bb) for bb in BACKBONES] + [("dmma_pair", bb) for bb in BACKBONES]
    tasks_by_missing: dict[tuple[str, ...], list[tuple[str, str]]] = defaultdict(list)
    reused_from_main = 0
    reused_from_out = 0

    for task, bb in all_tasks:
        missing: list[str] = []
        for sp in eval_splits:
            if main_preds is not None and _has_valid_split_cache(
                main_preds / "preds" / task / bb, task, sp, expected_counts[sp]
            ):
                reused_from_main += 1
            elif skip_existing and _has_valid_split_cache(
                out_root / "preds" / task / bb, task, sp, expected_counts[sp]
            ):
                reused_from_out += 1
            else:
                missing.append(sp)
        if missing:
            tasks_by_missing[tuple(missing)].append((task, bb))

    if reused_from_main or reused_from_out:
        print(
            f"[table_s7] Reused {reused_from_main} cached split predictions from main_preds "
            f"and {reused_from_out} from output dir.",
            flush=True,
        )
    if not tasks_by_missing:
        print("[table_s7] All split predictions already cached; skipping GPU inference.", flush=True)
    else:
        for split_group, group_tasks in tasks_by_missing.items():
            print(
                f"[table_s7] Running {len(group_tasks)} process-isolated GPU jobs on {devices} "
                f"for splits={list(split_group)}...",
                flush=True,
            )
            run_isolated_inference(
                tasks=group_tasks,
                output_root=out_root,
                devices=devices,
                jobs_per_device=jobs_per_device,
                skip_existing=skip_existing,
                splits=split_group,
            )

    per_bb: dict[tuple[str, str, str], dict[str, float]] = {}

    for bb in BACKBONES:
        bval_dir = _resolve_s7_split_dir(out_root, main_preds, "base_pair", bb, "val", expected_counts["val"])
        dval_dir = _resolve_s7_split_dir(out_root, main_preds, "dmma_pair", bb, "val", expected_counts["val"])
        if bval_dir is None or dval_dir is None:
            raise FileNotFoundError(f"Missing valid val predictions for {bb} in {out_root} / {main_preds}")
        _, vb_l, vy = aligned_predictions(read_jsonl(bval_dir / "val_local.jsonl"), truth["val"])
        _, vd_l, _ = aligned_predictions(read_jsonl(dval_dir / "val_local.jsonl"), truth["val"])
        _, vd_g, _ = aligned_predictions(read_jsonl(dval_dir / "val_geq.jsonl"), truth["val"])
        w = fit_nonnegative_fusion(vd_l, vd_g, vy, c=FUSION_C)
        vd_f = apply_fusion(vd_l, vd_g, w)
        wp_base = fit_operating_points(vb_l, vy)
        wp_uni = fit_operating_points(vd_f, vy)

        for sp in ("test_standard", *QUERY_STYLES):
            lbl = truth[sp]
            bdir = _resolve_s7_split_dir(out_root, main_preds, "base_pair", bb, sp, expected_counts[sp])
            ddir = _resolve_s7_split_dir(out_root, main_preds, "dmma_pair", bb, sp, expected_counts[sp])
            if bdir is None or ddir is None:
                raise FileNotFoundError(f"Missing valid {sp} predictions for {bb} in {out_root} / {main_preds}")
            ab, pb_l, y = aligned_predictions(read_jsonl(bdir / f"{sp}_local.jsonl"), lbl)
            b_nat = read_jsonl(bdir / f"{sp}_native.jsonl")
            ad, pd_l, _ = aligned_predictions(read_jsonl(ddir / f"{sp}_local.jsonl"), lbl)
            _, pd_g, _ = aligned_predictions(read_jsonl(ddir / f"{sp}_geq.jsonl"), lbl)
            d_nat = read_jsonl(ddir / f"{sp}_native.jsonl")
            pd_f = apply_fusion(pd_l, pd_g, w)

            op_b = score_operating_points(wp_base, pb_l, y, localization_scores(ab, lbl))
            op_u = score_operating_points(wp_uni, pd_f, y, localization_scores(ad, lbl))
            per_bb[(bb, "Baseline", sp)] = {
                "mAP": float(compute_mAP(ab, lbl, num_workers=1)["mAP"]),
                "M_AP": float(multitarget_scores(b_nat, lbl)["Multi.AP"]),
                "N_Acc": op_b["r85_tnr"],
                "G1": op_b["r85_gmiou1"],
                "G_AUC": op_b["cal_gmiou1_auc"],
            }
            per_bb[(bb, "UniGMR", sp)] = {
                "mAP": float(compute_mAP(ad, lbl, num_workers=1)["mAP"]),
                "M_AP": float(multitarget_scores(d_nat, lbl)["Multi.AP"]),
                "N_Acc": op_u["r85_tnr"],
                "G1": op_u["r85_gmiou1"],
                "G_AUC": op_u["cal_gmiou1_auc"],
            }

    rows = []
    for sp in ("test_standard", *QUERY_STYLES):
        style_name, avg_words = STYLE_META[sp]
        b_list = [per_bb[(bb, "Baseline", sp)] for bb in BACKBONES]
        u_list = [per_bb[(bb, "UniGMR", sp)] for bb in BACKBONES]
        b_avg = {k: round(mean(x[k] for x in b_list), 2) for k in ("mAP", "M_AP", "N_Acc", "G1", "G_AUC")}
        u_avg = {k: round(mean(x[k] for x in u_list), 2) for k in ("mAP", "M_AP", "N_Acc", "G1", "G_AUC")}
        rows.append(
            {
                "split": sp,
                "style": style_name,
                "avg_words": avg_words,
                "base_mAP": b_avg["mAP"],
                "base_M_AP": b_avg["M_AP"],
                "base_N_Acc": b_avg["N_Acc"],
                "base_G1": b_avg["G1"],
                "base_G_AUC": b_avg["G_AUC"],
                "unigmr_mAP": u_avg["mAP"],
                "unigmr_M_AP": u_avg["M_AP"],
                "unigmr_N_Acc": u_avg["N_Acc"],
                "unigmr_G1": u_avg["G1"],
                "unigmr_G_AUC": u_avg["G_AUC"],
                "d_mAP": f"{u_avg['mAP'] - b_avg['mAP']:+.2f}",
                "d_M_AP": f"{u_avg['M_AP'] - b_avg['M_AP']:+.2f}",
                "d_N_Acc": f"{u_avg['N_Acc'] - b_avg['N_Acc']:+.2f}",
                "d_G1": f"{u_avg['G1'] - b_avg['G1']:+.2f}",
                "d_G_AUC": f"{u_avg['G_AUC'] - b_avg['G_AUC']:+.2f}",
            }
        )

    write_csv(out_root / "table_s7_query_style_9bb.csv", rows)
    verification = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}
    if verify:
        ref = {r["split"]: r for r in read_csv(RESULTS_DIR / "table_s7_query_style_9bb.csv")}
        for r in rows:
            if r["split"] not in ref:
                verification["passed"] = False
                verification["mismatches"].append({"row": r["split"], "error": "missing_in_ref"})
                continue
            for col in ("unigmr_mAP", "unigmr_M_AP", "unigmr_N_Acc", "unigmr_G1", "unigmr_G_AUC"):
                rv = float(ref[r["split"]][col])
                diff = round(abs(float(r[col]) - rv), 4)
                verification["checked"] += 1
                verification["max_diff"] = max(verification["max_diff"], diff)
                if diff > 0.03:
                    verification["passed"] = False
                    verification["mismatches"].append({"row": r["split"], "col": col, "got": r[col], "ref": rv, "diff": diff})
        if verification["checked"] == 0:
            verification["passed"] = False
            verification["mismatches"].append({"error": "zero_cells_checked"})
        print(
            f"[Table S7 Verify] {'PASS' if verification['passed'] else 'FAIL'}: "
            f"{verification['checked']} cells, max_diff={verification['max_diff']:.4f}",
            flush=True,
        )
    return {"rows": rows, "verification": verification}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("all", "s5", "s6", "s7"), default="all")
    parser.add_argument("--main-preds", type=Path, default=None, help="Optional output dir from run_table1_main.py")
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument(
        "--jobs-per-device",
        type=int,
        default=4,
        help="Concurrent process-isolated inference jobs per GPU (default: 4)",
    )
    parser.add_argument("--latency-queries", type=int, default=120)
    parser.add_argument("--latency-warmup", type=int, default=20)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    devices = normalize_devices(args.devices)
    out_root = ensure_output_dir(args.output, "supp_benchmarks")
    all_passed = True
    report = {}

    if args.part in ("all", "s5"):
        r5 = run_part_s5(out_root, args.main_preds, devices, args.jobs_per_device, args.skip_existing, args.verify)
        report["table_s5"] = r5["verification"]
        all_passed = all_passed and r5["verification"]["passed"]
    if args.part in ("all", "s6"):
        r6 = run_part_s6(out_root, devices[0], args.latency_queries, args.latency_warmup, verify=args.verify)
        report["table_s6"] = {
            **r6["verification"],
            "rows": len(r6["summary"]),
            "output_dir": r6["output_dir"],
        }
        all_passed = all_passed and r6["verification"]["passed"]
    if args.part in ("all", "s7"):
        r7 = run_part_s7(out_root, args.main_preds, devices, args.jobs_per_device, args.skip_existing, args.verify)
        report["table_s7"] = r7["verification"]
        all_passed = all_passed and r7["verification"]["passed"]

    dump_json(out_root / "supp_benchmarks_verification.json", report)
    if args.verify and not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
