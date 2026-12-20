#!/usr/bin/env python3
"""Reproduce Supplement Table S3(a)/(b) & Fig. 3(a) and Table S4 & Fig. 3(b).

Parts (`--part`):
  - `s3a`: 9-BB active-slot 3-way decomposition (`Act. Slots`, `SlotPrec%`, `SameDup%`,
           `BgMiss%`), `-SA+QD`, `-SA+QD + NMS@0.7`, and Stage-1 Oracle No-Dup / No-Bg.
  - `s3b`: 3-BB (`moment_detr`, `qd_detr`, `bam_detr`) DMMA probing attention `FG-Top1%` / `FG-Act%`.
  - `s4`:  9-BB macro Stage-2 GEQ, local-global fusion, and Joint FT ablation (`N-Acc`, `G@1`, `G-AUC`).
  - `all`: Runs all three parts.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean
import sys

from unigmr.evaluation.diagnostics import (
    apply_temporal_nms,
    compute_3way_and_oracle,
    run_probing_suite,
)
from unigmr.evaluation.inference import normalize_devices, run_isolated_inference
from unigmr.evaluation.operating_points import (
    aligned_predictions,
    fit as fit_operating_points,
    localization_scores,
    score as score_operating_points,
)
from unigmr.io import dump_json, read_csv, read_jsonl, write_csv
from unigmr.modules.fusion import FUSION_C, apply_fusion, fit_nonnegative_fusion
from unigmr.paths import (
    BACKBONES,
    CAPACITY_ABLATION_BACKBONES,
    RESULTS_DIR,
    ensure_output_dir,
    label_path,
)


def _has_files(pred_dir: Path, required: tuple[str, ...]) -> bool:
    return all((pred_dir / fname).is_file() and (pred_dir / fname).stat().st_size > 0 for fname in required)


def _pred_dir(
    out_root: Path,
    main_preds: Path | None,
    task: str,
    bb: str,
    required: tuple[str, ...] = ("test_standard_native.jsonl", "test_full_native.jsonl"),
) -> Path:
    if main_preds is not None:
        cand = main_preds / "preds" / task / bb
        if _has_files(cand, required):
            return cand
    return out_root / "preds" / task / bb


def run_part_s3a(
    out_root: Path,
    main_preds: Path | None,
    devices: list[str],
    jobs_per_device: int,
    skip_existing: bool,
    verify: bool,
) -> dict:
    req_s3a = ("test_standard_native.jsonl", "test_full_native.jsonl")
    tasks: list[tuple[str, str]] = [("sa_qd", bb) for bb in BACKBONES]
    for bb in BACKBONES:
        if not (main_preds and _has_files(main_preds / "preds" / "base_pair" / bb, req_s3a)):
            tasks.append(("base_pair", bb))
        if not (main_preds and _has_files(main_preds / "preds" / "dmma_pair" / bb, req_s3a)):
            tasks.append(("dmma_pair", bb))

    print(f"[table_s3a] Running {len(tasks)} process-isolated GPU jobs on {devices}...", flush=True)
    run_isolated_inference(
        tasks=tasks,
        output_root=out_root,
        devices=devices,
        jobs_per_device=jobs_per_device,
        skip_existing=skip_existing,
        splits=("val", "test_standard", "test_full"),
    )

    labels = {sp: read_jsonl(label_path(sp)) for sp in ("test_standard", "test_full")}
    macro_rows = []
    variants = (
        ("Baseline", "base_pair", None),
        ("-SA+QD", "sa_qd", None),
        ("-SA+QD + NMS@0.7", "sa_qd", 0.7),
        ("Full DMMA", "dmma_pair", None),
    )

    for sp in ("test_standard", "test_full"):
        for disp, task, nms_iou in variants:
            diags = []
            for bb in BACKBONES:
                pdir = _pred_dir(out_root, main_preds, task, bb)
                nat = read_jsonl(pdir / f"{sp}_native.jsonl")
                if nms_iou is not None:
                    nat = apply_temporal_nms(nat, iou_thresh=nms_iou)
                diags.append(compute_3way_and_oracle(nat, labels[sp]))
            macro_rows.append(
                {
                    "panel": "panel_a_9bb_slot_decomp",
                    "split": sp,
                    "method": disp,
                    "Act_Slots": round(mean(d["Act_Slots"] for d in diags), 2),
                    "SlotPrec": round(mean(d["SlotPrec%"] for d in diags), 2),
                    "SameDup": round(mean(d["SameDup%"] for d in diags), 2),
                    "BgMiss": round(mean(d["BgMiss%"] for d in diags), 2),
                    "M_AP": round(mean(d["Multi.AP"] for d in diags), 2),
                    "Oracle_NoDup": round(mean(d["Oracle_NoDup"] for d in diags), 2),
                    "Oracle_NoBg": round(mean(d["Oracle_NoBg"] for d in diags), 2),
                }
            )

    write_csv(out_root / "table_s3a_slot_decomp_9bb.csv", macro_rows)
    verification = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}
    if verify:
        ref = {
            (r["panel"], r["split"], r["method"]): r
            for r in read_csv(RESULTS_DIR / "table_s3_diagnostics.csv")
            if r["panel"] == "panel_a_9bb_slot_decomp"
        }
        for r in macro_rows:
            key = (r["panel"], r["split"], r["method"])
            if key not in ref:
                verification["passed"] = False
                verification["mismatches"].append({"row": key, "error": "missing_in_ref"})
                continue
            for col in ("Act_Slots", "SlotPrec", "SameDup", "BgMiss", "M_AP", "Oracle_NoDup", "Oracle_NoBg"):
                rv = float(ref[key][col])
                diff = round(abs(float(r[col]) - rv), 4)
                verification["checked"] += 1
                verification["max_diff"] = max(verification["max_diff"], diff)
                if diff > 0.03:
                    verification["passed"] = False
                    verification["mismatches"].append({"row": key, "col": col, "got": r[col], "ref": rv, "diff": diff})
        if verification["checked"] == 0:
            verification["passed"] = False
            verification["mismatches"].append({"error": "zero_cells_checked"})
        print(
            f"[Table S3(a) Verify] {'PASS' if verification['passed'] else 'FAIL'}: "
            f"{verification['checked']} cells, max_diff={verification['max_diff']:.4f}",
            flush=True,
        )
    return {"rows": macro_rows, "verification": verification}


def run_part_s3b(out_root: Path, devices: list[str], jobs_per_device: int, verify: bool) -> dict:
    print(f"[table_s3b] Running 3-BB DMMA probing attention diagnostics on {devices} (jobs/gpu={jobs_per_device})...", flush=True)
    res = run_probing_suite(
        backbones=CAPACITY_ABLATION_BACKBONES,
        output_dir=out_root / "probing_3bb",
        devices=devices,
        jobs_per_device=jobs_per_device,
        splits=("test_standard", "test_full"),
    )
    verification = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}
    if verify:
        # 1. Exact localization & SlotPrec parity against released converged checkpoints
        #    (Table 2(b)/S2 for RTR w/o L_bind & Full DMMA; Table 2(a) for RTR, RTR+DQR, RTR+GSD).
        t2b_ref = {
            (r["backbone"], r["method"]): r
            for r in read_csv(RESULTS_DIR / "table2b_s2_capacity_lbind_3bb.csv")
        }
        t2a_ref = {
            (r["backbone"], r["variant"]): r
            for r in read_csv(RESULTS_DIR / "table2a_dmma_ablation_9bb.csv")
        }
        per_bb_map = {(r["backbone"], r["split"], r["variant"]): r for r in res["per_backbone"]}
        macro_map = {(r["split"], r["method"]): r for r in res["macro"]}

        def _check_val(label, got_val, ref_val, tol=0.03):
            diff = round(abs(float(got_val) - float(ref_val)), 4)
            verification["checked"] += 1
            verification["max_diff"] = max(verification["max_diff"], diff)
            if diff > tol:
                verification["passed"] = False
                verification["mismatches"].append(
                    {"check": label, "got": float(got_val), "ref": float(ref_val), "diff": diff}
                )

        # Check macro & per-backbone Table 2(b) parity for RTR w/o L_bind and Full DMMA
        for method in ("RTR w/o L_bind", "Full DMMA"):
            for sp, prefix in (("test_standard", "std"), ("test_full", "full")):
                if (sp, method) not in macro_map or ("macro_3bb", method) not in t2b_ref:
                    verification["passed"] = False
                    verification["mismatches"].append({"check": ("macro_3bb", sp, method), "error": "missing"})
                    continue
                got_m = macro_map[(sp, method)]
                ref_m = t2b_ref[("macro_3bb", method)]
                for gcol, rcol in (("mAP", f"{prefix}_mAP"), ("M_AP", f"{prefix}_M_AP"), ("SlotPrec", f"{prefix}_SlotPrec")):
                    _check_val(("macro_3bb", sp, method, gcol), got_m[gcol], ref_m[rcol], tol=0.03)
            for bb in CAPACITY_ABLATION_BACKBONES:
                for sp, prefix in (("test_standard", "std"), ("test_full", "full")):
                    if (bb, sp, method) not in per_bb_map or (bb, method) not in t2b_ref:
                        verification["passed"] = False
                        verification["mismatches"].append({"check": (bb, sp, method), "error": "missing"})
                        continue
                    got_r = per_bb_map[(bb, sp, method)]
                    ref_r = t2b_ref[(bb, method)]
                    for gcol, rcol in (("mAP", f"{prefix}_mAP"), ("M_AP", f"{prefix}_M_AP"), ("SlotPrec", f"{prefix}_SlotPrec")):
                        _check_val((bb, sp, method, gcol), got_r[gcol], ref_r[rcol], tol=0.03)

        # Check Table 2(a) localization parity for RTR, RTR + DQR, RTR + GSD on all 3 backbones
        for s3b_name, t2a_name in (("RTR", "RTR"), ("RTR + DQR", "RTR+DQR"), ("RTR + GSD", "RTR+GSD")):
            for bb in CAPACITY_ABLATION_BACKBONES:
                for sp, prefix in (("test_standard", "std"), ("test_full", "full")):
                    if (bb, sp, s3b_name) not in per_bb_map or (bb, t2a_name) not in t2a_ref:
                        verification["passed"] = False
                        verification["mismatches"].append({"check": (bb, sp, s3b_name), "error": "missing"})
                        continue
                    got_r = per_bb_map[(bb, sp, s3b_name)]
                    ref_r = t2a_ref[(bb, t2a_name)]
                    _check_val((bb, sp, s3b_name, "mAP"), got_r["mAP"], ref_r[f"{prefix}_mAP"], tol=0.03)
                    _check_val((bb, sp, s3b_name, "M_AP"), got_r["M_AP"], ref_r[f"{prefix}_M_AP"], tol=0.03)

        # 2. Exact probing FG-Top1% / FG-Act% parity on moment_detr & qd_detr (identical checkpoints)
        exact_probe_ref = {
            ("moment_detr", "test_standard", "RTR w/o L_bind"): (8.67, 8.51),
            ("moment_detr", "test_standard", "Full DMMA"): (43.62, 38.95),
            ("qd_detr", "test_standard", "RTR w/o L_bind"): (16.22, 16.19),
            ("qd_detr", "test_standard", "Full DMMA"): (45.79, 40.04),
        }
        for key, (ref_t1, ref_act) in exact_probe_ref.items():
            if key not in per_bb_map:
                verification["passed"] = False
                verification["mismatches"].append({"check": key, "error": "missing"})
                continue
            got_r = per_bb_map[key]
            _check_val((*key, "FG_Top1"), got_r["FG_Top1"], ref_t1, tol=0.05)
            _check_val((*key, "FG_Act"), got_r["FG_Act"], ref_act, tol=0.05)

        # 3. Mechanistic L_bind foreground concentration invariant (>2.5x jump on 3-BB macro)
        for sp in ("test_standard", "test_full"):
            base_r = macro_map.get((sp, "RTR w/o L_bind"))
            full_r = macro_map.get((sp, "Full DMMA"))
            if base_r is None or full_r is None:
                verification["passed"] = False
                verification["mismatches"].append({"check": ("macro_jump", sp), "error": "missing"})
                continue
            for col in ("FG_Top1", "FG_Act"):
                verification["checked"] += 1
                ratio = float(full_r[col]) / max(1e-6, float(base_r[col]))
                if ratio <= 2.5:
                    verification["passed"] = False
                    verification["mismatches"].append(
                        {"check": ("macro_jump", sp, col), "base": base_r[col], "full": full_r[col], "ratio": round(ratio, 2)}
                    )

        if verification["checked"] == 0:
            verification["passed"] = False
            verification["mismatches"].append({"error": "zero_cells_checked"})
        print(
            f"[Table S3(b) Verify] {'PASS' if verification['passed'] else 'FAIL'}: "
            f"{verification['checked']} checks, max_diff={verification['max_diff']:.4f} "
            "(Note: released converged checkpoints include the post-fix BAM-DETR and pat=50 weights; "
            "results/table_s3_diagnostics.csv preserves the published paper Table S3(b) snapshot.)",
            flush=True,
        )
    return {"rows": res["macro"], "verification": verification}


def run_part_s4(
    out_root: Path,
    main_preds: Path | None,
    devices: list[str],
    jobs_per_device: int,
    skip_existing: bool,
    verify: bool,
) -> dict:
    req_s4 = (
        "val_local.jsonl",
        "val_geq.jsonl",
        "test_standard_local.jsonl",
        "test_standard_geq.jsonl",
        "test_full_local.jsonl",
        "test_full_geq.jsonl",
    )
    tasks: list[tuple[str, str]] = [("joint_ft", bb) for bb in BACKBONES]
    for bb in BACKBONES:
        if not (main_preds and _has_files(main_preds / "preds" / "base_pair" / bb, req_s4)):
            tasks.append(("base_pair", bb))
        if not (main_preds and _has_files(main_preds / "preds" / "dmma_pair" / bb, req_s4)):
            tasks.append(("dmma_pair", bb))

    print(f"[table_s4] Running {len(tasks)} process-isolated GPU jobs on {devices}...", flush=True)
    run_isolated_inference(
        tasks=tasks,
        output_root=out_root,
        devices=devices,
        jobs_per_device=jobs_per_device,
        skip_existing=skip_existing,
        splits=("val", "test_standard", "test_full"),
    )

    truth = {sp: read_jsonl(label_path(sp)) for sp in ("val", "test_standard", "test_full")}
    per_bb: dict[tuple[str, str, str], dict[str, float]] = {}

    for bb in BACKBONES:
        bdir = _pred_dir(out_root, main_preds, "base_pair", bb, required=req_s4)
        ddir = _pred_dir(out_root, main_preds, "dmma_pair", bb, required=req_s4)
        jdir = _pred_dir(out_root, main_preds, "joint_ft", bb, required=req_s4)

        _, vb_l, vy = aligned_predictions(read_jsonl(bdir / "val_local.jsonl"), truth["val"])
        _, vb_g, _ = aligned_predictions(read_jsonl(bdir / "val_geq.jsonl"), truth["val"])
        _, vd_l, _ = aligned_predictions(read_jsonl(ddir / "val_local.jsonl"), truth["val"])
        _, vd_g, _ = aligned_predictions(read_jsonl(ddir / "val_geq.jsonl"), truth["val"])
        _, vj_l, _ = aligned_predictions(read_jsonl(jdir / "val_local.jsonl"), truth["val"])
        _, vj_g, _ = aligned_predictions(read_jsonl(jdir / "val_geq.jsonl"), truth["val"])

        w_d = fit_nonnegative_fusion(vd_l, vd_g, vy, c=FUSION_C)
        w_j = fit_nonnegative_fusion(vj_l, vj_g, vy, c=FUSION_C)
        vd_f = apply_fusion(vd_l, vd_g, w_d)
        vj_f = apply_fusion(vj_l, vj_g, w_j)

        wps = {
            "Baseline (GMR)": fit_operating_points(vb_l, vy),
            "Baseline + GEQ": fit_operating_points(vb_g, vy),
            "+ DMMA (Stage 1)": fit_operating_points(vd_l, vy),
            "+ GEQ (Only)": fit_operating_points(vd_g, vy),
            "UniGMR (Joint FT)": fit_operating_points(vj_f, vy),
            "UniGMR": fit_operating_points(vd_f, vy),
        }

        for sp in ("test_standard", "test_full"):
            lbl = truth[sp]
            ab, pb_l, y = aligned_predictions(read_jsonl(bdir / f"{sp}_local.jsonl"), lbl)
            _, pb_g, _ = aligned_predictions(read_jsonl(bdir / f"{sp}_geq.jsonl"), lbl)
            ad, pd_l, _ = aligned_predictions(read_jsonl(ddir / f"{sp}_local.jsonl"), lbl)
            _, pd_g, _ = aligned_predictions(read_jsonl(ddir / f"{sp}_geq.jsonl"), lbl)
            aj, pj_l, _ = aligned_predictions(read_jsonl(jdir / f"{sp}_local.jsonl"), lbl)
            _, pj_g, _ = aligned_predictions(read_jsonl(jdir / f"{sp}_geq.jsonl"), lbl)
            pd_f = apply_fusion(pd_l, pd_g, w_d)
            pj_f = apply_fusion(pj_l, pj_g, w_j)

            loc_b = localization_scores(ab, lbl)
            loc_d = localization_scores(ad, lbl)
            loc_j = localization_scores(aj, lbl)

            for mname, probs, loc in (
                ("Baseline (GMR)", pb_l, loc_b),
                ("Baseline + GEQ", pb_g, loc_b),
                ("+ DMMA (Stage 1)", pd_l, loc_d),
                ("+ GEQ (Only)", pd_g, loc_d),
                ("UniGMR (Joint FT)", pj_f, loc_j),
                ("UniGMR", pd_f, loc_d),
            ):
                op = score_operating_points(wps[mname], probs, y, loc)
                per_bb[(bb, mname, sp)] = {
                    "N_Acc": op["r85_tnr"],
                    "G1": op["r85_gmiou1"],
                    "G_AUC": op["cal_gmiou1_auc"],
                }

    rows = []
    for mname in (
        "Baseline (GMR)",
        "Baseline + GEQ",
        "+ DMMA (Stage 1)",
        "+ GEQ (Only)",
        "UniGMR (Joint FT)",
        "UniGMR",
    ):
        s_list = [per_bb[(bb, mname, "test_standard")] for bb in BACKBONES]
        f_list = [per_bb[(bb, mname, "test_full")] for bb in BACKBONES]
        rows.append(
            {
                "method": mname,
                "std_N_Acc": round(mean(x["N_Acc"] for x in s_list), 2),
                "std_G1": round(mean(x["G1"] for x in s_list), 2),
                "std_G_AUC": round(mean(x["G_AUC"] for x in s_list), 2),
                "full_N_Acc": round(mean(x["N_Acc"] for x in f_list), 2),
                "full_G1": round(mean(x["G1"] for x in f_list), 2),
                "full_G_AUC": round(mean(x["G_AUC"] for x in f_list), 2),
            }
        )

    write_csv(out_root / "table_s4_geq_fusion_9bb.csv", rows)
    verification = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}
    if verify:
        ref = {r["method"]: r for r in read_csv(RESULTS_DIR / "table_s4_geq_fusion_9bb.csv")}
        for r in rows:
            if r["method"] not in ref:
                verification["passed"] = False
                verification["mismatches"].append({"row": r["method"], "error": "missing_in_ref"})
                continue
            for col in ("std_N_Acc", "std_G1", "std_G_AUC", "full_N_Acc", "full_G1", "full_G_AUC"):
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
            f"[Table S4 Verify] {'PASS' if verification['passed'] else 'FAIL'}: "
            f"{verification['checked']} cells, max_diff={verification['max_diff']:.4f}",
            flush=True,
        )
    return {"rows": rows, "verification": verification}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("all", "s3a", "s3b", "s4"), default="all")
    parser.add_argument("--main-preds", type=Path, default=None, help="Optional output dir from run_table1_main.py")
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument(
        "--jobs-per-device",
        type=int,
        default=4,
        help="Concurrent process-isolated inference jobs per GPU (default: 4)",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    devices = normalize_devices(args.devices)
    out_root = ensure_output_dir(args.output, "supp_diagnostics")
    all_passed = True
    report = {}

    if args.part in ("all", "s3a"):
        r3a = run_part_s3a(out_root, args.main_preds, devices, args.jobs_per_device, args.skip_existing, args.verify)
        report["table_s3a"] = r3a["verification"]
        all_passed = all_passed and r3a["verification"]["passed"]
    if args.part in ("all", "s3b"):
        r3b = run_part_s3b(out_root, devices, args.jobs_per_device, args.verify)
        report["table_s3b"] = r3b["verification"]
        all_passed = all_passed and r3b["verification"]["passed"]
    if args.part in ("all", "s4"):
        r4 = run_part_s4(out_root, args.main_preds, devices, args.jobs_per_device, args.skip_existing, args.verify)
        report["table_s4"] = r4["verification"]
        all_passed = all_passed and r4["verification"]["passed"]

    dump_json(out_root / "supp_diagnostics_verification.json", report)
    if args.verify and not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
