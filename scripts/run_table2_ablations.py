#!/usr/bin/env python3
"""Reproduce Main Table 2(a) (9-BB 2^3 DMMA ablation) and Table 2(b)/S2 (3-BB capacity & L_bind).

Parts (`--part`):
  - `2a`:  9-Backbone unified 200-ep DMMA component ablation (Baseline, DQR+GSD [BC],
           RTR [A], RTR+DQR [AC], RTR+GSD [AB], Full DMMA [ABC]) + >Base win counts.
  - `2b`:  3-Backbone (`moment_detr`, `qd_detr`, `bam_detr`) capacity-matched controls
           and L_bind decoupling (`mlp_adapter`, `rtr_noloss`, `dmma_noloss`, `baseline_native_lbind`).
  - `all`: Runs both parts.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean
import sys

from unigmr.evaluation.diagnostics import compute_3way_and_oracle
from unigmr.evaluation.inference import multitarget_scores, normalize_devices, run_isolated_inference
from unigmr.evaluation.official.metrics import compute_mAP
from unigmr.io import dump_json, read_csv, read_jsonl, write_csv
from unigmr.paths import (
    BACKBONES,
    CAPACITY_ABLATION_BACKBONES,
    RESULTS_DIR,
    ensure_output_dir,
    label_path,
)
from unigmr.training.ablations import CAPACITY_LBIND_VARIANTS

# Table 2(a) rows matching the paper specification (A=RTR, B=GSD, C=DQR)
TABLE2A_ROWS: tuple[tuple[str, str, str, str, str], ...] = (
    ("Baseline", "no", "no", "no", "baseline"),
    ("DQR+GSD", "no", "yes", "yes", "abc-BC"),
    ("RTR", "yes", "no", "no", "abc-A"),
    ("RTR+DQR", "yes", "yes", "no", "abc-AC"),
    ("RTR+GSD", "yes", "no", "yes", "abc-AB"),
    ("Full DMMA", "yes", "yes", "yes", "abc-ABC"),
)

TABLE2B_META: dict[str, tuple[str, str, str, str]] = {
    "baseline": ("Baseline", "--", "no", "+0.00M"),
    "mlp_adapter": ("MLP Adapter", "Zero-init MLP", "no", "+0.99M"),
    "rtr_noloss": ("RTR w/o L_bind", "Probing + RTR", "no", "+0.99M"),
    "dmma_noloss": ("DMMA w/o L_bind", "Full DMMA", "no", "+0.99M"),
    "baseline_native_lbind": ("Baseline + Native L_bind", "Native Dec. L1", "yes", "+0.00M"),
    "full_dmma": ("Full DMMA", "Full DMMA", "yes", "+0.99M"),
}


def _has_files(pred_dir: Path, required: tuple[str, ...]) -> bool:
    return all((pred_dir / fname).is_file() and (pred_dir / fname).stat().st_size > 0 for fname in required)


def _find_pred_dir(
    out_root: Path,
    main_preds: Path | None,
    task: str,
    bb: str,
    required: tuple[str, ...] = (
        "test_standard_local.jsonl",
        "test_standard_native.jsonl",
        "test_full_local.jsonl",
        "test_full_native.jsonl",
    ),
) -> Path:
    if task == "baseline":
        for root in (main_preds, out_root):
            if root is not None:
                for cand in (root / "preds" / "base_pair" / bb, root / "preds" / "baseline" / bb):
                    if _has_files(cand, required):
                        return cand
    elif task in ("full_dmma", "abc-ABC") and bb != "sim_detr":
        for root in (main_preds, out_root):
            if root is not None:
                for cand in (root / "preds" / "dmma_pair" / bb, root / "preds" / "dmma" / bb, root / "preds" / "abc-ABC" / bb):
                    if _has_files(cand, required):
                        return cand
    return out_root / "preds" / task / bb


def run_part_2a(
    out_root: Path,
    main_preds: Path | None,
    devices: list[str],
    jobs_per_device: int,
    skip_existing: bool,
    verify: bool,
) -> dict:
    req_2a = (
        "test_standard_local.jsonl",
        "test_standard_native.jsonl",
        "test_full_local.jsonl",
        "test_full_native.jsonl",
    )
    tasks: list[tuple[str, str]] = []
    for _, _, _, _, task_key in TABLE2A_ROWS:
        for bb in BACKBONES:
            if task_key == "baseline" and main_preds and _has_files(main_preds / "preds" / "base_pair" / bb, req_2a):
                continue
            if task_key == "abc-ABC" and bb != "sim_detr" and main_preds and _has_files(main_preds / "preds" / "dmma_pair" / bb, req_2a):
                continue
            tasks.append((task_key, bb))

    if tasks:
        print(f"[table2a] Running {len(tasks)} process-isolated GPU jobs on {devices}...", flush=True)
        run_isolated_inference(
            tasks=tasks,
            output_root=out_root,
            devices=devices,
            jobs_per_device=jobs_per_device,
            skip_existing=skip_existing,
            splits=("test_standard", "test_full"),
        )

    truth = {sp: read_jsonl(label_path(sp)) for sp in ("test_standard", "test_full")}
    per_bb_rows = []
    macro_rows = []
    base_scores: dict[str, tuple[float, float]] = {}

    for disp, rtr, dqr, gsd, task_key in TABLE2A_ROWS:
        s_maps, s_mts, f_maps, f_mts = [], [], [], []
        wins = 0
        for bb in BACKBONES:
            pdir = _find_pred_dir(out_root, main_preds, task_key, bb)
            s_loc = read_jsonl(pdir / "test_standard_local.jsonl")
            s_nat = read_jsonl(pdir / "test_standard_native.jsonl")
            f_loc = read_jsonl(pdir / "test_full_local.jsonl")
            f_nat = read_jsonl(pdir / "test_full_native.jsonl")
            sm = float(compute_mAP(s_loc, truth["test_standard"], num_workers=1)["mAP"])
            smt = float(multitarget_scores(s_nat, truth["test_standard"])["Multi.AP"])
            fm = float(compute_mAP(f_loc, truth["test_full"], num_workers=1)["mAP"])
            fmt = float(multitarget_scores(f_nat, truth["test_full"])["Multi.AP"])
            if task_key == "baseline":
                base_scores[bb] = (sm, fm)
                bb_wins = "--"
            else:
                w_bb = int(sm > base_scores[bb][0]) + int(fm > base_scores[bb][1])
                wins += w_bb
                bb_wins = f"{w_bb}/2"
            s_maps.append(sm)
            s_mts.append(smt)
            f_maps.append(fm)
            f_mts.append(fmt)
            per_bb_rows.append(
                {
                    "backbone": bb,
                    "variant": disp,
                    "RTR": rtr,
                    "DQR": dqr,
                    "GSD": gsd,
                    "std_mAP": round(sm, 2),
                    "std_M_AP": round(smt, 2),
                    "full_mAP": round(fm, 2),
                    "full_M_AP": round(fmt, 2),
                    "wins_gt_base": bb_wins,
                }
            )
        macro_rows.append(
            {
                "backbone": "macro_9bb",
                "variant": disp,
                "RTR": rtr,
                "DQR": dqr,
                "GSD": gsd,
                "std_mAP": round(mean(s_maps), 2),
                "std_M_AP": round(mean(s_mts), 2),
                "full_mAP": round(mean(f_maps), 2),
                "full_M_AP": round(mean(f_mts), 2),
                "wins_gt_base": "--" if task_key == "baseline" else f"{wins}/{2 * len(BACKBONES)}",
            }
        )

    write_csv(out_root / "table2a_dmma_ablation_9bb.csv", per_bb_rows + macro_rows)
    verification = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}
    if verify:
        ref = {(r["backbone"], r["variant"]): r for r in read_csv(RESULTS_DIR / "table2a_dmma_ablation_9bb.csv")}
        for r in per_bb_rows + macro_rows:
            key = (r["backbone"], r["variant"])
            if key not in ref:
                verification["passed"] = False
                verification["mismatches"].append({"row": key, "error": "missing_in_ref"})
                continue
            for col in ("std_mAP", "std_M_AP", "full_mAP", "full_M_AP"):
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
            f"[Table 2(a) Verify] {'PASS' if verification['passed'] else 'FAIL'}: "
            f"{verification['checked']} cells, max_diff={verification['max_diff']:.4f}",
            flush=True,
        )
    return {"macro": macro_rows, "verification": verification}


def run_part_2b(
    out_root: Path,
    main_preds: Path | None,
    devices: list[str],
    jobs_per_device: int,
    skip_existing: bool,
    verify: bool,
) -> dict:
    req_2b = ("test_standard_native.jsonl", "test_full_native.jsonl")
    tasks: list[tuple[str, str]] = []
    for var in CAPACITY_LBIND_VARIANTS:
        for bb in CAPACITY_ABLATION_BACKBONES:
            tasks.append((var, bb))
    for bb in CAPACITY_ABLATION_BACKBONES:
        if not (main_preds and _has_files(main_preds / "preds" / "base_pair" / bb, req_2b)):
            tasks.append(("baseline", bb))
        if not (main_preds and _has_files(main_preds / "preds" / "dmma_pair" / bb, req_2b)):
            tasks.append(("dmma", bb))

    if tasks:
        print(f"[table2b] Running {len(tasks)} process-isolated GPU jobs on {devices}...", flush=True)
        run_isolated_inference(
            tasks=tasks,
            output_root=out_root,
            devices=devices,
            jobs_per_device=jobs_per_device,
            skip_existing=skip_existing,
            splits=("test_standard", "test_full"),
        )

    std_lbl = read_jsonl(label_path("test_standard"))
    full_lbl = read_jsonl(label_path("test_full"))
    rows = []
    macro_rows = []
    for var in ("baseline", *CAPACITY_LBIND_VARIANTS, "full_dmma"):
        disp, arch, use_lb, dparam = TABLE2B_META[var]
        s_m, s_mt, s_pr, f_m, f_mt, f_pr = [], [], [], [], [], []
        for bb in CAPACITY_ABLATION_BACKBONES:
            pdir = _find_pred_dir(out_root, main_preds, var, bb, required=req_2b)
            ds = compute_3way_and_oracle(read_jsonl(pdir / "test_standard_native.jsonl"), std_lbl)
            df = compute_3way_and_oracle(read_jsonl(pdir / "test_full_native.jsonl"), full_lbl)
            s_m.append(ds["mAP"]); s_mt.append(ds["Multi.AP"]); s_pr.append(ds["SlotPrec%"])
            f_m.append(df["mAP"]); f_mt.append(df["Multi.AP"]); f_pr.append(df["SlotPrec%"])
            rows.append(
                {
                    "backbone": bb,
                    "method": disp,
                    "arch": arch,
                    "use_l_bind": use_lb,
                    "delta_params": dparam,
                    "std_mAP": ds["mAP"],
                    "std_M_AP": ds["Multi.AP"],
                    "std_SlotPrec": ds["SlotPrec%"],
                    "full_mAP": df["mAP"],
                    "full_M_AP": df["Multi.AP"],
                    "full_SlotPrec": df["SlotPrec%"],
                }
            )
        macro_rows.append(
            {
                "backbone": "macro_3bb",
                "method": disp,
                "arch": arch,
                "use_l_bind": use_lb,
                "delta_params": dparam,
                "std_mAP": round(mean(s_m), 2),
                "std_M_AP": round(mean(s_mt), 2),
                "std_SlotPrec": round(mean(s_pr), 2),
                "full_mAP": round(mean(f_m), 2),
                "full_M_AP": round(mean(f_mt), 2),
                "full_SlotPrec": round(mean(f_pr), 2),
            }
        )

    write_csv(out_root / "table2b_s2_capacity_lbind_3bb.csv", rows + macro_rows)
    verification = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}
    if verify:
        ref = {(r["backbone"], r["method"]): r for r in read_csv(RESULTS_DIR / "table2b_s2_capacity_lbind_3bb.csv")}
        for r in rows + macro_rows:
            key = (r["backbone"], r["method"])
            if key not in ref:
                verification["passed"] = False
                verification["mismatches"].append({"row": key, "error": "missing_in_ref"})
                continue
            for col in ("std_mAP", "std_M_AP", "std_SlotPrec", "full_mAP", "full_M_AP", "full_SlotPrec"):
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
            f"[Table 2(b)/S2 Verify] {'PASS' if verification['passed'] else 'FAIL'}: "
            f"{verification['checked']} cells, max_diff={verification['max_diff']:.4f}",
            flush=True,
        )
    return {"macro": macro_rows, "verification": verification}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("all", "2a", "2b"), default="all")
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
    out_root = ensure_output_dir(args.output, "table2_ablations")
    all_passed = True
    report = {}
    if args.part in ("all", "2a"):
        r2a = run_part_2a(out_root, args.main_preds, devices, args.jobs_per_device, args.skip_existing, args.verify)
        report["table2a"] = r2a["verification"]
        all_passed = all_passed and r2a["verification"]["passed"]
    if args.part in ("all", "2b"):
        r2b = run_part_2b(out_root, args.main_preds, devices, args.jobs_per_device, args.skip_existing, args.verify)
        report["table2b"] = r2b["verification"]
        all_passed = all_passed and r2b["verification"]["passed"]

    dump_json(out_root / "table2_verification.json", report)
    if args.verify and not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
