#!/usr/bin/env python3
"""Reproduce Main Table 1: 9-Backbone Soccer-GMR (Standard & Full-Decodable).

Evaluates all 9 v16 DETR backbones (`moment_detr`, `qd_detr`, `eatr`, `uvcom`,
`bam_detr`, `bm_detr`, `sim_detr`, `amr`, `cg_detr`) across `Baseline`, `+ DMMA`,
and `UniGMR` (Stage-1 DMMA + Stage-2 Frozen GEQ + Val-Only Non-Negative Fusion)
using process-isolated GPU inference and strict validation-only R85/Platt calibration.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean
import sys

from sklearn.metrics import roc_auc_score

from unigmr.evaluation.inference import multitarget_scores, normalize_devices, run_isolated_inference
from unigmr.evaluation.official.metrics import compute_mAP
from unigmr.evaluation.operating_points import (
    aligned_predictions,
    fit as fit_operating_points,
    localization_scores,
    score as score_operating_points,
)
from unigmr.io import dump_json, read_csv, read_jsonl, write_csv
from unigmr.modules.fusion import FUSION_C, apply_fusion, fit_nonnegative_fusion
from unigmr.paths import (
    BACKBONE_DISPLAY_NAMES,
    BACKBONES,
    RESULTS_DIR,
    ensure_output_dir,
    label_path,
)

# Canonical paper order for Table 1
TABLE1_ORDER: tuple[str, ...] = (
    "moment_detr",
    "qd_detr",
    "eatr",
    "uvcom",
    "bam_detr",
    "bm_detr",
    "sim_detr",
    "amr",
    "cg_detr",
)


def score_table1(out_root: Path, backbones: list[str], verify: bool = False) -> dict:
    truth = {sp: read_jsonl(label_path(sp)) for sp in ("val", "test_standard", "test_full")}
    per_bb: dict[tuple[str, str, str], dict[str, float]] = {}

    for bb in backbones:
        bdir = out_root / "preds" / "base_pair" / bb
        ddir = out_root / "preds" / "dmma_pair" / bb

        _, vb_l, vy = aligned_predictions(read_jsonl(bdir / "val_local.jsonl"), truth["val"])
        _, vd_l, _ = aligned_predictions(read_jsonl(ddir / "val_local.jsonl"), truth["val"])
        _, vd_g, _ = aligned_predictions(read_jsonl(ddir / "val_geq.jsonl"), truth["val"])

        fusion_params = fit_nonnegative_fusion(vd_l, vd_g, vy, c=FUSION_C)
        vd_f = apply_fusion(vd_l, vd_g, fusion_params)
        dump_json(ddir / "fusion_val.json", fusion_params)

        wp_base = fit_operating_points(vb_l, vy)
        wp_dmma = fit_operating_points(vd_l, vy)
        wp_uni = fit_operating_points(vd_f, vy)

        for sp in ("test_standard", "test_full"):
            lbl = truth[sp]
            ab, pb_l, y = aligned_predictions(read_jsonl(bdir / f"{sp}_local.jsonl"), lbl)
            b_nat = read_jsonl(bdir / f"{sp}_native.jsonl")
            ad, pd_l, _ = aligned_predictions(read_jsonl(ddir / f"{sp}_local.jsonl"), lbl)
            _, pd_g, _ = aligned_predictions(read_jsonl(ddir / f"{sp}_geq.jsonl"), lbl)
            d_nat = read_jsonl(ddir / f"{sp}_native.jsonl")
            pd_f = apply_fusion(pd_l, pd_g, fusion_params)

            loc_b = localization_scores(ab, lbl)
            loc_d = localization_scores(ad, lbl)
            map_b = float(compute_mAP(ab, lbl, num_workers=1)["mAP"])
            mt_b = float(multitarget_scores(b_nat, lbl)["Multi.AP"])
            map_d = float(compute_mAP(ad, lbl, num_workers=1)["mAP"])
            mt_d = float(multitarget_scores(d_nat, lbl)["Multi.AP"])

            def _pack(probs, wp, loc, mp, mt):
                op = score_operating_points(wp, probs, y, loc)
                return {
                    "mAP": mp,
                    "M_AP": mt,
                    "N_Acc": op["r85_tnr"],
                    "G1": op["r85_gmiou1"],
                    "G_AUC": op["cal_gmiou1_auc"],
                    "AUROC": 100.0 * float(roc_auc_score(y, probs)),
                }

            per_bb[(bb, "Baseline", sp)] = _pack(pb_l, wp_base, loc_b, map_b, mt_b)
            per_bb[(bb, "+ DMMA", sp)] = _pack(pd_l, wp_dmma, loc_d, map_d, mt_d)
            per_bb[(bb, "UniGMR", sp)] = _pack(pd_f, wp_uni, loc_d, map_d, mt_d)

    rows = []
    for bb in backbones:
        for method in ("Baseline", "+ DMMA", "UniGMR"):
            s = per_bb[(bb, method, "test_standard")]
            f = per_bb[(bb, method, "test_full")]
            rows.append(
                {
                    "backbone": bb,
                    "display": BACKBONE_DISPLAY_NAMES.get(bb, bb),
                    "method": method,
                    "std_mAP": round(s["mAP"], 2),
                    "std_M_AP": round(s["M_AP"], 2),
                    "std_N_Acc": round(s["N_Acc"], 2),
                    "std_G1": round(s["G1"], 2),
                    "std_G_AUC": round(s["G_AUC"], 2),
                    "full_mAP": round(f["mAP"], 2),
                    "full_M_AP": round(f["M_AP"], 2),
                    "full_N_Acc": round(f["N_Acc"], 2),
                    "full_G1": round(f["G1"], 2),
                    "full_G_AUC": round(f["G_AUC"], 2),
                }
            )

    macro_label = f"{len(backbones)}-Backbone Macro"
    for method in ("Baseline", "+ DMMA", "UniGMR"):
        s_list = [per_bb[(bb, method, "test_standard")] for bb in backbones]
        f_list = [per_bb[(bb, method, "test_full")] for bb in backbones]
        rows.append(
            {
                "backbone": "macro_9bb" if len(backbones) == 9 else f"macro_{len(backbones)}bb",
                "display": macro_label,
                "method": method,
                "std_mAP": round(mean(x["mAP"] for x in s_list), 2),
                "std_M_AP": round(mean(x["M_AP"] for x in s_list), 2),
                "std_N_Acc": round(mean(x["N_Acc"] for x in s_list), 2),
                "std_G1": round(mean(x["G1"] for x in s_list), 2),
                "std_G_AUC": round(mean(x["G_AUC"] for x in s_list), 2),
                "full_mAP": round(mean(x["mAP"] for x in f_list), 2),
                "full_M_AP": round(mean(x["M_AP"] for x in f_list), 2),
                "full_N_Acc": round(mean(x["N_Acc"] for x in f_list), 2),
                "full_G1": round(mean(x["G1"] for x in f_list), 2),
                "full_G_AUC": round(mean(x["G_AUC"] for x in f_list), 2),
            }
        )

    write_csv(out_root / "table1_soccer_gmr_9bb.csv", rows)
    md = [
        f"# Table 1: Soccer-GMR Comparison across {len(backbones)} DETR Backbones (%)",
        "",
        "| Backbone | Method | Std mAP | Std M.AP | Std N-Acc | Std G@1 | Std G-AUC | Full mAP | Full M.AP | Full N-Acc | Full G@1 | Full G-AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['display']} | {r['method']} | {r['std_mAP']:.2f} | {r['std_M_AP']:.2f} | "
            f"{r['std_N_Acc']:.2f} | {r['std_G1']:.2f} | {r['std_G_AUC']:.2f} | {r['full_mAP']:.2f} | "
            f"{r['full_M_AP']:.2f} | {r['full_N_Acc']:.2f} | {r['full_G1']:.2f} | {r['full_G_AUC']:.2f} |"
        )
    (out_root / "table1_soccer_gmr_9bb.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md) + "\n", flush=True)

    verification = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}
    if verify:
        ref_rows = read_csv(RESULTS_DIR / "table1_soccer_gmr_9bb.csv")
        ref_map = {(r["backbone"], r["method"]): r for r in ref_rows}
        cols = (
            "std_mAP",
            "std_M_AP",
            "std_N_Acc",
            "std_G1",
            "std_G_AUC",
            "full_mAP",
            "full_M_AP",
            "full_N_Acc",
            "full_G1",
            "full_G_AUC",
        )
        for r in rows:
            if r["backbone"].startswith("macro_") and r["backbone"] != "macro_9bb":
                continue
            key = (r["backbone"], r["method"])
            if key not in ref_map:
                verification["passed"] = False
                verification["mismatches"].append({"row": key, "error": "missing_in_ref"})
                continue
            for col in cols:
                rv = float(ref_map[key][col])
                diff = round(abs(float(r[col]) - rv), 4)
                verification["checked"] += 1
                verification["max_diff"] = max(verification["max_diff"], diff)
                if diff > 0.03:
                    verification["passed"] = False
                    verification["mismatches"].append(
                        {"row": key, "col": col, "got": r[col], "ref": rv, "diff": diff}
                    )
        if verification["checked"] == 0:
            verification["passed"] = False
            verification["mismatches"].append({"error": "zero_cells_checked"})
        dump_json(out_root / "table1_verification.json", verification)
        print(
            f"[Table 1 Verify] {'PASS' if verification['passed'] else 'FAIL'}: "
            f"{verification['checked']} cells, max_diff={verification['max_diff']:.4f}",
            flush=True,
        )

    return {"rows": rows, "verification": verification}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=list(TABLE1_ORDER))
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument(
        "--jobs-per-device",
        type=int,
        default=4,
        help="Concurrent process-isolated inference jobs per GPU (default: 4)",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--verify", action="store_true", help="Verify against results/table1_soccer_gmr_9bb.csv")
    args = parser.parse_args()

    devices = normalize_devices(args.devices)
    out_root = ensure_output_dir(args.output, "table1_main")
    tasks = [("base_pair", bb) for bb in args.backbones] + [("dmma_pair", bb) for bb in args.backbones]
    print(f"[table1] Running {len(tasks)} process-isolated GPU jobs on {devices}...", flush=True)
    run_isolated_inference(
        tasks=tasks,
        output_root=out_root,
        devices=devices,
        jobs_per_device=args.jobs_per_device,
        skip_existing=args.skip_existing,
        splits=("val", "test_standard", "test_full"),
    )
    res = score_table1(out_root, args.backbones, verify=args.verify)
    if args.verify and not res["verification"]["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
