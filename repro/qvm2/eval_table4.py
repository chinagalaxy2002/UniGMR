#!/usr/bin/env python3
"""Reproduce Paper Table 3(a) (QV-M^2-GMR across 17 video-disjoint ID/OOD negative splits).

Loads the archived Stage-1 and Stage-2 checkpoints under `checkpoints/qvm2/`
and the video-disjoint evaluation suite under `data/qvm2_gmr/`, runs live
inference on `val.jsonl`, `test.jsonl` (100% ID), and `clean_5tier_disjoint/union.jsonl`,
fits non-negative L2 fusion and operating points strictly on `val`, and scores all
17 video-disjoint splits (mAP, M.AP, N-Acc, R90 G@1, and G-AUC).
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
ASSETS = Path(os.environ.get("UNIGMR_ASSETS", REPO_ROOT)).expanduser().resolve()

sys.path[:0] = [
    str(HERE),
    str(REPO_ROOT / "src"),
    str(REPO_ROOT / "experiments/geq_operating_points_20261119"),
]

import run_stage1 as stage1  # noqa: E402
from metrics import aligned_predictions, fit, localization_scores, logit_feature, score  # noqa: E402
from run_stage2_geq import FrozenGEQ, combine_stage1_windows  # noqa: E402
from soccergmr import checkpoint as ck  # noqa: E402
from soccergmr.backbones.registry import get_spec  # noqa: E402
from soccergmr.io import dump_json, dump_jsonl, read_json, read_jsonl, sha256  # noqa: E402

TABLE4_BACKBONES = ("moment_detr", "cg_detr", "sim_detr")
DISPLAY = {"moment_detr": "M-DETR", "cg_detr": "CG", "sim_detr": "Sim"}

# Exact Table 3(a) reference values from the UniGMR paper (tables/table1b_qvm2.tex)
PAPER_TABLE4 = {
    ("moment_detr", "unigmr"): {"mAP": 16.81, "Multi.AP": 13.03, "N_Acc": 85.28, "R90_G1": 50.96, "G_AUC": 47.79},
    ("cg_detr", "unigmr"): {"mAP": 28.73, "Multi.AP": 24.70, "N_Acc": 89.28, "R90_G1": 55.72, "G_AUC": 52.17},
    ("sim_detr", "unigmr"): {"mAP": 33.37, "Multi.AP": 28.32, "N_Acc": 90.74, "R90_G1": 57.55, "G_AUC": 54.61},
    ("macro", "baseline"): {"mAP": 25.36, "Multi.AP": 21.74, "N_Acc": 85.79, "R90_G1": 53.45, "G_AUC": 50.42},
    ("macro", "dmma"): {"mAP": 26.30, "Multi.AP": 22.02, "N_Acc": 87.25, "R90_G1": 54.12, "G_AUC": 51.32},
    ("macro", "unigmr"): {"mAP": 26.30, "Multi.AP": 22.02, "N_Acc": 88.43, "R90_G1": 54.74, "G_AUC": 51.52},
}


def bounded_fit(features: np.ndarray, target: np.ndarray, c: float = 0.01) -> np.ndarray:
    y = target.astype(float)

    def objective(params):
        w, b = params[:2], params[2]
        logit = features @ w + b
        res = expit(logit) - y
        loss = np.sum(np.logaddexp(0.0, logit) - y * logit) + float(w @ w) / (2.0 * c)
        grad = np.r_[features.T @ res + w / c, res.sum()]
        return loss, grad

    bounds = [(0.0, None), (0.0, None), (None, None)]
    last_msg = ""
    for method, opts in (
        ("L-BFGS-B", {"ftol": 1e-14, "gtol": 1e-9}),
        ("L-BFGS-B", {"ftol": 1e-10, "gtol": 1e-6}),
        ("L-BFGS-B", {"ftol": 1e-8, "gtol": 1e-4}),
        ("SLSQP", {"ftol": 1e-10, "maxiter": 500}),
    ):
        res = minimize(objective, np.zeros(3), method=method, jac=True, bounds=bounds, options=opts)
        if res.success and np.isfinite(res.x).all():
            x = res.x.copy()
            x[:2] = np.maximum(x[:2], 0.0)
            return x
        last_msg = str(res.message)
    raise RuntimeError(f"Non-negative fusion did not converge: {last_msg}")


def infer_worker(
    backbone: str,
    method: str,
    ckpt_root: Path,
    data_root: Path,
    out_dir: Path,
    device: str,
    skip_existing: bool,
) -> None:
    import torch

    torch.set_num_threads(2)
    pred_dir = out_dir / "predictions" / backbone / method
    marker = pred_dir / "done.json"
    if skip_existing and marker.is_file():
        print(f"[qvm2-table4] reuse cached {backbone}/{method}", flush=True)
        return

    s1_path = ckpt_root / "stage1" / backbone / method / "best.pt"
    s2_path = ckpt_root / "stage2" / backbone / method / "best.pt"
    if not s1_path.is_file():
        raise FileNotFoundError(f"Missing QV-M2 Stage-1 checkpoint: {s1_path}")
    if method == "dmma" and not s2_path.is_file():
        raise FileNotFoundError(f"Missing QV-M2 Stage-2 checkpoint: {s2_path}")

    s1_sha = sha256(s1_path)
    saved_s1 = ck.load(s1_path, stage="gmr")
    cfg = stage1.build_config(backbone, method, data_root, max_epochs=260, patience=50)
    cfg["data"]["features"]["standard"] = str(data_root / "features")
    cfg["data"]["features"]["full"] = str(data_root / "features")
    spec = get_spec(backbone)

    base, _ = stage1.build_qvm2_backbone(cfg, device)
    base.load_state_dict(saved_s1["model"], strict=True)
    base.eval()

    geq = None
    s2_sha = None
    if s2_path.is_file():
        saved_s2 = ck.load(s2_path, stage=f"frozen_{method}_geq")
        if saved_s2.get("s1_best_sha256") != s1_sha:
            raise ValueError(f"Stage-2 checkpoint SHA mismatch for {backbone}/{method}")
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
        ds = stage1.QVM2GMRDataset(cfg, "test_standard", spec)
        local_path = pred_dir / f"{split_name}_local.jsonl"
        s1_preds = stage1.predict_continuous(base, ds, cfg, device)
        dump_jsonl(local_path, s1_preds)
        if geq is not None:
            s2_raw = stage1.predict_continuous(geq, ds, cfg, device)
            s2_preds = combine_stage1_windows(local_path, s2_raw)
            dump_jsonl(pred_dir / f"{split_name}_geq.jsonl", s2_preds)

    dump_json(
        marker,
        {
            "backbone": backbone,
            "method": method,
            "stage1_sha256": s1_sha,
            "stage2_sha256": s2_sha,
            "stage1_epoch": saved_s1.get("epoch"),
        },
    )
    print(f"[qvm2-table4] inferred {backbone}/{method} on {device}", flush=True)


def evaluate_table4(data_root: Path, out_dir: Path, verify: bool) -> dict:
    if not hasattr(np, "trapezoid"):
        np.trapezoid = np.trapz

    val_labels = read_jsonl(data_root / "annotations" / "val.jsonl")
    fixed_labels = read_jsonl(data_root / "annotations" / "test.jsonl")
    clean_dir = data_root / "clean_5tier_disjoint"
    audit = read_json(clean_dir / "AUDIT.json")
    all_sets = [("fixed_id100", "100% ID", data_root / "annotations" / "test.jsonl")]
    for entry in audit["sets"]:
        all_sets.append((entry["name"], entry["tier"], clean_dir / entry["file"]))

    # Fit validation operating points & non-negative fusion strictly on val.jsonl
    val_models = {}
    fusion_records = {}
    pred_cache = {}
    loc_summary = {}

    for bb in TABLE4_BACKBONES:
        for m in ("baseline", "dmma"):
            pdir = out_dir / "predictions" / bb / m
            v_loc = read_jsonl(pdir / "val_local.jsonl")
            _, vl, vy = aligned_predictions(v_loc, val_labels)
            entry = {"wp_local": fit(vl, vy)}
            if (pdir / "val_geq.jsonl").is_file():
                v_geq = read_jsonl(pdir / "val_geq.jsonl")
                _, vg, _ = aligned_predictions(v_geq, val_labels)
                vx = np.column_stack((logit_feature(vl), logit_feature(vg)))
                w = bounded_fit(vx, vy)
                vf = expit(vx @ w[:2] + w[2])
                entry.update(w=w, wp_geq=fit(vg, vy), wp_fusion=fit(vf, vy))
                if m == "dmma":
                    fusion_records[bb] = {
                        "C": 0.01,
                        "w_dmma": float(w[0]),
                        "w_geq": float(w[1]),
                        "intercept": float(w[2]),
                    }
            val_models[bb, m] = entry

            # Override shared fixed_id100 qids inside union predictions with standalone fixed_id100 predictions
            u_loc = {r["qid"]: r for r in read_jsonl(pdir / "union_local.jsonl")}
            f_loc_rows = read_jsonl(pdir / "fixed_id100_local.jsonl")
            u_loc.update({r["qid"]: r for r in f_loc_rows})
            u_geq = None
            if (pdir / "union_geq.jsonl").is_file():
                u_geq = {r["qid"]: r for r in read_jsonl(pdir / "union_geq.jsonl")}
                u_geq.update({r["qid"]: r for r in read_jsonl(pdir / "fixed_id100_geq.jsonl")})
            pred_cache[bb, m] = (u_loc, u_geq)

            # Localization (identical across all 17 splits because all share the exact 320 test positives)
            ev = stage1.evaluate_qvm2_gmr(f_loc_rows, fixed_labels)["brief"]
            loc_summary[bb, m] = {
                "mAP": float(ev["mAP"]),
                "Multi.AP": float(ev["Multi.AP"]),
            }

    # Evaluate all 17 video-disjoint ID/OOD splits
    per_set_rows = []
    for sname, tier, spath in all_sets:
        labels = read_jsonl(spath)
        for bb in TABLE4_BACKBONES:
            rec = {"set": sname, "tier": tier, "backbone": bb}
            for m, tag in (("baseline", "base"), ("dmma", "dmma"), ("dmma", "unigmr")):
                lmap, gmap = pred_cache[bb, m]
                s1_sub = [lmap[r["qid"]] for r in labels]
                aligned, p_loc, y = aligned_predictions(s1_sub, labels)
                vm = val_models[bb, m]
                if tag == "unigmr":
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

    # Aggregate Table 4 rows (per-backbone 17-split mean + 3-backbone macro)
    summary_rows = []
    for bb in TABLE4_BACKBONES:
        sub = [r for r in per_set_rows if r["backbone"] == bb]
        for tag, method_name, loc_m in (
            ("base", "Baseline", "baseline"),
            ("dmma", "+ DMMA", "dmma"),
            ("unigmr", "UniGMR", "dmma"),
        ):
            summary_rows.append({
                "backbone": bb,
                "display": DISPLAY[bb],
                "method": method_name,
                "mAP": round(loc_summary[bb, loc_m]["mAP"], 2),
                "Multi.AP": round(loc_summary[bb, loc_m]["Multi.AP"], 2),
                "N_Acc": round(mean(r[f"{tag}_r90_tnr"] for r in sub), 2),
                "AUROC": round(mean(r[f"{tag}_AUROC"] for r in sub), 2),
                "R85_G1": round(mean(r[f"{tag}_r85_g1"] for r in sub), 2),
                "R90_G1": round(mean(r[f"{tag}_r90_g1"] for r in sub), 2),
                "G_AUC": round(mean(r[f"{tag}_cal_auc"] for r in sub), 2),
            })

    for method_name in ("Baseline", "+ DMMA", "UniGMR"):
        sub = [r for r in summary_rows if r["method"] == method_name]
        summary_rows.append({
            "backbone": "macro",
            "display": "3-Backbone Macro",
            "method": method_name,
            "mAP": round(mean(r["mAP"] for r in sub), 2),
            "Multi.AP": round(mean(r["Multi.AP"] for r in sub), 2),
            "N_Acc": round(mean(r["N_Acc"] for r in sub), 2),
            "AUROC": round(mean(r["AUROC"] for r in sub), 2),
            "R85_G1": round(mean(r["R85_G1"] for r in sub), 2),
            "R90_G1": round(mean(r["R90_G1"] for r in sub), 2),
            "G_AUC": round(mean(r["G_AUC"] for r in sub), 2),
        })

    # Write outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "table4_per_split.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_set_rows[0]))
        w.writeheader()
        w.writerows(per_set_rows)
    with (out_dir / "table4_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        w.writeheader()
        w.writerows(summary_rows)

    md = [
        "# Paper Table 3(a): Open-Domain Generalization on QV-M²-GMR (17 Video-Disjoint ID/OOD Splits, %)",
        "",
        "| Model | Method | mAP ↑ | M.AP ↑ | N-Acc ↑ | G@1 (R90) ↑ | G-AUC ↑ | (R85 G@1) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        md.append(
            f"| {r['display']} | {r['method']} | {r['mAP']:.2f} | {r['Multi.AP']:.2f} | "
            f"{r['N_Acc']:.2f} | {r['R90_G1']:.2f} | {r['G_AUC']:.2f} | {r['R85_G1']:.2f} |"
        )
    (out_dir / "table4.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    verification = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}
    if verify:
        lookup = {(r["backbone"], r["method"].lower().replace("+ ", "")): r for r in summary_rows}
        for (bb, mkey), ref in PAPER_TABLE4.items():
            got = lookup[(bb, mkey)]
            for k, rv in ref.items():
                gv = got[k]
                diff = round(abs(gv - rv), 4)
                verification["checked"] += 1
                verification["max_diff"] = max(verification["max_diff"], diff)
                if diff > 0.02:
                    verification["passed"] = False
                    verification["mismatches"].append({
                        "backbone": bb, "method": mkey, "metric": k,
                        "reproduced": gv, "paper": rv, "diff": diff,
                    })

    result = {
        "table": "Table 4 (QV-M2-GMR, 17 video-disjoint splits)",
        "fusion_weights": fusion_records,
        "rows": summary_rows,
        "verification": verification,
    }
    dump_json(out_dir / "table4.json", result)
    print("\n".join(md), flush=True)
    if verify:
        status = "PASS" if verification["passed"] else "FAIL"
        print(
            f"[Table 4 Verify] {status}: checked {verification['checked']} cells, "
            f"max_diff={verification['max_diff']:.4f}",
            flush=True,
        )
        if not verification["passed"]:
            print("Mismatches:", verification["mismatches"], flush=True)
            sys.exit(1)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=ASSETS / "checkpoints/qvm2")
    parser.add_argument("--data-root", type=Path, default=ASSETS / "data/qvm2_gmr")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "runs/qvm2_table4")
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--jobs-per-device", type=int, default=2)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--backbone", choices=TABLE4_BACKBONES)
    parser.add_argument("--method", choices=("baseline", "dmma"))
    args = parser.parse_args()

    ckpt_root = args.checkpoints.resolve()
    data_root = args.data_root.resolve()
    out_dir = args.output.resolve()

    if args.worker:
        infer_worker(args.backbone, args.method, ckpt_root, data_root, out_dir, args.devices[0], args.skip_existing)
        return

    jobs = [(bb, m) for bb in TABLE4_BACKBONES for m in ("baseline", "dmma")]
    assignments = {d: [] for d in args.devices}
    for idx, job in enumerate(jobs):
        assignments[args.devices[idx % len(args.devices)]].append(job)

    def run_sub(device: str, bb: str, m: str) -> None:
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--worker", "--backbone", bb, "--method", m,
            "--checkpoints", str(ckpt_root),
            "--data-root", str(data_root),
            "--output", str(out_dir),
            "--devices", device,
        ]
        if args.skip_existing:
            cmd.append("--skip-existing")
        subprocess.run(cmd, check=True)

    with ThreadPoolExecutor(max_workers=len(args.devices) * args.jobs_per_device) as pool:
        def lane(device: str, lane_jobs: list[tuple[str, str]]) -> None:
            for bb, m in lane_jobs:
                run_sub(device, bb, m)

        futures = [
            pool.submit(lane, device, djobs[slot::args.jobs_per_device])
            for device, djobs in assignments.items()
            for slot in range(min(len(djobs), args.jobs_per_device))
        ]
        for fut in futures:
            fut.result()

    evaluate_table4(data_root, out_dir, verify=args.verify)


if __name__ == "__main__":
    main()
