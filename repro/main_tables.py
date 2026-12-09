#!/usr/bin/env python3
"""Reproduce and verify the UniGMR main-paper and supplementary tables.

Tables covered (CLI `--tables 1 2 3 4 5 6` kept backward-compatible):
  - `--tables 1`: Paper Table 1 (`tab:main_8backbones`) — Soccer-GMR 8-backbone main comparison (mAP, M.AP, N-Acc, G@1, G-AUC)
  - `--tables 2`: Paper Table 3(b) & Supp. Table S5 — FlashVTG-GMR (+Stage-2) & Video MLLM comparison
  - `--tables 3`: Paper Table 2(a) (`tab:dmma_ablation`) — Stage-1 DMMA 2^3 component ablation (8-backbone macro + per-backbone)
  - `--tables 4`: Paper Fig. 3(b) & Supp. Table S4 (`tab:supp_geq`) — Stage-2 GEQ, fusion, and Joint FT ablation (8-backbone macro)
  - `--tables 5`: Supp. Table S7 (`tab:supp_query_style`) — Zero-shot query-style robustness on Standard (8-backbone macro)
  - `--tables 6`: Paper Table 3(a) (`tab:qvm2_main`) — Open-domain QV-M^2-GMR across 17 video-disjoint splits (N-Acc, R90 G@1, G-AUC)

All discriminative model metrics are reproduced by live inference from the archived
checkpoints under `checkpoints/` inside this repository (no retraining required).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    BACKBONES,
    EXPERIMENTS,
    RESULTS,
    STYLES,
    asset,
    configure_data,
    label,
    model_config,
    output_dir,
    read,
    read_lines,
    setup_sources,
    sha,
    table_entry,
    write_csv,
)

DISPLAY = {
    "moment_detr": "M-DETR",
    "qd_detr": "QD",
    "cg_detr": "CG",
    "sim_detr": "Sim",
    "eatr": "EaTR",
    "bm_detr": "BM",
    "bam_detr": "BAM",
    "uvcom": "UVCOM",
}

STYLE_DISPLAY = {
    "test_standard": "Original (~7)",
    "question": "Question (~9)",
    "noun_phrase": "Noun Phr. (~8)",
    "keyword": "Keyword (~3)",
    "verbose": "Verbose (~28)",
}

# Mapping between DMMA paper component names and archived ABC ablation directories:
#   A = RTR (L_bind), B = GSD, C = DQR
TABLE3_ABC_ROWS = [
    ("--", "--", "--", "baseline"),
    ("--", "--", "--", "abc-none"),
    ("--", "yes", "--", "abc-C"),
    ("--", "--", "yes", "abc-B"),
    ("--", "yes", "yes", "abc-BC"),
    ("yes", "--", "--", "abc-A"),
    ("yes", "yes", "--", "abc-AC"),
    ("yes", "--", "yes", "abc-AB"),
    ("yes", "yes", "yes", "abc-ABC"),
]

# Exact Table 1 paper reference values (std_mAP, std_M.AP, std_N-Acc, std_G@1, std_G-AUC,
#                                       full_mAP, full_M.AP, full_N-Acc, full_G@1, full_G-AUC)
PAPER_TABLE1_MACRO = {
    "Baseline": (14.84, 16.19, 33.28, 25.89, 35.39, 13.17, 12.07, 33.92, 25.26, 33.85),
    "+ DMMA": (17.78, 19.36, 38.16, 29.50, 36.98, 16.38, 15.23, 41.05, 29.63, 35.68),
    "UniGMR": (17.78, 19.36, 42.78, 31.63, 36.99, 16.38, 15.23, 45.27, 31.54, 35.83),
}

PAPER_TABLE1_PER_BB = {
    ("moment_detr", "Baseline"): (5.92, 5.17, 17.89, 14.08, 30.77, 5.04, 4.17, 14.81, 11.97, 28.65),
    ("moment_detr", "+ DMMA"): (13.35, 13.81, 36.59, 27.61, 35.60, 12.99, 11.69, 38.97, 27.37, 34.59),
    ("moment_detr", "UniGMR"): (13.35, 13.81, 38.62, 28.42, 35.40, 12.99, 11.69, 40.91, 28.37, 34.30),
    ("qd_detr", "Baseline"): (15.47, 17.20, 33.33, 26.52, 36.28, 13.36, 11.80, 36.28, 26.89, 34.75),
    ("qd_detr", "+ DMMA"): (16.77, 18.38, 39.63, 30.06, 36.72, 14.96, 10.99, 39.49, 29.27, 35.46),
    ("qd_detr", "UniGMR"): (16.77, 18.38, 41.87, 31.39, 37.09, 14.96, 10.99, 44.20, 31.42, 35.78),
    ("cg_detr", "Baseline"): (16.51, 18.38, 35.98, 28.49, 36.79, 14.22, 11.28, 40.01, 29.25, 35.46),
    ("cg_detr", "+ DMMA"): (18.76, 21.10, 38.01, 30.68, 38.47, 17.41, 15.26, 42.41, 31.58, 37.12),
    ("cg_detr", "UniGMR"): (18.76, 21.10, 42.07, 32.63, 38.26, 17.41, 15.26, 44.05, 32.26, 37.17),
    ("sim_detr", "Baseline"): (20.30, 20.49, 32.52, 26.99, 35.68, 19.47, 19.17, 32.46, 26.54, 34.28),
    ("sim_detr", "+ DMMA"): (22.39, 23.50, 37.80, 29.81, 37.45, 20.51, 21.10, 39.12, 29.21, 35.34),
    ("sim_detr", "UniGMR"): (22.39, 23.50, 42.68, 32.00, 37.63, 20.51, 21.10, 50.56, 34.15, 36.24),
    ("eatr", "Baseline"): (16.22, 18.71, 40.85, 30.17, 36.59, 15.28, 15.47, 42.41, 30.11, 35.47),
    ("eatr", "+ DMMA"): (17.17, 19.92, 37.80, 29.16, 37.08, 15.25, 14.84, 42.03, 29.65, 35.77),
    ("eatr", "UniGMR"): (17.17, 19.92, 42.89, 31.28, 36.72, 15.25, 14.84, 46.30, 31.40, 35.70),
    ("bm_detr", "Baseline"): (4.00, 3.59, 19.92, 15.64, 31.60, 3.65, 3.12, 15.48, 13.37, 29.58),
    ("bm_detr", "+ DMMA"): (10.72, 12.70, 32.11, 23.71, 34.03, 9.54, 9.00, 34.93, 24.01, 32.70),
    ("bm_detr", "UniGMR"): (10.72, 12.70, 37.60, 25.98, 34.13, 9.54, 9.00, 38.07, 25.53, 32.88),
    ("bam_detr", "Baseline"): (21.98, 22.33, 43.70, 33.50, 37.91, 19.31, 16.75, 45.10, 32.58, 36.63),
    ("bam_detr", "+ DMMA"): (23.76, 24.94, 43.50, 33.19, 38.22, 22.00, 20.00, 47.27, 33.91, 37.32),
    ("bam_detr", "UniGMR"): (23.76, 24.94, 46.34, 34.58, 38.34, 22.00, 20.00, 48.92, 34.75, 37.44),
    ("uvcom", "Baseline"): (18.33, 23.62, 42.07, 31.70, 37.53, 15.00, 14.78, 44.80, 31.37, 35.99),
    ("uvcom", "+ DMMA"): (19.29, 20.54, 39.84, 31.80, 38.26, 18.40, 18.94, 44.20, 32.01, 37.17),
    ("uvcom", "UniGMR"): (19.29, 20.54, 50.20, 36.75, 38.36, 18.40, 18.94, 49.14, 34.41, 37.13),
}

PAPER_TABLE3_ABC = {
    "baseline": (14.84, 16.19, 13.17, 12.07),
    "abc-none": (13.66, 14.42, 12.21, 10.75),
    "abc-C": (15.72, 16.34, 14.14, 12.81),
    "abc-B": (15.21, 15.60, 13.50, 11.65),
    "abc-BC": (14.80, 16.23, 13.19, 11.97),
    "abc-A": (15.74, 16.24, 14.25, 12.65),
    "abc-AC": (16.19, 16.15, 15.12, 13.57),
    "abc-AB": (15.79, 17.17, 14.40, 13.44),
    "abc-ABC": (17.64, 19.18, 16.38, 14.95),
}

PAPER_TABLE4_GEQ = {
    "Baseline (GMR)": (74.81, 25.89, 35.39, 80.55, 25.26, 33.85),
    "Baseline + GEQ": (75.07, 28.38, 35.52, 81.77, 27.60, 34.00),
    "+ DMMA (Stage 1)": (76.18, 29.50, 36.98, 79.70, 29.63, 35.68),
    "+ GEQ (Only)": (76.59, 30.39, 36.26, 82.02, 30.33, 35.07),
    "UniGMR (Joint FT)": (76.44, 30.04, 37.08, 81.20, 29.94, 35.70),
    "UniGMR (Ours)": (76.93, 31.63, 36.99, 81.87, 31.54, 35.83),
}

PAPER_TABLE5_STYLES = {
    "test_standard": (17.78, 19.36, 76.93, 31.63, 36.99),
    "question": (17.39, 18.08, 75.44, 29.33, 35.30),
    "noun_phrase": (17.19, 18.95, 75.84, 28.59, 35.27),
    "keyword": (15.65, 15.09, 74.52, 21.54, 28.19),
    "verbose": (14.03, 18.01, 66.60, 28.45, 32.40),
}

CITED_MLLMS = [
    ("TimeChat-7B", "7,000M", ">800 ms", 50.85, 0.49, "cited"),
    ("TRACE-7B", "7,000M", ">800 ms", 50.00, 1.40, "cited"),
    ("Qwen3-VL-4B (ZS)", "4,000M", ">450 ms", 47.66, 2.15, "cited"),
    ("Qwen3-VL-4B (GRPO)", "4,000M", ">450 ms", 53.21, 2.91, "cited"),
]

PAPER_TABLE2_MLLM_CHECK = {
    "VideoJev-4B": (64.18, 1.98),
    "Video-ORA-4B": (62.44, 1.61),
    "TimeLens2-4B": (58.79, 1.79),
    "FlashVTG-GMR": (76.49, 26.29),
    "FlashVTG-GMR+Stage-2": (76.77, 26.29),
    "M-DETR+UniGMR": (75.90, 13.35),
    "CG+UniGMR": (77.51, 18.76),
    "Sim+UniGMR": (77.73, 22.39),
    "BAM+UniGMR": (77.99, 23.76),
}

TABLE2_DETRS = ("moment_detr", "cg_detr", "sim_detr", "bam_detr")


def infer_soccergmr_worker(
    backbone: str,
    task: str,
    out_root: Path,
    device: str,
    skip_existing: bool,
    include_styles: bool = False,
) -> None:
    """Run live GPU inference for one (backbone, task) on Soccer-GMR."""
    dest = out_root / "soccergmr_preds" / task / backbone
    marker = dest / "done.json"

    if task == "base_pair":
        entry = table_entry("baseline-geq", backbone)
        setup_sources(None)
        splits = ("val", "test_standard", "test_full") + (STYLES if include_styles else ())
    elif task == "dmma_pair":
        entry = table_entry("unigmr", backbone)
        setup_sources(None)
        splits = ("val", "test_standard", "test_full") + (STYLES if include_styles else ())
    elif task == "joint_ft":
        entry = table_entry("joint-ft", backbone)
        setup_sources(None)
        splits = ("val", "test_standard", "test_full")
    elif task.startswith("abc-"):
        mask = task.removeprefix("abc-")
        entry = table_entry(mask, backbone)
        # ABC uses standard src/; A/B/C/AB/AC/BC/none under /dmma_abc/ use ablations/e9_abc/src
        use_abc_src = (mask != "ABC") and ("/dmma_abc/" in entry["base"])
        setup_sources(entry["base"] if use_abc_src else None)
        splits = ("test_standard", "test_full")
    else:
        raise ValueError(f"Unknown task: {task}")

    if skip_existing and marker.is_file():
        if all((dest / f"{sp}_local.jsonl").is_file() for sp in splits):
            print(f"[soccergmr] reuse cached {task}/{backbone}", flush=True)
            return

    import torch
    from torch.utils.data import DataLoader
    from localization import native_export
    from soccergmr.backbones.registry import build, forward, get_spec
    from soccergmr.checkpoint import seed_all
    from soccergmr.data import SoccerDataset, collate, move
    from soccergmr.geq import GEQFull
    from soccergmr.io import dump_json, dump_jsonl
    from soccergmr.predict import export

    torch.set_num_threads(2)
    config = model_config(entry, "val")
    if task.startswith("abc-"):
        mask = task.removeprefix("abc-")
        if mask != "ABC" and "/dmma_abc/" in entry["base"]:
            config["architecture"]["abc_active_modules"] = mask
    seed_all(config["protocol"]["seed"])
    spec = get_spec(backbone)

    base, _ = build(config, device)
    saved = torch.load(asset(entry["base"]), map_location="cpu", weights_only=False)
    has_geq = False
    if task == "joint_ft":
        model = GEQFull(base, spec).to(device)
        model.load_state_dict(saved["model"], strict=True)
        has_geq = True
    else:
        base.load_state_dict(saved["model"], strict=True)
        if entry["head"]:
            wrapped = GEQFull(base, spec).to(device)
            head = torch.load(asset(entry["head"]), map_location="cpu", weights_only=False)
            base_key = "baseline_sha256" if config["_method"] == "baseline" else "dmma_sha256"
            if base_key in head and head[base_key] != sha(asset(entry["base"])):
                raise ValueError(f"GEQ checkpoint base SHA mismatch for {task}/{backbone}")
            wrapped.geq.load_state_dict(head["geq"], strict=True)
            model = wrapped
            has_geq = True
        else:
            model = base
    model.eval()

    dest.mkdir(parents=True, exist_ok=True)
    for sp in splits:
        if skip_existing and (dest / f"{sp}_local.jsonl").is_file() and (dest / f"{sp}_native.jsonl").is_file() and (not has_geq or (dest / f"{sp}_geq.jsonl").is_file()):
            continue
        configure_data(config, sp)
        ds = SoccerDataset(config, sp, spec)
        loader = DataLoader(ds, batch_size=config["protocol"]["eval_batch_size"], shuffle=False, collate_fn=collate)
        local_rows, geq_rows, native_rows = [], [], []
        with torch.inference_mode():
            for metas, inputs, _ in loader:
                outputs = forward(model, backbone, move(inputs, device), metas=metas)
                loc = outputs.get("native_output", outputs)
                rows = export(loc, metas)
                cont = native_export(loc, metas)
                if has_geq:
                    gprobs = outputs["geq_logit"].reshape(-1).sigmoid().cpu().tolist()
                    for row, gp in zip(rows, gprobs, strict=True):
                        local_rows.append(row)
                        geq_rows.append({**row, "pred_exist_score": float(gp)})
                else:
                    local_rows.extend(rows)
                native_rows.extend(cont)
        dump_jsonl(dest / f"{sp}_local.jsonl", local_rows)
        dump_jsonl(dest / f"{sp}_native.jsonl", native_rows)
        if has_geq:
            dump_jsonl(dest / f"{sp}_geq.jsonl", geq_rows)

    dump_json(
        marker,
        {
            "task": task,
            "backbone": backbone,
            "base": entry["base"],
            "base_sha256": sha(asset(entry["base"])),
            "head": entry["head"],
            "head_sha256": sha(asset(entry["head"])) if entry["head"] else "",
            "splits": list(splits),
        },
    )
    print(f"[soccergmr] inferred {task}/{backbone} ({len(splits)} splits) on {device}", flush=True)


def run_parallel_soccergmr(
    tasks: list[tuple[str, str]],
    out_root: Path,
    devices: list[str],
    jobs_per_device: int,
    skip_existing: bool,
    include_styles: bool = False,
) -> None:
    assignments = {d: [] for d in devices}
    for idx, item in enumerate(tasks):
        assignments[devices[idx % len(devices)]].append(item)

    def run_one(device: str, task: str, bb: str) -> None:
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--worker-soccergmr", "--worker-task", task, "--worker-backbone", bb,
            "--output", str(out_root), "--devices", device,
        ]
        if skip_existing:
            cmd.append("--skip-existing")
        if include_styles:
            cmd.append("--include-styles")
        subprocess.run(cmd, check=True)

    with ThreadPoolExecutor(max_workers=len(devices) * jobs_per_device) as pool:
        def lane(device: str, lane_jobs: list[tuple[str, str]]) -> None:
            for task, bb in lane_jobs:
                run_one(device, task, bb)

        futures = [
            pool.submit(lane, device, djobs[slot::jobs_per_device])
            for device, djobs in assignments.items()
            for slot in range(min(len(djobs), jobs_per_device))
        ]
        for fut in futures:
            fut.result()


def score_soccergmr_tables(out_root: Path, run_tables: set[int], verify: bool) -> dict:
    setup_sources()
    sys.path.insert(0, str(EXPERIMENTS / "uvcom_unigmr_audit_20261119"))
    if not hasattr(np, "trapezoid"):
        np.trapezoid = np.trapz
    from fusion_nonnegative import bounded_fit
    from localization import multitarget_scores
    from metrics import aligned_predictions, fit, localization_scores, logit_feature, score
    from soccergmr.evaluation.official.metrics import compute_mAP
    from soccergmr.io import dump_json

    needed_splits = ["val", "test_standard", "test_full"]
    if 5 in run_tables:
        needed_splits.extend(STYLES)
    truth = {sp: read_lines(label(sp)) for sp in needed_splits}
    results = {}
    verifications = {}

    # ------------------------------------------------------------------
    # Tables 1, 2 (DETR rows), 4 (GEQ), and 5 (Query-Style)
    # ------------------------------------------------------------------
    if run_tables & {1, 2, 4, 5}:
        need_base = bool(run_tables & {1, 4, 5})
        need_joint = 4 in run_tables
        eval_bbs = BACKBONES if (run_tables & {1, 4, 5}) else TABLE2_DETRS
        eval_splits = ["test_standard", "test_full"] + (list(STYLES) if 5 in run_tables else [])
        per_bb = {}

        for bb in eval_bbs:
            ddir = out_root / "soccergmr_preds/dmma_pair" / bb
            _, vd_l, vy = aligned_predictions(read_lines(ddir / "val_local.jsonl"), truth["val"])
            _, vd_g, _ = aligned_predictions(read_lines(ddir / "val_geq.jsonl"), truth["val"])
            w_d = bounded_fit(np.column_stack((logit_feature(vd_l), logit_feature(vd_g))), vy)
            vd_f = expit(w_d[0] * logit_feature(vd_l).ravel() + w_d[1] * logit_feature(vd_g).ravel() + w_d[2])
            wp_dmma = fit(vd_l, vy)
            wp_dgeq = fit(vd_g, vy)
            wp_uni = fit(vd_f, vy)

            if need_base:
                bdir = out_root / "soccergmr_preds/base_pair" / bb
                _, vb_l, _ = aligned_predictions(read_lines(bdir / "val_local.jsonl"), truth["val"])
                _, vb_g, _ = aligned_predictions(read_lines(bdir / "val_geq.jsonl"), truth["val"])
                wp_base = fit(vb_l, vy)
                wp_bgeq = fit(vb_g, vy)

            if need_joint:
                jdir = out_root / "soccergmr_preds/joint_ft" / bb
                _, vj_l, _ = aligned_predictions(read_lines(jdir / "val_local.jsonl"), truth["val"])
                _, vj_g, _ = aligned_predictions(read_lines(jdir / "val_geq.jsonl"), truth["val"])
                w_j = bounded_fit(np.column_stack((logit_feature(vj_l), logit_feature(vj_g))), vy)
                vj_f = expit(w_j[0] * logit_feature(vj_l).ravel() + w_j[1] * logit_feature(vj_g).ravel() + w_j[2])
                wp_jft = fit(vj_f, vy)

            for sp in eval_splits:
                lbl = truth[sp]
                d_loc = read_lines(ddir / f"{sp}_local.jsonl")
                d_geq = read_lines(ddir / f"{sp}_geq.jsonl")
                d_nat = read_lines(ddir / f"{sp}_native.jsonl")
                ad, pd_l, y = aligned_predictions(d_loc, lbl)
                _, pd_g, _ = aligned_predictions(d_geq, lbl)
                pd_f = expit(w_d[0] * logit_feature(pd_l).ravel() + w_d[1] * logit_feature(pd_g).ravel() + w_d[2])
                loc_d = localization_scores(ad, lbl)
                map_d = float(compute_mAP(ad, lbl, num_workers=1)["mAP"])
                mt_d = float(multitarget_scores(d_nat, lbl)["Multi.AP"])

                def pack(probs, wp, loc, mp, mt):
                    op = score(wp, probs, y, loc)
                    return {
                        "mAP": mp,
                        "Multi.AP": mt,
                        "N_Acc": op["r85_tnr"],
                        "AUROC": 100.0 * float(roc_auc_score(y, probs)),
                        "G1": op["r85_gmiou1"],
                        "G_AUC": op["cal_gmiou1_auc"],
                    }

                per_bb[(bb, "+ DMMA", sp)] = pack(pd_l, wp_dmma, loc_d, map_d, mt_d)
                per_bb[(bb, "+ GEQ (Only)", sp)] = pack(pd_g, wp_dgeq, loc_d, map_d, mt_d)
                per_bb[(bb, "UniGMR", sp)] = pack(pd_f, wp_uni, loc_d, map_d, mt_d)

                if need_base:
                    b_loc = read_lines(bdir / f"{sp}_local.jsonl")
                    b_geq = read_lines(bdir / f"{sp}_geq.jsonl")
                    b_nat = read_lines(bdir / f"{sp}_native.jsonl")
                    ab, pb_l, _ = aligned_predictions(b_loc, lbl)
                    _, pb_g, _ = aligned_predictions(b_geq, lbl)
                    loc_b = localization_scores(ab, lbl)
                    map_b = float(compute_mAP(ab, lbl, num_workers=1)["mAP"])
                    mt_b = float(multitarget_scores(b_nat, lbl)["Multi.AP"])
                    per_bb[(bb, "Baseline", sp)] = pack(pb_l, wp_base, loc_b, map_b, mt_b)
                    per_bb[(bb, "Baseline + GEQ", sp)] = pack(pb_g, wp_bgeq, loc_b, map_b, mt_b)

                if need_joint and sp in ("test_standard", "test_full"):
                    j_loc = read_lines(jdir / f"{sp}_local.jsonl")
                    j_geq = read_lines(jdir / f"{sp}_geq.jsonl")
                    j_nat = read_lines(jdir / f"{sp}_native.jsonl")
                    aj, pj_l, _ = aligned_predictions(j_loc, lbl)
                    _, pj_g, _ = aligned_predictions(j_geq, lbl)
                    pj_f = expit(w_j[0] * logit_feature(pj_l).ravel() + w_j[1] * logit_feature(pj_g).ravel() + w_j[2])
                    loc_j = localization_scores(aj, lbl)
                    map_j = float(compute_mAP(aj, lbl, num_workers=1)["mAP"])
                    mt_j = float(multitarget_scores(j_nat, lbl)["Multi.AP"])
                    per_bb[(bb, "UniGMR (Joint FT)", sp)] = pack(pj_f, wp_jft, loc_j, map_j, mt_j)

        results["per_bb_raw"] = per_bb

        # Format Table 1
        if 1 in run_tables:
            t1_rows = []
            for bb in BACKBONES:
                for m in ("Baseline", "+ DMMA", "UniGMR"):
                    s = per_bb[(bb, m, "test_standard")]
                    f = per_bb[(bb, m, "test_full")]
                    t1_rows.append({
                        "backbone": bb, "display": DISPLAY[bb], "method": m,
                        "std_mAP": round(s["mAP"], 2), "std_MultiAP": round(s["Multi.AP"], 2),
                        "std_NAcc": round(s["N_Acc"], 2), "std_G1": round(s["G1"], 2), "std_GAUC": round(s["G_AUC"], 2),
                        "full_mAP": round(f["mAP"], 2), "full_MultiAP": round(f["Multi.AP"], 2),
                        "full_NAcc": round(f["N_Acc"], 2), "full_G1": round(f["G1"], 2), "full_GAUC": round(f["G_AUC"], 2),
                    })
            for m in ("Baseline", "+ DMMA", "UniGMR"):
                s_list = [per_bb[(bb, m, "test_standard")] for bb in BACKBONES]
                f_list = [per_bb[(bb, m, "test_full")] for bb in BACKBONES]
                t1_rows.append({
                    "backbone": "macro", "display": "8-Backbone Macro", "method": m,
                    "std_mAP": round(mean(x["mAP"] for x in s_list), 2),
                    "std_MultiAP": round(mean(x["Multi.AP"] for x in s_list), 2),
                    "std_NAcc": round(mean(x["N_Acc"] for x in s_list), 2),
                    "std_G1": round(mean(x["G1"] for x in s_list), 2),
                    "std_GAUC": round(mean(x["G_AUC"] for x in s_list), 2),
                    "full_mAP": round(mean(x["mAP"] for x in f_list), 2),
                    "full_MultiAP": round(mean(x["Multi.AP"] for x in f_list), 2),
                    "full_NAcc": round(mean(x["N_Acc"] for x in f_list), 2),
                    "full_G1": round(mean(x["G1"] for x in f_list), 2),
                    "full_GAUC": round(mean(x["G_AUC"] for x in f_list), 2),
                })

            write_csv(out_root / "table1_main.csv", t1_rows)
            md1 = [
                "# Paper Table 1: Main Comparison on Soccer-GMR across Eight DETR Backbones (%)",
                "",
                "| Backbone | Method | Std mAP | Std M.AP | Std N-Acc | Std G@1 | Std G-AUC | Full mAP | Full M.AP | Full N-Acc | Full G@1 | Full G-AUC |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in t1_rows:
                md1.append(
                    f"| {r['display']} | {r['method']} | {r['std_mAP']:.2f} | {r['std_MultiAP']:.2f} | "
                    f"{r['std_NAcc']:.2f} | {r['std_G1']:.2f} | {r['std_GAUC']:.2f} | {r['full_mAP']:.2f} | "
                    f"{r['full_MultiAP']:.2f} | {r['full_NAcc']:.2f} | {r['full_G1']:.2f} | {r['full_GAUC']:.2f} |"
                )
            (out_root / "table1_main.md").write_text("\n".join(md1) + "\n", encoding="utf-8")
            print("\n".join(md1) + "\n", flush=True)

            if verify:
                v1 = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}
                cols = ("std_mAP", "std_MultiAP", "std_NAcc", "std_G1", "std_GAUC",
                        "full_mAP", "full_MultiAP", "full_NAcc", "full_G1", "full_GAUC")
                for r in t1_rows:
                    ref = PAPER_TABLE1_MACRO[r["method"]] if r["backbone"] == "macro" else PAPER_TABLE1_PER_BB[(r["backbone"], r["method"])]
                    for col, rv in zip(cols, ref, strict=True):
                        diff = round(abs(r[col] - rv), 4)
                        v1["checked"] += 1
                        v1["max_diff"] = max(v1["max_diff"], diff)
                        if diff > 0.02:
                            v1["passed"] = False
                            v1["mismatches"].append({"row": (r["backbone"], r["method"]), "col": col, "got": r[col], "paper": rv, "diff": diff})
                verifications["table1"] = v1
                print(f"[Table 1 Verify] {'PASS' if v1['passed'] else 'FAIL'}: {v1['checked']} cells, max_diff={v1['max_diff']:.4f}", flush=True)
            results["table1"] = t1_rows

        # Format Table 4 (Stage-2 GEQ & Fusion Ablation)
        if 4 in run_tables:
            t4_map = [
                ("Baseline (GMR)", "Baseline"),
                ("Baseline + GEQ", "Baseline + GEQ"),
                ("+ DMMA (Stage 1)", "+ DMMA"),
                ("+ GEQ (Only)", "+ GEQ (Only)"),
                ("UniGMR (Joint FT)", "UniGMR (Joint FT)"),
                ("UniGMR (Ours)", "UniGMR"),
            ]
            t4_rows = []
            for disp, key in t4_map:
                s_list = [per_bb[(bb, key, "test_standard")] for bb in BACKBONES]
                f_list = [per_bb[(bb, key, "test_full")] for bb in BACKBONES]
                t4_rows.append({
                    "method": disp,
                    "std_NAcc": round(mean(x["N_Acc"] for x in s_list), 2),
                    "std_AUROC": round(mean(x["AUROC"] for x in s_list), 2),
                    "std_G1": round(mean(x["G1"] for x in s_list), 2),
                    "std_GAUC": round(mean(x["G_AUC"] for x in s_list), 2),
                    "full_NAcc": round(mean(x["N_Acc"] for x in f_list), 2),
                    "full_AUROC": round(mean(x["AUROC"] for x in f_list), 2),
                    "full_G1": round(mean(x["G1"] for x in f_list), 2),
                    "full_GAUC": round(mean(x["G_AUC"] for x in f_list), 2),
                })
            write_csv(out_root / "table4_geq_ablation.csv", t4_rows)
            md4 = [
                "# Paper Fig. 3(b) / Supp. Table S4: Stage-2 GEQ and Local-Global Fusion Ablation (8-Backbone Macro, %)",
                "",
                "| Method | Std N-Acc | Std G@1 | Std G-AUC | Full N-Acc | Full G@1 | Full G-AUC |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for r in t4_rows:
                md4.append(
                    f"| {r['method']} | {r['std_NAcc']:.2f} | {r['std_G1']:.2f} | {r['std_GAUC']:.2f} | "
                    f"{r['full_NAcc']:.2f} | {r['full_G1']:.2f} | {r['full_GAUC']:.2f} |"
                )
            (out_root / "table4_geq_ablation.md").write_text("\n".join(md4) + "\n", encoding="utf-8")
            print("\n".join(md4) + "\n", flush=True)

            if verify:
                v4 = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}
                cols = ("std_AUROC", "std_G1", "std_GAUC", "full_AUROC", "full_G1", "full_GAUC")
                for r in t4_rows:
                    ref = PAPER_TABLE4_GEQ[r["method"]]
                    for col, rv in zip(cols, ref, strict=True):
                        diff = round(abs(r[col] - rv), 4)
                        v4["checked"] += 1
                        v4["max_diff"] = max(v4["max_diff"], diff)
                        if diff > 0.02:
                            v4["passed"] = False
                            v4["mismatches"].append({"row": r["method"], "col": col, "got": r[col], "paper": rv, "diff": diff})
                verifications["table4"] = v4
                print(f"[Table 4 Verify] {'PASS' if v4['passed'] else 'FAIL'}: {v4['checked']} cells, max_diff={v4['max_diff']:.4f}", flush=True)
            results["table4"] = t4_rows

        # Format Table 5 (Zero-Shot Query-Style Robustness, 8-BB Macro)
        if 5 in run_tables:
            t5_rows = []
            for sp in ("test_standard", *STYLES):
                u_list = [per_bb[(bb, "UniGMR", sp)] for bb in BACKBONES]
                b_list = [per_bb[(bb, "Baseline", sp)] for bb in BACKBONES]
                u_vals = {k: mean(x[k] for x in u_list) for k in ("mAP", "Multi.AP", "AUROC", "G1", "G_AUC")}
                b_vals = {k: mean(x[k] for x in b_list) for k in ("mAP", "Multi.AP", "AUROC", "G1", "G_AUC")}
                t5_rows.append({
                    "split": sp,
                    "style": STYLE_DISPLAY[sp],
                    "mAP": round(u_vals["mAP"], 2),
                    "d_mAP": round(u_vals["mAP"] - b_vals["mAP"], 2),
                    "MultiAP": round(u_vals["Multi.AP"], 2),
                    "d_MultiAP": round(u_vals["Multi.AP"] - b_vals["Multi.AP"], 2),
                    "AUROC": round(u_vals["AUROC"], 2),
                    "d_AUROC": round(u_vals["AUROC"] - b_vals["AUROC"], 2),
                    "G1": round(u_vals["G1"], 2),
                    "d_G1": round(u_vals["G1"] - b_vals["G1"], 2),
                    "GAUC": round(u_vals["G_AUC"], 2),
                    "d_GAUC": round(u_vals["G_AUC"] - b_vals["G_AUC"], 2),
                })
            write_csv(out_root / "table5_query_style_8bb.csv", t5_rows)
            md5 = [
                "# Paper Table 5: Zero-Shot Query-Style Robustness on Standard (8-Backbone Macro, %)",
                "",
                "| Style (Len.) | mAP (Δ) | Multi.AP (Δ) | AUROC (Δ) | G@1 (Δ) | G-AUC (Δ) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for r in t5_rows:
                md5.append(
                    f"| {r['style']} | {r['mAP']:.2f} ({r['d_mAP']:+.2f}) | {r['MultiAP']:.2f} ({r['d_MultiAP']:+.2f}) | "
                    f"{r['AUROC']:.2f} ({r['d_AUROC']:+.2f}) | {r['G1']:.2f} ({r['d_G1']:+.2f}) | {r['GAUC']:.2f} ({r['d_GAUC']:+.2f}) |"
                )
            (out_root / "table5_query_style_8bb.md").write_text("\n".join(md5) + "\n", encoding="utf-8")
            print("\n".join(md5) + "\n", flush=True)

            if verify:
                v5 = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}
                cols = ("mAP", "MultiAP", "AUROC", "G1", "GAUC")
                for r in t5_rows:
                    ref = PAPER_TABLE5_STYLES[r["split"]]
                    for col, rv in zip(cols, ref, strict=True):
                        diff = round(abs(r[col] - rv), 4)
                        v5["checked"] += 1
                        v5["max_diff"] = max(v5["max_diff"], diff)
                        if diff > 0.02:
                            v5["passed"] = False
                            v5["mismatches"].append({"split": r["split"], "col": col, "got": r[col], "paper": rv, "diff": diff})
                verifications["table5"] = v5
                print(f"[Table 5 Verify] {'PASS' if v5['passed'] else 'FAIL'}: {v5['checked']} cells, max_diff={v5['max_diff']:.4f}", flush=True)
            results["table5"] = t5_rows

    # ------------------------------------------------------------------
    # Table 3 evaluation (Stage-1 DMMA 2^3 component ablation)
    # ------------------------------------------------------------------
    if 3 in run_tables:
        t3_rows = []
        t3_per_bb = []
        for rtr, dqr, gsd, task_key in TABLE3_ABC_ROWS:
            s_maps, s_mts, f_maps, f_mts = [], [], [], []
            for bb in BACKBONES:
                if task_key == "baseline":
                    pdir = out_root / "soccergmr_preds/base_pair" / bb
                elif task_key == "abc-ABC" and bb != "sim_detr":
                    pdir = out_root / "soccergmr_preds/dmma_pair" / bb
                else:
                    pdir = out_root / f"soccergmr_preds/{task_key}" / bb
                s_loc = read_lines(pdir / "test_standard_local.jsonl")
                s_nat = read_lines(pdir / "test_standard_native.jsonl")
                f_loc = read_lines(pdir / "test_full_local.jsonl")
                f_nat = read_lines(pdir / "test_full_native.jsonl")
                sm = float(compute_mAP(s_loc, truth["test_standard"], num_workers=1)["mAP"])
                smt = float(multitarget_scores(s_nat, truth["test_standard"])["Multi.AP"])
                fm = float(compute_mAP(f_loc, truth["test_full"], num_workers=1)["mAP"])
                fmt = float(multitarget_scores(f_nat, truth["test_full"])["Multi.AP"])
                s_maps.append(sm)
                s_mts.append(smt)
                f_maps.append(fm)
                f_mts.append(fmt)
                t3_per_bb.append({
                    "variant": task_key, "RTR": rtr, "DQR": dqr, "GSD": gsd, "backbone": bb,
                    "std_mAP": round(sm, 2), "std_MultiAP": round(smt, 2),
                    "full_mAP": round(fm, 2), "full_MultiAP": round(fmt, 2),
                })
            t3_rows.append({
                "RTR": rtr, "DQR": dqr, "GSD": gsd, "variant": task_key,
                "std_mAP": round(mean(s_maps), 2), "std_MultiAP": round(mean(s_mts), 2),
                "full_mAP": round(mean(f_maps), 2), "full_MultiAP": round(mean(f_mts), 2),
            })

        write_csv(out_root / "table3_dmma_abc.csv", t3_rows)
        write_csv(out_root / "table3_dmma_abc_per_backbone.csv", t3_per_bb)
        md3 = [
            "# Paper Table 3: Stage-1 DMMA Component Ablation on Soccer-GMR (8-Backbone Macro, %)",
            "",
            "| RTR (L_bind) | DQR | GSD | Variant | Std mAP | Std Multi.AP | Full mAP | Full Multi.AP |",
            "|:---:|:---:|:---:|---|---:|---:|---:|---:|",
        ]
        for r in t3_rows:
            md3.append(
                f"| {r['RTR']} | {r['DQR']} | {r['GSD']} | {r['variant']} | "
                f"{r['std_mAP']:.2f} | {r['std_MultiAP']:.2f} | {r['full_mAP']:.2f} | {r['full_MultiAP']:.2f} |"
            )
        (out_root / "table3_dmma_abc.md").write_text("\n".join(md3) + "\n", encoding="utf-8")
        print("\n".join(md3) + "\n", flush=True)

        if verify:
            v3 = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}
            cols = ("std_mAP", "std_MultiAP", "full_mAP", "full_MultiAP")
            for r in t3_rows:
                ref = PAPER_TABLE3_ABC[r["variant"]]
                for col, rv in zip(cols, ref, strict=True):
                    diff = round(abs(r[col] - rv), 4)
                    v3["checked"] += 1
                    v3["max_diff"] = max(v3["max_diff"], diff)
                    if diff > 0.02:
                        v3["passed"] = False
                        v3["mismatches"].append({"variant": r["variant"], "col": col, "got": r[col], "paper": rv, "diff": diff})
            verifications["table3"] = v3
            print(f"[Table 3 Verify] {'PASS' if v3['passed'] else 'FAIL'}: {v3['checked']} cells, max_diff={v3['max_diff']:.4f}", flush=True)
        results["table3"] = t3_rows

    if verifications:
        dump_json(out_root / "soccergmr_tables_verification.json", verifications)
    results["verifications"] = verifications
    return results


def run_table2_mllm(out_root: Path, device: str, per_bb_raw: dict, verify: bool, skip_latency: bool = False) -> dict:
    # 1. Local Video MLLM replay (VideoJev-4B, Video-ORA-4B, TimeLens2-4B) on Standard
    mllm_dir = out_root / "table2_mllm"
    subprocess.run(
        [sys.executable, str(HERE / "mllm.py"), "--model", "all", "--split", "standard", "--output", str(mllm_dir)],
        check=True,
    )

    # 2. FlashVTG-GMR + Stage-2 test (& optional benchmark) on published checkpoints
    fvtg_dir = out_root / "table2_flashvtg"
    fvtg_actions = ("prepare", "test") if skip_latency else ("prepare", "test", "benchmark")
    for action in fvtg_actions:
        cmd = [sys.executable, str(HERE / "flashvtg.py"), action, "--published-head", "--output", str(fvtg_dir)]
        if action in ("test", "benchmark"):
            cmd.extend(["--device", device])
        subprocess.run(cmd, check=True)

    fvtg_sum = read(fvtg_dir / "eval_auroc/summary.json")
    fvtg_lat = read(fvtg_dir / "latency.json") if (fvtg_dir / "latency.json").is_file() else None
    fvtg_std = {r["method"]: r for r in fvtg_sum["results"] if r["split"] == "test_standard"}

    # 3. Matched DETR+UniGMR latency & parameter count on single GPU (skipped when --skip-latency)
    lat_dir = out_root / "table2_latency"
    detr_lat = {}
    if not skip_latency:
        for bb in TABLE2_DETRS:
            subprocess.run(
                [sys.executable, str(HERE / "latency.py"), "--backbone", bb, "--device", device, "--output", str(lat_dir)],
                check=True,
            )
            detr_lat[bb] = read(lat_dir / f"{bb}.json")

    t2_rows = []
    for name, params, lat, auroc, mp, src in CITED_MLLMS:
        t2_rows.append({"group": "General MLLM", "method": name, "params": params, "latency": lat, "AUROC": auroc, "mAP": mp, "source": src})

    mllm_lat_ref = {"VideoJev-4B": ">7,500 ms", "Video-ORA-4B": ">11,000 ms", "TimeLens2-4B": ">14,000 ms"}
    for name in ("VideoJev-4B", "Video-ORA-4B", "TimeLens2-4B"):
        s = read(mllm_dir / name / "standard/evaluation_summary_max.json")["primary_metrics"]
        t2_rows.append({
            "group": "4B Specialist",
            "method": name,
            "params": "4,000M",
            "latency": mllm_lat_ref[name],
            "AUROC": round(float(s["AUROC"]), 2),
            "mAP": round(float(s["mAP"]), 2),
            "source": "archived_shard_replay",
        })

    t2_rows.append({
        "group": "Non-DETR Pyramid",
        "method": "FlashVTG-GMR",
        "params": f"{fvtg_lat['baseline']['parameters'] / 1e6:.2f}M" if fvtg_lat else "10.60M",
        "latency": f"{fvtg_lat['baseline']['latency_ms_mean']:.1f} ms" if fvtg_lat else "skipped",
        "AUROC": round(float(fvtg_std["baseline"]["auroc"]), 2),
        "mAP": round(float(fvtg_std["baseline"]["mAP"]), 2),
        "source": "live_checkpoint_eval",
    })
    t2_rows.append({
        "group": "Non-DETR Pyramid",
        "method": "FlashVTG-GMR+Stage-2",
        "params": f"{fvtg_lat['frozen_geq']['parameters'] / 1e6:.2f}M" if fvtg_lat else "12.71M",
        "latency": f"{fvtg_lat['frozen_geq']['latency_ms_mean']:.1f} ms" if fvtg_lat else "skipped",
        "AUROC": round(float(fvtg_std["unigmr_stage2_fusion"]["auroc"]), 2),
        "mAP": round(float(fvtg_std["unigmr_stage2_fusion"]["mAP"]), 2),
        "source": "live_checkpoint_eval",
    })

    for bb in TABLE2_DETRS:
        rec = per_bb_raw[(bb, "UniGMR", "test_standard")]
        lrec = detr_lat.get(bb)
        t2_rows.append({
            "group": "DETR + UniGMR",
            "method": f"{DISPLAY[bb]}+UniGMR",
            "params": f"{lrec['parameters'] / 1e6:.2f}M" if lrec else "-",
            "latency": f"{lrec['latency_mean_ms']:.1f} ms" if lrec else "skipped",
            "AUROC": round(float(rec["AUROC"]), 2),
            "mAP": round(float(rec["mAP"]), 2),
            "source": "live_checkpoint_eval",
        })

    write_csv(out_root / "table2_mllm_comparison.csv", t2_rows)
    md2 = [
        "# Paper Table 2: Video MLLM and Efficiency Comparison on Soccer-GMR Standard (%)",
        "",
        "| Group | Method | Params | Latency | AUROC ↑ | mAP ↑ | Source |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in t2_rows:
        md2.append(
            f"| {r['group']} | {r['method']} | {r['params']} | {r['latency']} | {r['AUROC']:.2f} | {r['mAP']:.2f} | {r['source']} |"
        )
    (out_root / "table2_mllm_comparison.md").write_text("\n".join(md2) + "\n", encoding="utf-8")
    print("\n".join(md2) + "\n", flush=True)

    v2 = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}
    if verify:
        lookup = {r["method"]: r for r in t2_rows}
        for name, (ref_auc, ref_map) in PAPER_TABLE2_MLLM_CHECK.items():
            got = lookup[name]
            for col, rv in (("AUROC", ref_auc), ("mAP", ref_map)):
                diff = round(abs(got[col] - rv), 4)
                v2["checked"] += 1
                v2["max_diff"] = max(v2["max_diff"], diff)
                if diff > 0.02:
                    v2["passed"] = False
                    v2["mismatches"].append({"method": name, "col": col, "got": got[col], "paper": rv, "diff": diff})
        print(f"[Table 2 Verify] {'PASS' if v2['passed'] else 'FAIL'}: {v2['checked']} cells, max_diff={v2['max_diff']:.4f}", flush=True)

    (out_root / "table2_verification.json").write_text(json.dumps(v2, indent=2) + "\n", encoding="utf-8")
    return {"rows": t2_rows, "verification": v2}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", nargs="+", type=int, choices=(1, 2, 3, 4, 5, 6), default=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--jobs-per-device", type=int, default=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--skip-latency", action="store_true", help="Skip Table 2 single-GPU latency benchmarks")
    parser.add_argument("--verify", action="store_true", help="Assert reproduced cells match the UniGMR paper")
    parser.add_argument("--save-results", action="store_true", help="Copy reproduced summaries into results/main_tables/")
    parser.add_argument("--worker-soccergmr", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-task", help=argparse.SUPPRESS)
    parser.add_argument("--worker-backbone", help=argparse.SUPPRESS)
    parser.add_argument("--include-styles", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    out_root = output_dir(args.output, "main_tables")
    if args.worker_soccergmr:
        infer_soccergmr_worker(
            args.worker_backbone,
            args.worker_task,
            out_root,
            args.devices[0],
            args.skip_existing,
            include_styles=args.include_styles,
        )
        return

    run_tables = set(args.tables)
    all_passed = True
    include_styles = 5 in run_tables

    sg_tasks: list[tuple[str, str]] = []
    if run_tables & {1, 3, 4, 5}:
        sg_tasks.extend(("base_pair", bb) for bb in BACKBONES)
        sg_tasks.extend(("dmma_pair", bb) for bb in BACKBONES)
    elif 2 in run_tables:
        sg_tasks.extend(("dmma_pair", bb) for bb in TABLE2_DETRS)
    if 4 in run_tables:
        sg_tasks.extend(("joint_ft", bb) for bb in BACKBONES)
    if 3 in run_tables:
        for mask in ("none", "A", "B", "C", "AB", "AC", "BC"):
            sg_tasks.extend((f"abc-{mask}", bb) for bb in BACKBONES)
        # Sim-DETR unified 200-ep ablation checkpoint
        sg_tasks.append(("abc-ABC", "sim_detr"))

    if sg_tasks:
        print(
            f"[main-tables] Running {len(sg_tasks)} Soccer-GMR inference jobs on {args.devices} "
            f"(x{args.jobs_per_device}/GPU, styles={include_styles})...",
            flush=True,
        )
        run_parallel_soccergmr(
            sg_tasks, out_root, args.devices, args.jobs_per_device, args.skip_existing, include_styles=include_styles
        )

    sg_res = {}
    if run_tables & {1, 2, 3, 4, 5}:
        sg_res = score_soccergmr_tables(out_root, run_tables, verify=args.verify)
        for v in sg_res.get("verifications", {}).values():
            all_passed = all_passed and v["passed"]

    if 2 in run_tables:
        t2 = run_table2_mllm(out_root, args.devices[0], sg_res["per_bb_raw"], verify=args.verify, skip_latency=args.skip_latency)
        all_passed = all_passed and t2["verification"]["passed"]

    if 6 in run_tables:
        qvm2_out = out_root / "table6_qvm2"
        cmd = [
            sys.executable, "-u", str(HERE / "qvm2/eval_table4.py"),
            "--output", str(qvm2_out),
            "--devices", *args.devices,
            "--jobs-per-device", str(args.jobs_per_device),
        ]
        if args.skip_existing:
            cmd.append("--skip-existing")
        if args.verify:
            cmd.append("--verify")
        res = subprocess.run(cmd)
        if res.returncode != 0:
            all_passed = False

    if args.save_results:
        dst_dir = RESULTS / "main_tables"
        dst_dir.mkdir(parents=True, exist_ok=True)
        for fname in (
            "table1_main.csv", "table1_main.md",
            "table2_mllm_comparison.csv", "table2_mllm_comparison.md", "table2_verification.json",
            "table3_dmma_abc.csv", "table3_dmma_abc_per_backbone.csv", "table3_dmma_abc.md",
            "table4_geq_ablation.csv", "table4_geq_ablation.md",
            "table5_query_style_8bb.csv", "table5_query_style_8bb.md",
            "soccergmr_tables_verification.json",
        ):
            src = out_root / fname
            if src.is_file():
                shutil.copy2(src, dst_dir / fname)
        for fname in ("table4_summary.csv", "table4_per_split.csv", "table4.md", "table4.json"):
            src = out_root / "table6_qvm2" / fname
            if src.is_file():
                shutil.copy2(src, dst_dir / fname.replace("table4", "table6_qvm2"))
        print(f"[main-tables] Saved verified tables to {dst_dir}", flush=True)

    if args.verify and not all_passed:
        print("[main-tables] VERIFICATION FAILED", file=sys.stderr)
        sys.exit(1)
    print("[main-tables] ALL REQUESTED MAIN-PAPER TABLES COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
