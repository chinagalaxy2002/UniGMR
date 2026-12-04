#!/usr/bin/env python3
"""Reproduce and verify key appendix tables of the UniGMR paper from checkpoints/.

Tables covered:
  - Table 8     (`tab:supp_cv`): 5-fold video-grouped validation CV sweep over L2 regularization C
  - Table 9     (`tab:supp_weights`): Validation-fitted local-global fusion weights (C=0.01)
  - Table 12    (`tab:r1_decouple`): Decoupling L_bind vs parameter capacity (3-BB live GPU eval)
  - Table 13(a) (`tab:r2_mechanism`): Active-slot 3-way decomposition, -SA+QD, & Stage-1 oracle audit (4-BB)
  - Table 14    (`tab:r3_dedup`): 8-backbone multi-target localization & slot diagnostics
  - Table 15    (`tab:supp_geq_full`): Full-Decodable high-recall R85/R90 & calibration breakdown
  - Table 16    (`tab:r4_joint_vs_frozen`): Frozen Stage-2 vs Joint Fine-Tuning (8-BB macro)
  - Table 17(a,b) (`tab:r5_fair_cal`): Fair Platt calibration audit on Soccer-GMR (8-BB macro)
  - Table 18    (`tab:r6_iou_comp`): IoU-aware complementarity of local & global presence scores

Requires Soccer-GMR main predictions produced by `./reproduce.sh main-tables` (passed via --main-preds)
plus archived checkpoints under `checkpoints/ablation_capacity_lbind/` and `checkpoints/ablation_sa_qd/`.
"""
from __future__ import annotations

import argparse
import functools
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    BACKBONES,
    EXPERIMENTS,
    RESULTS,
    ROOT,
    asset,
    configure_data,
    label,
    output_dir,
    read_lines,
    setup_sources,
    write_csv,
)

R1_BACKBONES = ("moment_detr", "qd_detr", "bam_detr")
R2_BACKBONES = ("moment_detr", "qd_detr", "cg_detr", "bam_detr")
R1_VARIANTS = ("mlp_adapter", "rtr_noloss", "dmma_noloss", "baseline_native_lbind")


def _build_mlp_shell():
    import torch.nn as nn

    class ZeroInitMLPShell(nn.Module):
        def __init__(self, hidden_dim: int = 256, mlp_dim: int = 1924) -> None:
            super().__init__()
            self.hidden_dim = int(hidden_dim)
            self.norm = nn.LayerNorm(self.hidden_dim)
            self.fc1 = nn.Linear(self.hidden_dim, int(mlp_dim))
            self.act = nn.GELU()
            self.fc2 = nn.Linear(int(mlp_dim), self.hidden_dim)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)
            self.last_output = None

        def clear_diagnostics(self) -> None:
            self.last_output = None

        def forward(
            self,
            decoder_state,
            memory=None,
            memory_key_padding_mask=None,
            query_semantic=None,
            video_length: Optional[int] = None,
        ):
            self.last_output = None
            return decoder_state + self.fc2(self.act(self.fc1(self.norm(decoder_state))))

    return ZeroInitMLPShell()


def _install_mlp_shell(model, backbone: str) -> None:
    shell = _build_mlp_shell()
    model.query_cgp = shell
    if backbone in ("moment_detr", "qd_detr", "cg_detr", "eatr", "sim_detr"):
        model.transformer.decoder.interlayer_adapter = shell
    elif backbone in ("bam_detr", "bm_detr"):
        model.native.transformer.decoder.interlayer_adapter = shell
    elif backbone == "uvcom":
        model.native.CIM.decoder.interlayer_adapter = shell
    else:
        raise ValueError(backbone)


def _patch_sa_qd_eval(model, backbone: str) -> None:
    if backbone in ("qd_detr", "cg_detr"):
        for layer in model.transformer.decoder.layers:
            layer.rm_self_attn_decoder = True
    elif backbone == "bam_detr":
        for layer in model.native.transformer.decoder.layers:
            layer.rm_self_attn_decoder = True
    elif backbone == "moment_detr":
        for layer in model.transformer.decoder.layers:
            def _no_sa_forward(
                self_layer, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None, pos=None, query_pos=None,
            ):
                if self_layer.normalize_before:
                    tgt2 = self_layer.norm2(tgt)
                    tgt2 = self_layer.multihead_attn(
                        query=self_layer.with_pos_embed(tgt2, query_pos),
                        key=self_layer.with_pos_embed(memory, pos),
                        value=memory, attn_mask=memory_mask, key_padding_mask=memory_key_padding_mask,
                    )[0]
                    tgt = tgt + self_layer.dropout2(tgt2)
                    tgt2 = self_layer.norm3(tgt)
                    tgt2 = self_layer.linear2(self_layer.dropout(self_layer.activation(self_layer.linear1(tgt2))))
                    return tgt + self_layer.dropout3(tgt2)
                tgt2 = self_layer.multihead_attn(
                    query=self_layer.with_pos_embed(tgt, query_pos),
                    key=self_layer.with_pos_embed(memory, pos),
                    value=memory, attn_mask=memory_mask, key_padding_mask=memory_key_padding_mask,
                )[0]
                tgt = self_layer.norm2(tgt + self_layer.dropout2(tgt2))
                tgt2 = self_layer.linear2(self_layer.dropout(self_layer.activation(self_layer.linear1(tgt))))
                return self_layer.norm3(tgt + self_layer.dropout3(tgt2))
            layer.forward = functools.partial(_no_sa_forward, layer)
    else:
        raise ValueError(backbone)


def infer_extra_worker(variant: str, backbone: str, out_root: Path, device: str, skip_existing: bool) -> None:
    dest = out_root / "extra_preds" / variant / backbone
    marker = dest / "done.json"
    if skip_existing and marker.is_file():
        print(f"[appendix] reuse cached {variant}/{backbone}", flush=True)
        return

    if variant == "sa_qd":
        ckpt_rel = f"checkpoints/ablation_sa_qd/{backbone}/best.pt"
        use_abc_src = False
    else:
        ckpt_rel = f"checkpoints/ablation_capacity_lbind/{variant}/{backbone}/best.pt"
        use_abc_src = variant in ("rtr_noloss", "dmma_noloss")

    setup_sources("checkpoints/dmma_abc/A" if use_abc_src else None)

    import torch
    from torch.utils.data import DataLoader
    from localization import native_export
    from soccergmr.backbones.registry import build, forward, get_spec
    from soccergmr.checkpoint import seed_all
    from soccergmr.data import SoccerDataset, collate, move
    from soccergmr.io import dump_json, dump_jsonl
    from soccergmr.predict import export

    torch.set_num_threads(2)
    saved = torch.load(asset(ckpt_rel), map_location="cpu", weights_only=False)
    config = dict(saved["config"])
    config["architecture"]["use_query_cgp"] = False
    config["protocol"]["workers"] = 0
    configure_data(config, "val")
    seed_all(config["protocol"]["seed"])
    spec = get_spec(backbone)

    model, _ = build(config, device)
    if variant == "mlp_adapter":
        _install_mlp_shell(model, backbone)
        model.to(device)
    elif variant == "sa_qd":
        _patch_sa_qd_eval(model, backbone)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()

    dest.mkdir(parents=True, exist_ok=True)
    for sp in ("test_standard", "test_full"):
        configure_data(config, sp)
        ds = SoccerDataset(config, sp, spec)
        loader = DataLoader(ds, batch_size=config["protocol"]["eval_batch_size"], shuffle=False, collate_fn=collate)
        local_rows, native_rows = [], []
        with torch.inference_mode():
            for metas, inputs, _ in loader:
                outputs = forward(model, backbone, move(inputs, device), metas=metas)
                loc = outputs.get("native_output", outputs)
                local_rows.extend(export(loc, metas))
                native_rows.extend(native_export(loc, metas))
        dump_jsonl(dest / f"{sp}_local.jsonl", local_rows)
        dump_jsonl(dest / f"{sp}_native.jsonl", native_rows)

    dump_json(marker, {"variant": variant, "backbone": backbone, "checkpoint": ckpt_rel})
    print(f"[appendix] inferred {variant}/{backbone} on {device}", flush=True)


def run_parallel_extra(tasks: list[tuple[str, str]], out_root: Path, devices: list[str], jobs_per_device: int, skip_existing: bool) -> None:
    assignments = {d: [] for d in devices}
    for idx, item in enumerate(tasks):
        assignments[devices[idx % len(devices)]].append(item)

    def run_one(device: str, variant: str, bb: str) -> None:
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--worker-extra", "--worker-variant", variant, "--worker-backbone", bb,
            "--output", str(out_root), "--devices", device,
        ]
        if skip_existing:
            cmd.append("--skip-existing")
        subprocess.run(cmd, check=True)

    with ThreadPoolExecutor(max_workers=len(devices) * jobs_per_device) as pool:
        def lane(device: str, lane_jobs: list[tuple[str, str]]) -> None:
            for variant, bb in lane_jobs:
                run_one(device, variant, bb)

        futures = [
            pool.submit(lane, device, djobs[slot::jobs_per_device])
            for device, djobs in assignments.items()
            for slot in range(min(len(djobs), jobs_per_device))
        ]
        for fut in futures:
            fut.result()


def compute_3way_and_oracle(nat: list[dict], labels: list[dict]) -> dict:
    from soccergmr.evaluation.official.metrics import compute_mAP, compute_temporal_iou_batch_cross

    multi_gt = [r for r in labels if len(r["relevant_windows"]) >= 2]
    pos_gt = [r for r in labels if len(r["relevant_windows"]) >= 1]
    by_qid = {r["qid"]: r for r in nat}

    tot_act = tot_1to1 = tot_dup = tot_bg = tot_gts = tot_any = 0
    duprm_preds, bgfilt_preds = [], []

    for row in multi_gt:
        gts = np.asarray(row["relevant_windows"], dtype=float)
        tot_gts += len(gts)
        pr = by_qid[row["qid"]]
        wins = pr["pred_relevant_windows"]
        active = [p[:2] for p in wins if p[2] > 0.1]
        if active:
            arr = np.asarray(active, dtype=float)
            ious, _ = compute_temporal_iou_batch_cross(arr, gts)
            hit_mask = ious >= 0.5
            tot_act += len(arr)
            cost = np.where(hit_mask, -ious, 1e6)
            ri, ci = linear_sum_assignment(cost)
            matched = sum(1 for r, c in zip(ri, ci) if hit_mask[r, c])
            any_hit = int(hit_mask.any(axis=1).sum())
            tot_1to1 += matched
            tot_any += any_hit
            tot_dup += (any_hit - matched)
            tot_bg += (len(arr) - any_hit)

        if not wins:
            duprm_preds.append(pr)
            bgfilt_preds.append(pr)
        else:
            warr = np.asarray([w[:2] for w in wins], dtype=float)
            wious, _ = compute_temporal_iou_batch_cross(warr, gts)
            bgfilt_preds.append({"qid": pr["qid"], "pred_relevant_windows": [w for i, w in enumerate(wins) if wious[i].max() >= 0.5]})
            seen = set()
            kdup = []
            for i, w in enumerate(wins):
                bg = int(wious[i].argmax())
                if wious[i, bg] >= 0.5:
                    if bg not in seen:
                        seen.add(bg)
                        kdup.append(w)
                else:
                    kdup.append(w)
            duprm_preds.append({"qid": pr["qid"], "pred_relevant_windows": kdup})

    # Pred%: fraction of multi-target queries whose top-2 slots hit >=2 distinct GTs (or standard multitarget_scores Pred%)
    return {
        "mAP": round(float(compute_mAP(nat, pos_gt, num_workers=1)["mAP"]), 2),
        "Multi.AP": round(float(compute_mAP(nat, multi_gt, num_workers=1)["mAP"]), 2),
        "Act_Slots": round(tot_act / len(multi_gt), 2),
        "SlotPrec%": round(100.0 * tot_1to1 / tot_act, 2) if tot_act else 0.0,
        "SameDup%": round(100.0 * tot_dup / tot_act, 2) if tot_act else 0.0,
        "BgMiss%": round(100.0 * tot_bg / tot_act, 2) if tot_act else 0.0,
        "GT_Cov%": round(100.0 * tot_1to1 / tot_gts, 2) if tot_gts else 0.0,
        "DupRatio": round(tot_any / tot_1to1, 2) if tot_1to1 else 1.0,
        "Oracle_NoDup": round(float(compute_mAP(duprm_preds, multi_gt, num_workers=1)["mAP"]), 2),
        "Oracle_NoBg": round(float(compute_mAP(bgfilt_preds, multi_gt, num_workers=1)["mAP"]), 2),
    }


def score_all_appendix(main_preds: Path, out_root: Path, verify: bool) -> bool:
    setup_sources()
    sys.path.insert(0, str(EXPERIMENTS / "uvcom_unigmr_audit_20261119"))
    if not hasattr(np, "trapezoid"):
        np.trapezoid = np.trapz
    from fusion_nonnegative import bounded_fit
    from localization import multitarget_scores
    from metrics import aligned_predictions, ece, fit, localization_scores, logit_feature, score
    from soccergmr.evaluation.official.metrics import compute_mAP

    val_lbl = read_lines(label("val"))
    std_lbl = read_lines(label("test_standard"))
    full_lbl = read_lines(label("test_full"))
    labels_by_sp = {"test_standard": std_lbl, "test_full": full_lbl}
    v_groups = np.array([r["vid"] for r in val_lbl])

    # 1. Table 8 (5-fold CV sweep over C) & Table 9 (Fusion weights)
    c_grid = [1e-4, 1e-3, 1e-2, 0.1, 1.0, 1e6]
    cv_rows, weights_rows = [], []
    val_feats = {}
    val_bundles = {}
    for bb in BACKBONES:
        bdir = main_preds / "soccergmr_preds/base_pair" / bb
        ddir = main_preds / "soccergmr_preds/dmma_pair" / bb
        jdir = main_preds / "soccergmr_preds/joint_ft" / bb

        _, vb_l, vy = aligned_predictions(read_lines(bdir / "val_local.jsonl"), val_lbl)
        _, vb_g, _ = aligned_predictions(read_lines(bdir / "val_geq.jsonl"), val_lbl)
        _, vd_l, _ = aligned_predictions(read_lines(ddir / "val_local.jsonl"), val_lbl)
        _, vd_g, _ = aligned_predictions(read_lines(ddir / "val_geq.jsonl"), val_lbl)
        _, vj_l, _ = aligned_predictions(read_lines(jdir / "val_local.jsonl"), val_lbl)
        _, vj_g, _ = aligned_predictions(read_lines(jdir / "val_geq.jsonl"), val_lbl)

        Xd = np.column_stack((logit_feature(vd_l), logit_feature(vd_g)))
        Xj = np.column_stack((logit_feature(vj_l), logit_feature(vj_g)))
        val_feats[bb] = (Xd, vy)
        wd = bounded_fit(Xd, vy, c=0.01)
        wj = bounded_fit(Xj, vy, c=0.01)
        vd_f = expit(wd[0] * Xd[:, 0] + wd[1] * Xd[:, 1] + wd[2])
        vj_f = expit(wj[0] * Xj[:, 0] + wj[1] * Xj[:, 1] + wj[2])

        val_bundles[bb] = {
            "wd": wd, "wj": wj,
            "wp_base": fit(vb_l, vy), "wp_bgeq": fit(vb_g, vy),
            "wp_dmma": fit(vd_l, vy), "wp_dgeq": fit(vd_g, vy), "wp_uni": fit(vd_f, vy),
            "wp_jgeq": fit(vj_g, vy), "wp_jfus": fit(vj_f, vy),
        }
        weights_rows.append({
            "backbone": bb,
            "w_dmma": round(float(wd[0]), 3),
            "w_geq": round(float(wd[1]), 3),
            "intercept": round(float(wd[2]), 3),
        })

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for c_val in c_grid:
        losses, aucs, tnrs = [], [], []
        for bb in BACKBONES:
            X, vy = val_feats[bb]
            oof = np.zeros(len(vy), dtype=float)
            for tr, va in sgkf.split(X, vy, v_groups):
                w = bounded_fit(X[tr], vy[tr], c=c_val)
                oof[va] = expit(w[0] * X[va, 0] + w[1] * X[va, 1] + w[2])
            losses.append(float(log_loss(vy, np.clip(oof, 1e-6, 1 - 1e-6))))
            aucs.append(100.0 * float(roc_auc_score(vy, oof)))
            pos_s, neg_s = oof[vy == 1], oof[vy == 0]
            t85, t90 = np.quantile(pos_s, 0.15), np.quantile(pos_s, 0.10)
            tnrs.append(50.0 * (float((neg_s < t85).mean()) + float((neg_s < t90).mean())))
        cv_rows.append({
            "C": c_val,
            "cv_log_loss": round(mean(losses), 4),
            "cv_auroc": round(mean(aucs), 2),
            "cv_r85_90_tnr": round(mean(tnrs), 2),
        })
    write_csv(out_root / "table8_supp_cv.csv", cv_rows)
    write_csv(out_root / "table9_supp_weights.csv", weights_rows)
    print(f"[Appendix Table 8] C=0.01 -> log_loss={cv_rows[2]['cv_log_loss']:.4f}, AUROC={cv_rows[2]['cv_auroc']:.2f}")

    # 2. Table 12 (tab_r1: capacity vs L_bind decoupling, 3-BB)
    r1_rows = []
    for variant in ("baseline", *R1_VARIANTS, "full_dmma"):
        s_m, s_mt, s_cov, s_pr = [], [], [], []
        f_m, f_mt, f_cov, f_pr = [], [], [], []
        for bb in R1_BACKBONES:
            if variant == "baseline":
                pdir = main_preds / "soccergmr_preds/base_pair" / bb
            elif variant == "full_dmma":
                pdir = main_preds / "soccergmr_preds/dmma_pair" / bb
            else:
                pdir = out_root / "extra_preds" / variant / bb
            ds = compute_3way_and_oracle(read_lines(pdir / "test_standard_native.jsonl"), std_lbl)
            df = compute_3way_and_oracle(read_lines(pdir / "test_full_native.jsonl"), full_lbl)
            s_m.append(ds["mAP"]); s_mt.append(ds["Multi.AP"]); s_cov.append(ds["GT_Cov%"]); s_pr.append(ds["SlotPrec%"])
            f_m.append(df["mAP"]); f_mt.append(df["Multi.AP"]); f_cov.append(df["GT_Cov%"]); f_pr.append(df["SlotPrec%"])
            r1_rows.append({
                "backbone": bb, "variant": variant,
                "std_mAP": ds["mAP"], "std_MultiAP": ds["Multi.AP"], "std_GTCov": ds["GT_Cov%"], "std_SlotPrec": ds["SlotPrec%"],
                "full_mAP": df["mAP"], "full_MultiAP": df["Multi.AP"], "full_GTCov": df["GT_Cov%"], "full_SlotPrec": df["SlotPrec%"],
            })
        r1_rows.append({
            "backbone": "3bb_macro", "variant": variant,
            "std_mAP": round(mean(s_m), 2), "std_MultiAP": round(mean(s_mt), 2),
            "std_GTCov": round(mean(s_cov), 2), "std_SlotPrec": round(mean(s_pr), 2),
            "full_mAP": round(mean(f_m), 2), "full_MultiAP": round(mean(f_mt), 2),
            "full_GTCov": round(mean(f_cov), 2), "full_SlotPrec": round(mean(f_pr), 2),
        })
    write_csv(out_root / "table12_r1_decouple.csv", r1_rows)
    print(f"[Appendix Table 12] Wrote {len(r1_rows)} rows.")

    # 3. Table 13(a) (tab_r2: 4-BB active-slot 3-way decomposition & -SA+QD)
    r2_rows = []
    for variant in ("baseline", "sa_qd", "full_dmma"):
        agg_s, agg_f = [], []
        for bb in R2_BACKBONES:
            if variant == "baseline":
                pdir = main_preds / "soccergmr_preds/base_pair" / bb
            elif variant == "full_dmma":
                pdir = main_preds / "soccergmr_preds/dmma_pair" / bb
            else:
                pdir = out_root / "extra_preds/sa_qd" / bb
            ds = compute_3way_and_oracle(read_lines(pdir / "test_standard_native.jsonl"), std_lbl)
            df = compute_3way_and_oracle(read_lines(pdir / "test_full_native.jsonl"), full_lbl)
            agg_s.append(ds); agg_f.append(df)
            r2_rows.append({
                "backbone": bb, "variant": variant,
                "std_ActSlots": ds["Act_Slots"], "std_SlotPrec": ds["SlotPrec%"], "std_SameDup": ds["SameDup%"],
                "std_BgMiss": ds["BgMiss%"], "std_MultiAP": ds["Multi.AP"], "std_OracleNoDup": ds["Oracle_NoDup"], "std_OracleNoBg": ds["Oracle_NoBg"],
                "full_ActSlots": df["Act_Slots"], "full_SlotPrec": df["SlotPrec%"], "full_SameDup": df["SameDup%"],
                "full_BgMiss": df["BgMiss%"], "full_MultiAP": df["Multi.AP"], "full_OracleNoDup": df["Oracle_NoDup"], "full_OracleNoBg": df["Oracle_NoBg"],
            })
        r2_rows.append({
            "backbone": "4bb_macro", "variant": variant,
            "std_ActSlots": round(mean(x["Act_Slots"] for x in agg_s), 2),
            "std_SlotPrec": round(mean(x["SlotPrec%"] for x in agg_s), 2),
            "std_SameDup": round(mean(x["SameDup%"] for x in agg_s), 2),
            "std_BgMiss": round(mean(x["BgMiss%"] for x in agg_s), 2),
            "std_MultiAP": round(mean(x["Multi.AP"] for x in agg_s), 2),
            "std_OracleNoDup": round(mean(x["Oracle_NoDup"] for x in agg_s), 2),
            "std_OracleNoBg": round(mean(x["Oracle_NoBg"] for x in agg_s), 2),
            "full_ActSlots": round(mean(x["Act_Slots"] for x in agg_f), 2),
            "full_SlotPrec": round(mean(x["SlotPrec%"] for x in agg_f), 2),
            "full_SameDup": round(mean(x["SameDup%"] for x in agg_f), 2),
            "full_BgMiss": round(mean(x["BgMiss%"] for x in agg_f), 2),
            "full_MultiAP": round(mean(x["Multi.AP"] for x in agg_f), 2),
            "full_OracleNoDup": round(mean(x["Oracle_NoDup"] for x in agg_f), 2),
            "full_OracleNoBg": round(mean(x["Oracle_NoBg"] for x in agg_f), 2),
        })
    write_csv(out_root / "table13_r2_mechanism.csv", r2_rows)
    print(f"[Appendix Table 13(a)] Wrote {len(r2_rows)} rows.")

    # 4. Tables 14 (r3_dedup), 15 (supp_geq_full), 16 (r4_joint_vs_frozen), 17 (r5_fair_cal), 18 (r6_iou_comp)
    r3_rows = []
    stage2_per_sp: dict[str, dict[str, list[dict]]] = {"test_standard": {}, "test_full": {}}
    iou_per_sp: dict[str, dict[str, list[dict]]] = {"test_standard": {}, "test_full": {}}

    for sp in ("test_standard", "test_full"):
        lbl = labels_by_sp[sp]
        pos_lbl = [r for r in lbl if r["relevant_windows"]]
        for bb in BACKBONES:
            vb = val_bundles[bb]
            bdir = main_preds / "soccergmr_preds/base_pair" / bb
            ddir = main_preds / "soccergmr_preds/dmma_pair" / bb
            jdir = main_preds / "soccergmr_preds/joint_ft" / bb

            b_loc = read_lines(bdir / f"{sp}_local.jsonl")
            b_geq = read_lines(bdir / f"{sp}_geq.jsonl")
            b_nat = read_lines(bdir / f"{sp}_native.jsonl")
            d_loc = read_lines(ddir / f"{sp}_local.jsonl")
            d_geq = read_lines(ddir / f"{sp}_geq.jsonl")
            d_nat = read_lines(ddir / f"{sp}_native.jsonl")
            j_loc = read_lines(jdir / f"{sp}_local.jsonl")
            j_geq = read_lines(jdir / f"{sp}_geq.jsonl")
            j_nat = read_lines(jdir / f"{sp}_native.jsonl")

            b_al, b_pl, y = aligned_predictions(b_loc, lbl)
            _, b_pg, _ = aligned_predictions(b_geq, lbl)
            d_al, d_pl, _ = aligned_predictions(d_loc, lbl)
            _, d_pg, _ = aligned_predictions(d_geq, lbl)
            j_al, j_pl, jy = aligned_predictions(j_loc, lbl)
            _, j_pg, _ = aligned_predictions(j_geq, lbl)

            wd, wj = vb["wd"], vb["wj"]
            d_pf = expit(wd[0] * logit_feature(d_pl).ravel() + wd[1] * logit_feature(d_pg).ravel() + wd[2])
            j_pf = expit(wj[0] * logit_feature(j_pl).ravel() + wj[1] * logit_feature(j_pg).ravel() + wj[2])

            b_ls = localization_scores(b_al, lbl)
            d_ls = localization_scores(d_al, lbl)
            j_ls = localization_scores(j_al, lbl)

            b_map = float(compute_mAP(b_al, pos_lbl, num_workers=1)["mAP"])
            d_map = float(compute_mAP(d_al, pos_lbl, num_workers=1)["mAP"])
            j_map = float(compute_mAP(j_al, pos_lbl, num_workers=1)["mAP"])

            b_mt = compute_3way_and_oracle(b_nat, lbl)
            d_mt = compute_3way_and_oracle(d_nat, lbl)
            j_mt = compute_3way_and_oracle(j_nat, lbl)
            b_pred = float(multitarget_scores(b_nat, lbl)["Pred%"])
            d_pred = float(multitarget_scores(d_nat, lbl)["Pred%"])

            r3_rows.append({
                "split": sp, "backbone": bb,
                "MultiAP": d_mt["Multi.AP"], "d_MultiAP": round(d_mt["Multi.AP"] - b_mt["Multi.AP"], 2),
                "Pred%": round(d_pred, 2), "d_Pred%": round(d_pred - b_pred, 2),
                "GT_Cov%": d_mt["GT_Cov%"], "d_GT_Cov%": round(d_mt["GT_Cov%"] - b_mt["GT_Cov%"], 2),
                "SlotPrec%": d_mt["SlotPrec%"], "d_SlotPrec%": round(d_mt["SlotPrec%"] - b_mt["SlotPrec%"], 2),
                "DupRatio": d_mt["DupRatio"],
            })

            def eval_m(probs, wp, ls, mp, mt, y_arr, is_platt=False, raw_src=None):
                if is_platt:
                    op = score(wp, raw_src, y_arr, ls)
                    raw_ece = 100.0 * ece(probs, y_arr)
                else:
                    op = score(wp, probs, y_arr, ls)
                    raw_ece = op["raw_ece"]
                return {
                    "mAP": mp, "Multi.AP": mt["Multi.AP"], "GT_Cov%": mt["GT_Cov%"],
                    "AUROC": 100.0 * float(roc_auc_score(y_arr, probs)),
                    "R85_G1": op["r85_gmiou1"], "R85_TNR": op["r85_tnr"], "R85_TPR": op["r85_tpr"],
                    "R90_G1": op["r90_gmiou1"], "R90_TNR": op["r90_tnr"], "R90_TPR": op["r90_tpr"],
                    "Raw_ECE": raw_ece, "Cal_ECE": op["cal_ece"], "G_AUC": op["cal_gmiou1_auc"],
                }

            b_platt = vb["wp_base"].platt.predict_proba(logit_feature(b_pl))[:, 1]
            d_platt = vb["wp_dmma"].platt.predict_proba(logit_feature(d_pl))[:, 1]
            g_platt = vb["wp_dgeq"].platt.predict_proba(logit_feature(d_pg))[:, 1]

            entries = {
                "Baseline": eval_m(b_pl, vb["wp_base"], b_ls, b_map, b_mt, y),
                "Baseline+Platt": eval_m(b_platt, vb["wp_base"], b_ls, b_map, b_mt, y, True, b_pl),
                "Baseline+GEQ": eval_m(b_pg, vb["wp_bgeq"], b_ls, b_map, b_mt, y),
                "+DMMA": eval_m(d_pl, vb["wp_dmma"], d_ls, d_map, d_mt, y),
                "+DMMA+Platt": eval_m(d_platt, vb["wp_dmma"], d_ls, d_map, d_mt, y, True, d_pl),
                "GEQ-only": eval_m(d_pg, vb["wp_dgeq"], d_ls, d_map, d_mt, y),
                "GEQ-only+Platt": eval_m(g_platt, vb["wp_dgeq"], d_ls, d_map, d_mt, y, True, d_pg),
                "JointFT-GEQ": eval_m(j_pg, vb["wp_jgeq"], j_ls, j_map, j_mt, jy),
                "JointFT-Fusion": eval_m(j_pf, vb["wp_jfus"], j_ls, j_map, j_mt, jy),
                "UniGMR": eval_m(d_pf, vb["wp_uni"], d_ls, d_map, d_mt, y),
            }
            for k, v in entries.items():
                stage2_per_sp[sp].setdefault(k, []).append(v)

            # IoU complementarity (Table 18)
            _, top1_iou, _ = d_ls
            pos = y.astype(bool)
            hi, lo, neg = pos & (top1_iou >= 0.5), pos & (top1_iou < 0.5), ~pos
            for sname, svals in (("Local_dmma", d_pl), ("Global_geq", d_pg), ("UniGMR_fusion", d_pf)):
                iou_per_sp[sp].setdefault(sname, []).append({
                    "pearson": float(pearsonr(svals[pos], top1_iou[pos]).statistic),
                    "spearman": float(spearmanr(svals[pos], top1_iou[pos]).statistic),
                    "hi": float(svals[hi].mean()),
                    "lo": float(svals[lo].mean()),
                    "neg": float(svals[neg].mean()),
                    "gap": float(svals[hi].mean() - svals[lo].mean()),
                })

    write_csv(out_root / "table14_r3_dedup_8bb.csv", r3_rows)

    def agg_method(sp: str, m: str) -> dict:
        lst = stage2_per_sp[sp][m]
        return {k: round(mean(x[k] for x in lst), 2) for k in lst[0]}

    t15_rows = [{"method": m, **agg_method("test_full", m)} for m in ("Baseline", "Baseline+GEQ", "+DMMA", "GEQ-only", "GEQ-only+Platt", "JointFT-Fusion", "UniGMR")]
    write_csv(out_root / "table15_supp_geq_full.csv", t15_rows)

    t16_rows = []
    for sp in ("test_standard", "test_full"):
        for m in ("+DMMA", "GEQ-only", "UniGMR", "JointFT-GEQ", "JointFT-Fusion"):
            t16_rows.append({"split": sp, "method": m, **agg_method(sp, m)})
    write_csv(out_root / "table16_r4_joint_vs_frozen.csv", t16_rows)

    t17_rows = []
    for sp in ("test_standard", "test_full"):
        for m in ("Baseline", "Baseline+Platt", "+DMMA", "+DMMA+Platt", "GEQ-only", "GEQ-only+Platt", "UniGMR"):
            t17_rows.append({"split": sp, "method": m, **agg_method(sp, m)})
    write_csv(out_root / "table17_r5_fair_calibration_soccer.csv", t17_rows)

    t18_rows = []
    for sp in ("test_standard", "test_full"):
        for sname in ("Local_dmma", "Global_geq", "UniGMR_fusion"):
            lst = iou_per_sp[sp][sname]
            t18_rows.append({
                "split": sp, "signal": sname,
                **{k: round(mean(x[k] for x in lst), 4) for k in ("pearson", "spearman", "hi", "lo", "neg", "gap")},
            })
    write_csv(out_root / "table18_r6_iou_complementarity.csv", t18_rows)
    print("[Appendix Tables 14-18] Written successfully.")

    passed = True
    checks_out = []
    if verify:
        r1_macro = {r["variant"]: r for r in r1_rows if r["backbone"] == "3bb_macro"}
        r2_macro = {r["variant"]: r for r in r2_rows if r["backbone"] == "4bb_macro"}
        t15_map = {r["method"]: r for r in t15_rows}
        t16_map = {(r["split"], r["method"]): r for r in t16_rows}
        t18_map = {(r["split"], r["signal"]): r for r in t18_rows}
        checks = [
            ("Table 8 CV C=0.01 log_loss", cv_rows[2]["cv_log_loss"], 0.5377, 0.005),
            ("Table 12 Full DMMA 3-BB Std mAP", r1_macro["full_dmma"]["std_mAP"], 17.96, 0.03),
            ("Table 12 MLP Adapter 3-BB Std mAP", r1_macro["mlp_adapter"]["std_mAP"], 14.83, 0.03),
            ("Table 12 Native L_bind 3-BB Std mAP", r1_macro["baseline_native_lbind"]["std_mAP"], 17.46, 0.03),
            ("Table 13(a) Full DMMA 4-BB Full SlotPrec%", r2_macro["full_dmma"]["full_SlotPrec"], 20.03, 0.03),
            ("Table 13(a) -SA+QD 4-BB Full SlotPrec%", r2_macro["sa_qd"]["full_SlotPrec"], 12.80, 0.03),
            ("Table 15 Full UniGMR R85 G@1", t15_map["UniGMR"]["R85_G1"], 31.54, 0.03),
            ("Table 15 Full UniGMR R90 G@1", t15_map["UniGMR"]["R90_G1"], 27.29, 0.03),
            ("Table 16 Std JointFT-Fusion mAP", t16_map[("test_standard", "JointFT-Fusion")]["mAP"], 18.00, 0.03),
            ("Table 16 Full JointFT-Fusion R85 G@1", t16_map[("test_full", "JointFT-Fusion")]["R85_G1"], 29.94, 0.03),
            ("Table 18 Std UniGMR Pearson r", t18_map[("test_standard", "UniGMR_fusion")]["pearson"], 0.3212, 0.002),
            ("Table 18 Full UniGMR Pearson r", t18_map[("test_full", "UniGMR_fusion")]["pearson"], 0.2221, 0.002),
        ]
        for name, got, ref, tol in checks:
            ok = abs(got - ref) <= tol
            passed = passed and ok
            checks_out.append({"metric": name, "got": got, "paper": ref, "tol": tol, "passed": ok})
            print(f"[Appendix Verify] {'PASS' if ok else 'FAIL'} {name}: got={got}, paper={ref}")
        (out_root / "appendix_verification.json").write_text(
            json.dumps({"passed": passed, "checks": checks_out}, indent=2) + "\n", encoding="utf-8"
        )
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-preds", type=Path, default=ROOT / "runs/main_tables", help="Output dir from `./reproduce.sh main-tables`")
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--jobs-per-device", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--save-results", action="store_true", help="Copy verified appendix summaries into results/appendix_tables/")
    parser.add_argument("--worker-extra", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-variant", help=argparse.SUPPRESS)
    parser.add_argument("--worker-backbone", help=argparse.SUPPRESS)
    args = parser.parse_args()

    out_root = output_dir(args.output, "appendix_tables")
    if args.worker_extra:
        infer_extra_worker(args.worker_variant, args.worker_backbone, out_root, args.devices[0], args.skip_existing)
        return

    extra_tasks: list[tuple[str, str]] = []
    for variant in R1_VARIANTS:
        for bb in R1_BACKBONES:
            extra_tasks.append((variant, bb))
    for bb in R2_BACKBONES:
        extra_tasks.append(("sa_qd", bb))

    print(f"[appendix-tables] Running {len(extra_tasks)} extra ablation GPU inference jobs on {args.devices} (x{args.jobs_per_device}/GPU)...", flush=True)
    run_parallel_extra(extra_tasks, out_root, args.devices, args.jobs_per_device, args.skip_existing)

    ok = score_all_appendix(args.main_preds, out_root, verify=args.verify)
    if args.save_results:
        dst = RESULTS / "appendix_tables"
        dst.mkdir(parents=True, exist_ok=True)
        for p in out_root.glob("*.csv"):
            shutil.copy2(p, dst / p.name)
        vf = out_root / "appendix_verification.json"
        if vf.is_file():
            shutil.copy2(vf, dst / vf.name)
        print(f"[appendix-tables] Saved verified appendix tables to {dst}", flush=True)

    if args.verify and not ok:
        print("[appendix-tables] VERIFICATION FAILED", file=sys.stderr)
        sys.exit(1)
    print("[appendix-tables] ALL APPENDIX TABLES COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
