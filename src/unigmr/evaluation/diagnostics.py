"""Unified Stage-1 multi-moment diagnostics and DMMA probing attention analysis.

Covers:
  - Table S3(a) & Fig. 3(a): 9-BB active-slot 3-way decomposition (`Act. Slots`,
    `SlotPrec%`, `SameDup%`, `BgMiss%`), `Oracle No-Dup`, `Oracle No-Bg`, and
    `-SA+QD` / `-SA+QD + NMS@0.7`.
  - Table S3(b): 3-BB (`moment_detr`, `qd_detr`, `bam_detr`) DMMA probing
    foreground attention mass (`FG-Top1%`, `FG-Act%`, `FG-All%`) and slot
    specialization stats ported cleanly with zero hardcoded paths.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
from statistics import mean
import subprocess
import sys
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.utils.data import DataLoader

from .. import checkpoint as ck
from ..backbones.registry import forward, get_dmma_adapter, get_spec
from ..config import configure_data
from ..data import SoccerDataset, collate, move
from ..io import dump_json, read_json, read_jsonl, write_csv
from ..paths import (
    BACKBONES,
    CAPACITY_ABLATION_BACKBONES,
    checkpoint_path as resolve_checkpoint_path,
    ensure_output_dir,
    label_path,
)
from .inference import multitarget_scores, native_export, normalize_devices
from .official.metrics import (
    _clean_pred_windows,
    _compute_set_iou_score,
    compute_mAP,
    compute_temporal_iou_batch_cross,
)

# Table S3(b) probing variants under the unified 200-ep protocol
PROBING_VARIANTS: tuple[tuple[str, str], ...] = (
    ("rtr_noloss", "RTR w/o L_bind"),
    ("abc-A", "RTR"),
    ("abc-AC", "RTR + DQR"),
    ("abc-AB", "RTR + GSD"),
    ("dmma", "Full DMMA"),
)


def apply_temporal_nms(predictions: Sequence[dict[str, Any]], iou_thresh: float = 0.7) -> list[dict[str, Any]]:
    """Apply 1D temporal NMS to sorted `[st, ed, score]` windows per query."""
    out: list[dict[str, Any]] = []
    for row in predictions:
        wins = row["pred_relevant_windows"]
        kept: list[list[float]] = []
        for w in wins:
            st, ed, sc = float(w[0]), float(w[1]), float(w[2])
            suppress = False
            for ks, ke, _ in kept:
                inter = max(0.0, min(ed, ke) - max(st, ks))
                union = max(1e-9, (ed - st) + (ke - ks) - inter)
                if (inter / union) >= iou_thresh:
                    suppress = True
                    break
            if not suppress:
                kept.append([st, ed, sc])
        out.append({"qid": row["qid"], "pred_relevant_windows": kept})
    return out


def compute_3way_and_oracle(
    native_preds: Sequence[dict[str, Any]],
    labels: Sequence[dict[str, Any]],
    score_thresh: float = 0.1,
) -> dict[str, float]:
    """Compute Table S3(a) / Fig. 3(a) 3-way active-slot partition and oracle bounds.

    Partitions active predicted slots (`score > 0.1`) on multi-target queries
    (`n* >= 2`) into:
      - `SlotPrec%`: 1-to-1 matched distinct GT hits (`tIoU >= 0.5`)
      - `SameDup%`:  redundant hits on already-matched GT intervals
      - `BgMiss%`:   off-target background false positives
    with `SlotPrec% + SameDup% + BgMiss% == 100%`.
    """
    multi_gt = [r for r in labels if len(r["relevant_windows"]) >= 2]
    pos_gt = [r for r in labels if len(r["relevant_windows"]) >= 1]
    by_qid = {r["qid"]: r for r in native_preds}

    tot_act = tot_1to1 = tot_dup = tot_bg = tot_gts = tot_any = 0
    duprm_preds: list[dict[str, Any]] = []
    bgfilt_preds: list[dict[str, Any]] = []

    for row in multi_gt:
        gts = np.asarray(row["relevant_windows"], dtype=float)
        tot_gts += len(gts)
        pr = by_qid[row["qid"]]
        wins = pr["pred_relevant_windows"]
        active = [p[:2] for p in wins if p[2] > score_thresh]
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
            tot_dup += any_hit - matched
            tot_bg += len(arr) - any_hit

        if not wins:
            duprm_preds.append(pr)
            bgfilt_preds.append(pr)
        else:
            warr = np.asarray([w[:2] for w in wins], dtype=float)
            wious, _ = compute_temporal_iou_batch_cross(warr, gts)
            bgfilt_preds.append(
                {
                    "qid": pr["qid"],
                    "pred_relevant_windows": [w for i, w in enumerate(wins) if wious[i].max() >= 0.5],
                }
            )
            seen: set[int] = set()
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

    return {
        "mAP": round(float(compute_mAP(list(native_preds), pos_gt, num_workers=1)["mAP"]), 2),
        "Multi.AP": round(float(compute_mAP(list(native_preds), multi_gt, num_workers=1)["mAP"]), 2),
        "Act_Slots": round(tot_act / len(multi_gt), 2) if multi_gt else 0.0,
        "SlotPrec%": round(100.0 * tot_1to1 / tot_act, 2) if tot_act else 0.0,
        "SameDup%": round(100.0 * tot_dup / tot_act, 2) if tot_act else 0.0,
        "BgMiss%": round(100.0 * tot_bg / tot_act, 2) if tot_act else 0.0,
        "GT_Cov%": round(100.0 * tot_1to1 / tot_gts, 2) if tot_gts else 0.0,
        "DupRatio": round(tot_any / tot_1to1, 2) if tot_1to1 else 1.0,
        "Oracle_NoDup": round(float(compute_mAP(duprm_preds, multi_gt, num_workers=1)["mAP"]), 2),
        "Oracle_NoBg": round(float(compute_mAP(bgfilt_preds, multi_gt, num_workers=1)["mAP"]), 2),
    }


def analyze_multimoment_story(
    native_preds: Sequence[dict[str, Any]],
    labels: Sequence[dict[str, Any]],
    score_thresh: float = 0.1,
) -> dict[str, float]:
    """Compute Single/Multi/HighMulti AP and Rank-1 vs Subordinate GT coverage."""
    by_qid = {r["qid"]: r for r in native_preds}
    single_gt = [r for r in labels if len(r["relevant_windows"]) == 1]
    multi_gt = [r for r in labels if len(r["relevant_windows"]) >= 2]
    high_multi_gt = [r for r in labels if len(r["relevant_windows"]) >= 3]
    pos_gt = [r for r in labels if len(r["relevant_windows"]) >= 1]

    single_ap = float(compute_mAP(list(native_preds), single_gt, num_workers=1)["mAP"]) if single_gt else 0.0
    multi_ap = float(compute_mAP(list(native_preds), multi_gt, num_workers=1)["mAP"]) if multi_gt else 0.0
    high_multi_ap = float(compute_mAP(list(native_preds), high_multi_gt, num_workers=1)["mAP"]) if high_multi_gt else 0.0
    overall_ap = float(compute_mAP(list(native_preds), pos_gt, num_workers=1)["mAP"]) if pos_gt else 0.0

    total_gts = rank1_hits = all_hits = sub_new_hits = 0
    g1, g3, g5 = [], [], []
    for row in multi_gt:
        gts = np.asarray(row["relevant_windows"], dtype=float)
        total_gts += len(gts)
        preds = by_qid[row["qid"]]["pred_relevant_windows"]
        cleaned = _clean_pred_windows(preds, max_pred_windows=10)
        spans = [w[:2] for w in cleaned]
        g1.append(_compute_set_iou_score(spans[:1], row["relevant_windows"]))
        g3.append(_compute_set_iou_score(spans[:3], row["relevant_windows"]))
        g5.append(_compute_set_iou_score(spans[:5], row["relevant_windows"]))

        active = [p[:2] for p in preds if p[2] > score_thresh]
        if not active:
            continue
        ious, _ = compute_temporal_iou_batch_cross(np.asarray(active, dtype=float), gts)
        hit_mask = ious >= 0.5
        r1 = hit_mask[0]
        cov = hit_mask.any(axis=0)
        rank1_hits += int(r1.sum())
        all_hits += int(cov.sum())
        sub_new_hits += int((cov & (~r1)).sum())

    return {
        "mAP": round(overall_ap, 2),
        "Single_AP": round(single_ap, 2),
        "Multi_AP": round(multi_ap, 2),
        "HighMulti_AP_n3": round(high_multi_ap, 2),
        "Total_GTCov%": round(100.0 * all_hits / total_gts, 2) if total_gts else 0.0,
        "Rank1_GTCov%": round(100.0 * rank1_hits / total_gts, 2) if total_gts else 0.0,
        "Subordinate_New_GTCov%": round(100.0 * sub_new_hits / total_gts, 2) if total_gts else 0.0,
        "Multi_GmIoU@1": round(100.0 * float(np.mean(g1)), 2) if g1 else 0.0,
        "Multi_GmIoU@3": round(100.0 * float(np.mean(g3)), 2) if g3 else 0.0,
        "Multi_GmIoU@5": round(100.0 * float(np.mean(g5)), 2) if g5 else 0.0,
    }


def _slot_scores_and_bounds(loc: dict[str, Any], metas: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    spans = loc["pred_spans"]
    boundaries = torch.stack((spans[..., 0] - spans[..., 1] / 2.0, spans[..., 0] + spans[..., 1] / 2.0), -1)
    durations = torch.tensor([meta["duration"] for meta in metas], device=spans.device, dtype=boundaries.dtype)
    boundaries = boundaries.clamp(0.0, 1.0) * durations[:, None, None]
    scores = loc["pred_quality"].squeeze(-1) if "pred_quality" in loc else loc["pred_logits"].softmax(-1)[..., 0]
    if "iou_scores" in loc:
        scores = scores * loc["iou_scores"].squeeze(-1).sigmoid()
    return scores.detach().cpu().numpy(), boundaries.detach().cpu().numpy()


def _pairwise_top3_iou(bounds: np.ndarray, order: np.ndarray) -> float:
    top3 = bounds[order[:3]]
    if len(top3) < 2:
        return 0.0
    ious, _ = compute_temporal_iou_batch_cross(top3, top3)
    vals = [float(ious[i, j]) for i in range(len(top3)) for j in range(i + 1, len(top3))]
    return float(np.mean(vals)) if vals else 0.0


def evaluate_probing_variant(
    backbone: str,
    method: str,
    display_name: str,
    device: str = "cuda:0",
    splits: Sequence[str] = ("test_standard", "test_full"),
    checkpoint_override: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Evaluate Table S3(b) DMMA probing attention (`FG-Top1%`, `FG-Act%`) for one backbone/variant."""
    torch.set_num_threads(2)
    ckpt_file = (
        Path(checkpoint_override).resolve()
        if checkpoint_override is not None
        else resolve_checkpoint_path(backbone, method, must_exist=True)
    )
    exp_tag = method if method.startswith("abc-") else None
    model, config = ck.load_trained_model(
        backbone=backbone,
        checkpoint_path=ckpt_file,
        experiment=exp_tag,
        device=device,
        split="val",
    )
    rows_out: list[dict[str, Any]] = []
    try:
        if method == "sa_qd":
            from ..training.ablations import patch_sa_only

            patch_sa_only(model, backbone, freeze_sa=False)
        ck.seed_all(int(config["protocol"]["seed"]))
        model.eval()
        spec = get_spec(backbone)
        adapter = get_dmma_adapter(model)

        for sp in splits:
            configure_data(config, split=sp)
            labels = read_jsonl(label_path(sp))
            ds = SoccerDataset(config, sp, spec)
            loader = DataLoader(ds, batch_size=int(config["protocol"]["eval_batch_size"]), shuffle=False, collate_fn=collate)

            nat_preds: list[dict[str, Any]] = []
            top1_win_counts: Counter[int] = Counter()
            num_pos_q = 0
            num_slots: int | None = None
            fg_mass_all: list[float] = []
            fg_mass_top1: list[float] = []
            fg_mass_active: list[float] = []
            top3_pair_ious: list[float] = []

            with torch.inference_mode():
                for metas, inputs, targets in loader:
                    outputs = forward(model, backbone, move(inputs, device), metas=metas)
                    loc = outputs.get("native_output", outputs)
                    nat_preds.extend(native_export(loc, metas))

                    scores_np, bounds_np = _slot_scores_and_bounds(loc, metas)
                    if num_slots is None:
                        num_slots = int(scores_np.shape[1])

                    probe_attn = None
                    if (
                        adapter is not None
                        and getattr(adapter, "last_output", None) is not None
                        and getattr(adapter.last_output, "temporal_attention", None) is not None
                    ):
                        probe_attn = adapter.last_output.temporal_attention.detach().cpu().numpy()

                    saliency_np = targets["saliency_all_labels"].cpu().numpy()
                    vid_mask_np = inputs["src_vid_mask"].cpu().numpy()

                    for bi, meta in enumerate(metas):
                        gts = meta["relevant_windows"]
                        if not gts:
                            continue
                        num_pos_q += 1
                        sc = scores_np[bi]
                        bd = bounds_np[bi]
                        order = np.argsort(-sc, kind="stable")
                        top1_win_counts[int(order[0])] += 1

                        if len(gts) >= 2:
                            top3_pair_ious.append(_pairwise_top3_iou(bd, order))

                        if probe_attn is not None:
                            t_len = int(vid_mask_np[bi].sum())
                            attn_bk = probe_attn[bi, :, :t_len]
                            sal_bt = saliency_np[bi, :t_len]
                            if sal_bt.sum() > 0:
                                fg_per_slot = (attn_bk * sal_bt[None, :]).sum(axis=1)
                                fg_mass_all.append(float(fg_per_slot.mean()))
                                fg_mass_top1.append(float(fg_per_slot[order[0]]))
                                active_idx = np.where(sc > 0.1)[0]
                                if len(active_idx) > 0:
                                    fg_mass_active.append(float(fg_per_slot[active_idx].mean()))

            if num_slots is None:
                raise ValueError(f"Empty dataset for probing split={sp!r}, backbone={backbone!r}")
            probs = np.array([top1_win_counts.get(k, 0) / max(1, num_pos_q) for k in range(num_slots)], dtype=float)
            nz = probs[probs > 0]
            entropy = float(-(nz * np.log(nz)).sum()) if len(nz) else 0.0
            norm_entropy = entropy / math.log(num_slots) if num_slots > 1 else 0.0
            sorted_p = np.sort(probs)[::-1]

            diag = compute_3way_and_oracle(nat_preds, labels, score_thresh=0.1)
            story = analyze_multimoment_story(nat_preds, labels, score_thresh=0.1)
            rows_out.append(
                {
                    "backbone": backbone,
                    "method": method,
                    "variant": display_name,
                    "split": sp,
                    "num_slots": num_slots,
                    "mAP": diag["mAP"],
                    "M_AP": diag["Multi.AP"],
                    "SlotPrec": diag["SlotPrec%"],
                    "SameDup": diag["SameDup%"],
                    "BgMiss": diag["BgMiss%"],
                    "Act_Slots": diag["Act_Slots"],
                    "Oracle_NoDup": diag["Oracle_NoDup"],
                    "Oracle_NoBg": diag["Oracle_NoBg"],
                    "FG_Top1": round(100.0 * float(np.mean(fg_mass_top1)), 2) if fg_mass_top1 else None,
                    "FG_Act": round(100.0 * float(np.mean(fg_mass_active)), 2) if fg_mass_active else None,
                    "FG_All": round(100.0 * float(np.mean(fg_mass_all)), 2) if fg_mass_all else None,
                    "Top1_Slot_Dom": round(100.0 * float(sorted_p[0]), 2),
                    "Norm_Slot_Entropy": round(norm_entropy, 4),
                    "Eff_Winning_Slots": round(math.exp(entropy), 2),
                    "Top3_Pairwise_IoU": round(float(np.mean(top3_pair_ious)), 4) if top3_pair_ious else 0.0,
                    "Total_GTCov": story["Total_GTCov%"],
                }
            )
    finally:
        if hasattr(model, "close"):
            model.close()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows_out


def run_probing_suite(
    backbones: Sequence[str] = CAPACITY_ABLATION_BACKBONES,
    variants: Sequence[tuple[str, str]] = PROBING_VARIANTS,
    output_dir: str | Path | None = None,
    device: str = "cuda:0",
    splits: Sequence[str] = ("test_standard", "test_full"),
    devices: Sequence[str] | None = None,
    jobs_per_device: int = 4,
) -> dict[str, Any]:
    """Run process-isolated Table S3(b) DMMA probing diagnostics across backbones."""
    out_dir = ensure_output_dir(output_dir, "diagnostics/probing")
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    dev_list = normalize_devices(devices if devices is not None else [device])
    jpd = max(1, int(jobs_per_device))
    assignments: dict[str, list[str]] = {d: [] for d in dev_list}
    for idx, bb in enumerate(backbones):
        assignments[dev_list[idx % len(dev_list)]].append(bb)

    def _run_bb(dev: str, bb: str) -> None:
        part_json = parts_dir / f"{bb}.json"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "unigmr.evaluation.diagnostics",
            "--worker-probing",
            "--backbone",
            bb,
            "--device",
            dev,
            "--output",
            str(part_json),
            "--splits",
            *splits,
            "--variants",
            *[m for m, _ in variants],
        ]
        subprocess.run(cmd, check=True)

    max_workers = max(1, len(dev_list) * jpd)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        def _lane(dev: str, lane_bbs: list[str]) -> None:
            for bb in lane_bbs:
                _run_bb(dev, bb)

        futures = [
            pool.submit(_lane, dev, bbs[slot::jpd])
            for dev, bbs in assignments.items()
            for slot in range(min(len(bbs), jpd))
        ]
        for fut in futures:
            fut.result()

    all_records: list[dict[str, Any]] = []
    for bb in backbones:
        all_records.extend(read_json(parts_dir / f"{bb}.json"))

    # Macro averages across backbones
    macro_rows: list[dict[str, Any]] = []
    for sp in splits:
        for method_key, disp in variants:
            sub = [r for r in all_records if r["split"] == sp and r["method"] == method_key]
            if not sub:
                continue
            fg_t1 = [r["FG_Top1"] for r in sub if r["FG_Top1"] is not None]
            fg_act = [r["FG_Act"] for r in sub if r["FG_Act"] is not None]
            macro_rows.append(
                {
                    "panel": "panel_b_3bb_probing",
                    "split": sp,
                    "method": disp,
                    "FG_Top1": round(mean(fg_t1), 2) if fg_t1 else "",
                    "FG_Act": round(mean(fg_act), 2) if fg_act else "",
                    "SlotPrec": round(mean(r["SlotPrec"] for r in sub), 2),
                    "M_AP": round(mean(r["M_AP"] for r in sub), 2),
                    "mAP": round(mean(r["mAP"] for r in sub), 2),
                }
            )

    dump_json(out_dir / "probing_per_backbone.json", all_records)
    write_csv(out_dir / "table_s3b_probing_3bb.csv", macro_rows)
    return {"per_backbone": all_records, "macro": macro_rows, "output_dir": str(out_dir)}


def _main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1 DMMA probing diagnostics worker.")
    parser.add_argument("--worker-probing", action="store_true")
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--variants", nargs="+", default=[m for m, _ in PROBING_VARIANTS])
    parser.add_argument("--splits", nargs="+", default=["test_standard", "test_full"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    disp_map = dict(PROBING_VARIANTS)
    records: list[dict[str, Any]] = []
    for method in args.variants:
        records.extend(
            evaluate_probing_variant(
                backbone=args.backbone,
                method=method,
                display_name=disp_map.get(method, method),
                device=args.device,
                splits=args.splits,
            )
        )
    dump_json(args.output, records)
    print(f"[diagnostics] Saved probing records for {args.backbone} -> {args.output}", flush=True)


if __name__ == "__main__":
    _main()
