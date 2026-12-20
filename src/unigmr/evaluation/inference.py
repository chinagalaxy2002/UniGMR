"""Unified inference and process-isolated evaluation across all 9 DETR backbones.

Preserves:
  - Strict process-level vendor isolation when switching between backbone families
    (via `python -m unigmr.evaluation.inference --worker ...`).
  - Exact existence-score preservation for all methods including `abc-*` (never
    substitutes max proposal window confidence for the native existence head).
  - Support for Standard, Full-Decodable, and all 4 zero-shot Query-Style splits.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.utils.data import DataLoader, Subset

from .. import checkpoint as ck
from ..backbones.registry import forward, get_spec
from ..config import configure_data
from ..data import SoccerDataset, collate, move
from ..io import dump_json, dump_jsonl, read_jsonl, sha256
from ..modules.fusion import FUSION_C, apply_fusion, fit_nonnegative_fusion, load_fusion_params
from ..paths import (
    BACKBONES,
    DMMA_MASKS,
    QUERY_STYLES,
    TEST_SPLITS,
    checkpoint_path as resolve_checkpoint_path,
    ensure_output_dir,
)
from . import evaluate
from .official.metrics import compute_mAP, compute_temporal_iou_batch_cross
from .operating_points import (
    aligned_predictions,
    fit as fit_operating_points,
    localization_scores,
    score as score_operating_points,
)


def export_predictions(outputs: dict[str, Any], metas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert raw DETR/UniGMR model outputs to canonical prediction records."""
    foreground = outputs["pred_logits"].softmax(-1)[..., 0]
    if "pred_quality" in outputs:
        foreground = outputs["pred_quality"].squeeze(-1)
    if "iou_scores" in outputs:
        foreground = foreground * outputs["iou_scores"].squeeze(-1).sigmoid()
    spans = outputs["pred_spans"]
    logit = outputs.get("pred_exist_logits", outputs.get("pred_exist_logit")).reshape(-1)
    if not all(torch.isfinite(x).all() for x in (foreground, spans, logit)):
        raise FloatingPointError("Nonfinite prediction tensor encountered")
    result: list[dict[str, Any]] = []
    for index, meta in enumerate(metas):
        boundaries = torch.stack(
            (spans[index, :, 0] - spans[index, :, 1] / 2.0, spans[index, :, 0] + spans[index, :, 1] / 2.0),
            -1,
        )
        boundaries = boundaries.clamp(0.0, 1.0) * float(meta["duration"])
        scores = foreground[index]
        ordering = torch.argsort(scores, descending=True, stable=True)[:10]
        windows = [
            [round(float(boundaries[j, 0]), 4), round(float(boundaries[j, 1]), 4), float(scores[j])]
            for j in ordering
        ]
        result.append(
            {
                "qid": meta["qid"],
                "vid": meta["vid"],
                "pred_relevant_windows": windows,
                "pred_exist_score": float(logit[index].sigmoid()),
            }
        )
    return result


def export_baseline_legacy(
    outputs: dict[str, Any],
    metas: list[dict[str, Any]],
    backbone: str,
    clip_length: float = 2.0,
    threshold: float = 0.4,
) -> list[dict[str, Any]]:
    """Historical 2-second grid baseline postprocessing (optional `--legacy-grid` mode)."""
    if backbone in ("bm_detr", "bam_detr", "uvcom", "amr"):
        return export_predictions(outputs, metas)
    scores = outputs["pred_logits"].softmax(-1)[..., 0]
    if backbone == "sim_detr":
        scores = scores * outputs["iou_scores"].squeeze(-1).sigmoid()
    exist = outputs.get("pred_exist_logits", outputs.get("pred_exist_logit")).reshape(-1).sigmoid()
    spans = outputs["pred_spans"]
    bounds = torch.stack((spans[..., 0] - spans[..., 1] / 2.0, spans[..., 0] + spans[..., 1] / 2.0), -1)
    results: list[dict[str, Any]] = []
    for index, meta in enumerate(metas):
        duration = float(meta["duration"])
        sample_scores = scores[index]
        if backbone == "sim_detr" and exist[index] < threshold:
            sample_scores = sample_scores * exist[index]
        if backbone == "sim_detr":
            windows = []
            for span, sc in zip(bounds[index].tolist(), sample_scores.tolist()):
                start = max(0.0, min(duration, round(float(span[0]) * duration / clip_length) * clip_length))
                end = max(0.0, min(duration, round(float(span[1]) * duration / clip_length) * clip_length))
                if end <= start:
                    if start < duration:
                        end = min(duration, start + clip_length)
                    else:
                        start, end = max(0.0, duration - clip_length), duration
                windows.append([start, end, float(sc)])
            windows.sort(key=lambda x: x[2], reverse=True)
        else:
            times = torch.round(bounds[index].clamp(0.0, 1.0) * duration / clip_length) * clip_length
            times = times.clamp(0.0, duration)
            windows = torch.cat((times, sample_scores[:, None]), -1).tolist()
            windows.sort(key=lambda x: x[2], reverse=True)
            if backbone == "eatr":
                windows = [[float(f"{v:.4f}") for v in w] for w in windows]
            elif backbone == "qd_detr":
                windows = [w[:2] + [round(w[2], 4)] for w in windows]
        results.append(
            {
                "qid": meta["qid"],
                "vid": meta["vid"],
                "pred_relevant_windows": windows,
                "pred_exist_score": float(exist[index]),
            }
        )
    return results


def native_export(outputs: dict[str, Any], metas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Export continuous-boundary spans for Multi.AP, Pred%, and 3-way slot diagnostics."""
    spans = outputs["pred_spans"]
    boundaries = torch.stack((spans[..., 0] - spans[..., 1] / 2.0, spans[..., 0] + spans[..., 1] / 2.0), -1)
    durations = torch.tensor([meta["duration"] for meta in metas], device=spans.device, dtype=boundaries.dtype)
    boundaries = boundaries.clamp(0.0, 1.0) * durations[:, None, None]
    scores = (
        outputs["pred_quality"].squeeze(-1)
        if "pred_quality" in outputs
        else outputs["pred_logits"].softmax(-1)[..., 0]
    )
    if "iou_scores" in outputs:
        scores = scores * outputs["iou_scores"].squeeze(-1).sigmoid()
    rows: list[dict[str, Any]] = []
    for meta, bounds, score in zip(metas, boundaries.detach().cpu().numpy(), scores.detach().cpu().numpy()):
        top = np.argsort(-score, kind="stable")[:10]
        rows.append(
            {
                "qid": meta["qid"],
                "pred_relevant_windows": [
                    [float(bounds[i, 0]), float(bounds[i, 1]), float(score[i])] for i in top
                ],
            }
        )
    return rows


def multitarget_scores(predictions: Sequence[dict[str, Any]], truth: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute Multi.AP and active-slot Pred% on multi-target queries (`n* >= 2`)."""
    multi = [row for row in truth if len(row["relevant_windows"]) >= 2]
    lookup = {row["qid"]: row for row in predictions}
    hit_count = 0
    active_count = 0
    for row in multi:
        active = [p[:2] for p in lookup[row["qid"]]["pred_relevant_windows"] if p[2] > 0.1]
        if active:
            ious, _ = compute_temporal_iou_batch_cross(
                np.asarray(active, dtype=float), np.asarray(row["relevant_windows"], dtype=float)
            )
            active_count += len(active)
            hit_count += int((ious >= 0.5).any(axis=1).sum())
    return {
        "Multi.AP": float(compute_mAP(list(predictions), multi, num_workers=1)["mAP"]),
        "Pred%": 100.0 * hit_count / active_count if active_count else None,
        "active_predictions": active_count,
        "hit_predictions": hit_count,
        "multi_target_queries": len(multi),
    }


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    dataset: SoccerDataset,
    config: dict[str, Any],
    device: str = "cuda:0",
    legacy_grid: bool = False,
) -> list[dict[str, Any]]:
    """Run batched inference over a SoccerDataset and return prediction records."""
    model.eval()
    rows: list[dict[str, Any]] = []
    backbone = config["backbone"]
    loader = DataLoader(
        dataset,
        batch_size=int(config["protocol"]["eval_batch_size"]),
        num_workers=int(config["protocol"].get("workers", 0)),
        collate_fn=collate,
        shuffle=False,
    )
    use_legacy = legacy_grid and config.get("_method") == "baseline" and backbone not in (
        "bm_detr",
        "bam_detr",
        "uvcom",
        "amr",
    )
    for metas, inputs, _ in loader:
        outputs = forward(model, backbone, move(inputs, device), metas=metas)
        if use_legacy:
            rows.extend(
                export_baseline_legacy(
                    outputs,
                    metas,
                    backbone=backbone,
                    clip_length=float(config["data"]["clip_seconds"]),
                    threshold=float(config["architecture"].get("exist_gate_thd", 0.4)),
                )
            )
        else:
            rows.extend(export_predictions(outputs, metas))
    return rows


def resolve_method_checkpoints(
    backbone: str,
    method: str,
    stage1_checkpoint: str | Path | None = None,
    geq_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve Stage-1/GEQ checkpoint paths and flags for any supported evaluation method."""
    m = method.strip().lower()
    is_joint_ft = m in ("joint-ft", "joint_ft")
    is_sa_qd = m in ("sa_qd", "sa-qd")
    needs_geq_head = m in ("base_pair", "dmma_pair", "baseline-geq", "baseline_geq", "dmma-geq", "dmma_geq", "unigmr")
    has_geq = needs_geq_head or is_joint_ft

    if stage1_checkpoint is not None:
        base_path = Path(stage1_checkpoint).resolve()
        head_path = Path(geq_checkpoint).resolve() if geq_checkpoint is not None else None
        if needs_geq_head and head_path is None:
            raise ValueError(
                f"Method {method!r} requires --geq-checkpoint when --stage1-checkpoint is specified."
            )
        exp = None
        if m.startswith("abc-") or m.startswith("abc_"):
            exp = m
        return {
            "base": base_path,
            "head": head_path,
            "is_joint_ft": is_joint_ft,
            "is_sa_qd": is_sa_qd,
            "has_geq": head_path is not None or is_joint_ft,
            "experiment": exp,
        }

    custom_head = Path(geq_checkpoint).resolve() if geq_checkpoint is not None else None

    if m in ("base_pair", "baseline-geq", "baseline_geq"):
        base_path = resolve_checkpoint_path(backbone, "baseline", must_exist=True)
        head_path = custom_head if custom_head is not None else resolve_checkpoint_path(backbone, "baseline_geq", must_exist=True)
        exp = "baseline"
    elif m in ("dmma_pair", "dmma-geq", "dmma_geq", "unigmr"):
        base_path = resolve_checkpoint_path(backbone, "dmma", must_exist=True)
        head_path = custom_head if custom_head is not None else resolve_checkpoint_path(backbone, "dmma_geq", must_exist=True)
        exp = "dmma"
    elif is_joint_ft:
        base_path = resolve_checkpoint_path(backbone, "joint_ft", must_exist=True)
        head_path = None
        exp = "joint_ft"
    elif m == "baseline":
        base_path = resolve_checkpoint_path(backbone, "baseline", must_exist=True)
        head_path = None
        exp = "baseline"
    elif m == "dmma":
        base_path = resolve_checkpoint_path(backbone, "dmma", must_exist=True)
        head_path = None
        exp = "dmma"
    elif is_sa_qd:
        base_path = resolve_checkpoint_path(backbone, "sa_qd", must_exist=True)
        head_path = None
        exp = "sa_qd"
    elif m in ("mlp_adapter", "rtr_noloss", "dmma_noloss", "baseline_native_lbind"):
        base_path = resolve_checkpoint_path(backbone, m, must_exist=True)
        head_path = None
        exp = None
    elif m.startswith("abc-") or m.startswith("abc_"):
        mask = method[4:]
        mask_norm = "none" if mask.lower() == "none" else mask.upper()
        base_path = resolve_checkpoint_path(backbone, f"abc-{mask_norm}", must_exist=True)
        head_path = None
        exp = f"abc/{mask_norm}"
    else:
        raise ValueError(f"Unsupported inference method: {method!r}")

    return {
        "base": base_path,
        "head": head_path,
        "is_joint_ft": is_joint_ft,
        "is_sa_qd": is_sa_qd,
        "has_geq": head_path is not None or is_joint_ft,
        "experiment": exp,
    }


def evaluate_batches(
    model: torch.nn.Module,
    config: dict[str, Any],
    split: str,
    device: str = "cuda:0",
    has_geq: bool = False,
    limit: int | None = None,
    legacy_grid: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run forward pass on one split, returning `(local_rows, geq_rows, native_rows, truth)`."""
    backbone = config["backbone"]
    configure_data(config, split=split)
    dataset = SoccerDataset(config, split, get_spec(backbone))
    count = len(dataset) if limit is None else min(int(limit), len(dataset))
    loader = DataLoader(
        Subset(dataset, range(count)),
        batch_size=int(config["protocol"]["eval_batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )
    exporter = export_predictions
    if legacy_grid and config.get("_method") == "baseline" and backbone not in ("bm_detr", "bam_detr", "uvcom", "amr"):
        exporter = partial(
            export_baseline_legacy,
            backbone=backbone,
            clip_length=float(config["data"]["clip_seconds"]),
            threshold=float(config["architecture"].get("exist_gate_thd", 0.4)),
        )

    local_rows: list[dict[str, Any]] = []
    geq_rows: list[dict[str, Any]] = []
    native_rows: list[dict[str, Any]] = []

    with torch.inference_mode():
        for metas, inputs, _ in loader:
            outputs = forward(model, backbone, move(inputs, device), metas=metas)
            loc = outputs.get("native_output", outputs)
            rows = exporter(loc, metas)
            cont = native_export(loc, metas)
            if has_geq:
                gprobs = outputs["geq_logit"].reshape(-1).sigmoid().cpu().tolist()
                for row, gp in zip(rows, gprobs, strict=True):
                    local_rows.append(row)
                    geq_rows.append({**row, "pred_exist_score": float(gp)})
            else:
                local_rows.extend(rows)
            native_rows.extend(cont)

    return local_rows, geq_rows, native_rows, dataset.data[:count]


def infer_backbone(
    backbone: str,
    method: str,
    splits: Sequence[str] = ("val", "test_standard", "test_full"),
    device: str = "cuda:0",
    output_dir: str | Path | None = None,
    stage1_checkpoint: str | Path | None = None,
    geq_checkpoint: str | Path | None = None,
    fusion_path: str | Path | None = None,
    limit: int | None = None,
    legacy_grid: bool = False,
    skip_existing: bool = False,
    verify_hash: bool = True,
    pair_export_mode: bool = False,
) -> dict[str, Any]:
    """Run inference for one (backbone, method) inside a single backbone process.

    When `pair_export_mode=True` (used by table orchestrators for `base_pair`,
    `dmma_pair`, `joint_ft`, `abc-*`, `sa_qd`, capacity variants), writes
    `{split}_local.jsonl`, `{split}_native.jsonl`, and (if GEQ) `{split}_geq.jsonl`
    directly inside `output_dir` with a `done.json` marker.
    """
    torch.set_num_threads(2)
    resolved = resolve_method_checkpoints(backbone, method, stage1_checkpoint, geq_checkpoint)
    dest = (
        Path(output_dir).resolve()
        if (pair_export_mode and output_dir is not None)
        else ensure_output_dir(output_dir, f"inference/{backbone}/{method}")
    )
    dest.mkdir(parents=True, exist_ok=True)
    marker = dest / "done.json"

    requested_splits = list(dict.fromkeys(splits))
    split_list = list(requested_splits)
    custom = (stage1_checkpoint is not None) or (geq_checkpoint is not None)
    m = method.strip().lower()
    use_explicit_fusion = fusion_path is not None
    use_stored_fusion = (not custom) and (not use_explicit_fusion) and m == "unigmr"
    fit_custom_fusion = (not use_explicit_fusion) and (
        (custom and m == "unigmr") or m in ("joint-ft", "joint_ft")
    )

    if not pair_export_mode:
        need_val = (limit is None) or fit_custom_fusion or ("val" in split_list)
        if need_val:
            split_list = ["val", *[sp for sp in split_list if sp != "val"]]

    if pair_export_mode and skip_existing and marker.is_file():
        needed_ok = all(
            (dest / f"{sp}_local.jsonl").is_file()
            and (dest / f"{sp}_native.jsonl").is_file()
            and (not resolved["has_geq"] or (dest / f"{sp}_geq.jsonl").is_file())
            for sp in split_list
        )
        if needed_ok:
            print(f"[infer] reuse cached {method}/{backbone}", flush=True)
            return json.loads(marker.read_text(encoding="utf-8"))

    model, config = ck.load_trained_model(
        backbone=backbone,
        checkpoint_path=resolved["base"],
        geq_checkpoint_path=resolved["head"],
        experiment=resolved["experiment"],
        device=device,
        verify_hash=verify_hash,
        is_joint_ft=resolved["is_joint_ft"],
        split="val",
    )
    try:
        if resolved["is_sa_qd"]:
            from ..training.ablations import patch_sa_only

            patch_sa_only(model, backbone, freeze_sa=False)
        ck.seed_all(int(config["protocol"]["seed"]))
        model.eval()

        if pair_export_mode:
            for sp in split_list:
                if (
                    skip_existing
                    and (dest / f"{sp}_local.jsonl").is_file()
                    and (dest / f"{sp}_native.jsonl").is_file()
                    and (not resolved["has_geq"] or (dest / f"{sp}_geq.jsonl").is_file())
                ):
                    continue
                loc_rows, geq_rows, nat_rows, _ = evaluate_batches(
                    model, config, sp, device=device, has_geq=resolved["has_geq"], limit=limit, legacy_grid=legacy_grid
                )
                dump_jsonl(dest / f"{sp}_local.jsonl", loc_rows)
                dump_jsonl(dest / f"{sp}_native.jsonl", nat_rows)
                if resolved["has_geq"]:
                    dump_jsonl(dest / f"{sp}_geq.jsonl", geq_rows)
            meta = {
                "backbone": backbone,
                "method": method,
                "base": str(resolved["base"]),
                "base_sha256": sha256(resolved["base"]),
                "head": str(resolved["head"]) if resolved["head"] else "",
                "head_sha256": sha256(resolved["head"]) if resolved["head"] else "",
                "splits": split_list,
                "has_geq": resolved["has_geq"],
            }
            dump_json(marker, meta)
            print(f"[infer] {method}/{backbone} ({len(split_list)} splits) on {device}", flush=True)
            return meta

        # Full single-method evaluation mode (with operating points & fusion)
        fusion_params = None
        if use_explicit_fusion:
            fusion_params = load_fusion_params(fusion_path)
        elif use_stored_fusion:
            fusion_params = load_fusion_params(backbone)

        working_points = None
        summary_metrics: dict[str, Any] = {}
        for sp in split_list:
            sp_limit = None if (sp == "val" and fit_custom_fusion and "val" not in requested_splits) else limit
            loc_rows, geq_rows, nat_rows, truth = evaluate_batches(
                model, config, sp, device=device, has_geq=resolved["has_geq"], limit=sp_limit, legacy_grid=legacy_grid
            )
            if m in ("baseline-geq", "baseline_geq", "dmma-geq", "dmma_geq"):
                eval_rows = geq_rows
            elif m in ("unigmr", "joint-ft", "joint_ft"):
                al_l, p_l, y = aligned_predictions(loc_rows, truth)
                _, p_g, _ = aligned_predictions(geq_rows, truth)
                if fit_custom_fusion and sp == "val":
                    fusion_params = fit_nonnegative_fusion(p_l, p_g, y, c=FUSION_C)
                    dump_json(dest / "fusion_val.json", fusion_params)
                if fusion_params is None:
                    raise RuntimeError(f"Fusion parameters not available for method {method!r} on split {sp!r}")
                fused_p = apply_fusion(p_l, p_g, fusion_params)
                eval_rows = [
                    {**row, "pred_exist_score_local": row["pred_exist_score"], "pred_exist_score": float(sc)}
                    for row, sc in zip(al_l, fused_p, strict=True)
                ]
            else:
                eval_rows = loc_rows

            sp_dir = dest / sp
            dump_jsonl(sp_dir / "predictions.jsonl", eval_rows)
            dump_jsonl(sp_dir / "native_localization.jsonl", nat_rows)
            if sp_limit is None:
                aligned, p, y = aligned_predictions(eval_rows, truth)
                if sp == "val":
                    working_points = fit_operating_points(p, y)
                    dump_json(dest / "validation_fit.json", working_points.record())
                if sp != "val" or "val" in requested_splits:
                    record = evaluate(aligned, truth)
                    op = score_operating_points(working_points, p, y, localization_scores(aligned, truth))
                    mt = multitarget_scores(nat_rows, truth)
                    record["operating_points"] = op
                    record["multitarget"] = mt
                    record["native_ungated_mAP"] = float(compute_mAP(nat_rows, truth, num_workers=1)["mAP"])
                    dump_json(sp_dir / "metrics.json", record)
                    summary_metrics[sp] = {
                        "queries": len(aligned),
                        "mAP": round(float(record["brief"]["mAP"]), 2),
                        "M_AP": round(float(mt["Multi.AP"]), 2),
                        "N_Acc": round(float(op["r85_tnr"]), 2),
                        "G1": round(float(op["r85_gmiou1"]), 2),
                        "G_AUC": round(float(op["cal_gmiou1_auc"]), 2),
                        "AUROC": round(float(100.0 * roc_auc_score(y, p)), 2),
                    }
            print(f"[eval] {backbone}/{method}/{sp}: {len(eval_rows)} predictions", flush=True)

        run_info = {
            "backbone": backbone,
            "method": method,
            "device": device,
            "limit": limit,
            "base_checkpoint": str(resolved["base"]),
            "geq_checkpoint": str(resolved["head"]) if resolved["head"] else None,
            "metrics": summary_metrics,
        }
        dump_json(dest / "run.json", run_info)
        return run_info
    finally:
        if hasattr(model, "close"):
            model.close()


def normalize_devices(devices: Sequence[str] | str) -> list[str]:
    """Normalize space- or comma-separated device specs (e.g., `['cuda:0,cuda:1']` -> `['cuda:0', 'cuda:1']`)."""
    raw = [devices] if isinstance(devices, str) else list(devices)
    out: list[str] = []
    for item in raw:
        for tok in str(item).split(","):
            tok = tok.strip()
            if tok:
                out.append(tok)
    return out or ["cuda:0"]


def run_isolated_inference(
    tasks: Sequence[tuple[str, str]],
    output_root: str | Path,
    devices: Sequence[str] = ("cuda:0",),
    jobs_per_device: int = 4,
    skip_existing: bool = False,
    splits: Sequence[str] = ("val", "test_standard", "test_full"),
    limit: int | None = None,
) -> None:
    """Execute `(task_method, backbone)` pairs in process-isolated GPU subprocesses."""
    dev_list = normalize_devices(devices)
    jpd = max(1, int(jobs_per_device))
    out_root = Path(output_root).resolve()
    assignments: dict[str, list[tuple[str, str]]] = {d: [] for d in dev_list}
    for idx, item in enumerate(tasks):
        assignments[dev_list[idx % len(dev_list)]].append(item)

    def _run_one(device: str, task: str, backbone: str) -> None:
        dest = out_root / "preds" / task / backbone
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "unigmr.evaluation.inference",
            "--worker",
            "--backbone",
            backbone,
            "--method",
            task,
            "--device",
            device,
            "--output",
            str(dest),
            "--splits",
            *splits,
        ]
        if skip_existing:
            cmd.append("--skip-existing")
        if limit is not None:
            cmd.extend(["--limit", str(limit)])
        subprocess.run(cmd, check=True)

    max_workers = max(1, len(dev_list) * jpd)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        def _lane(device: str, lane_jobs: list[tuple[str, str]]) -> None:
            for task, bb in lane_jobs:
                _run_one(device, task, bb)

        futures = [
            pool.submit(_lane, device, djobs[slot::jpd])
            for device, djobs in assignments.items()
            for slot in range(min(len(djobs), jpd))
        ]
        for fut in futures:
            fut.result()


def _main() -> None:
    parser = argparse.ArgumentParser(description="Process-isolated UniGMR inference worker.")
    parser.add_argument("--worker", action="store_true", help="Pair-export worker mode for table runners")
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--splits", nargs="+", choices=("val", *TEST_SPLITS), default=["val", "test_standard", "test_full"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, default=None)
    parser.add_argument("--geq-checkpoint", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--legacy-grid", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--no-verify-hash", action="store_true")
    args = parser.parse_args()

    infer_backbone(
        backbone=args.backbone,
        method=args.method,
        splits=args.splits,
        device=args.device,
        output_dir=args.output,
        stage1_checkpoint=args.stage1_checkpoint,
        geq_checkpoint=args.geq_checkpoint,
        limit=args.limit,
        legacy_grid=args.legacy_grid,
        skip_existing=args.skip_existing,
        verify_hash=not args.no_verify_hash,
        pair_export_mode=args.worker,
    )


if __name__ == "__main__":
    _main()
