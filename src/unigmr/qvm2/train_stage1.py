"""Stage-1 training (Baseline and +DMMA) on open-domain QV-M^2-GMR."""

from __future__ import annotations

import argparse
import json
import signal
import threading
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

from unigmr import checkpoint as ck
from unigmr.backbones.registry import SPECS, build, forward, get_spec
from unigmr.config import compose_config
from unigmr.data import SoccerDataset, collate, move
from unigmr.evaluation import evaluate
from unigmr.evaluation.official.metrics import (
    DEFAULT_IOU_THRESHOLDS,
    _clean_pred_windows,
    compute_mAP,
)
from unigmr.io import dump_json, dump_jsonl, fingerprint, read_json, sha256
from unigmr.paths import QVM2_BACKBONES, ensure_output_dir, qvm2_data_dir
from unigmr.selection import Selector

QVM2_METHODS: tuple[str, ...] = ("baseline", "dmma")
QVM2_ALL_BACKBONES: tuple[str, ...] = (
    "moment_detr",
    "cg_detr",
    "sim_detr",
    "eatr",
    "qd_detr",
    "bm_detr",
    "bam_detr",
    "uvcom",
)
QVM2_BACKBONE_GROUPS: dict[str, tuple[str, ...]] = {
    "original": QVM2_BACKBONES,
    "additional": ("eatr", "qd_detr", "bm_detr", "bam_detr", "uvcom"),
    "all": QVM2_ALL_BACKBONES,
}


class QVM2GMRDataset(SoccerDataset):
    """QV-M^2-GMR dataset preserving ``.0`` in QVHighlights video IDs (no ``Path.stem`` stripping)."""

    def feature_paths(self, row: dict[str, Any]) -> list[Path]:
        vid = str(row["vid"])
        return [self.feature_root / kind / f"{vid}.npz" for kind in self.spec.feature_order] + [
            self.feature_root / "clip_text" / f"qid{row['qid']}.npz"
        ]


def set_query_slots(config: dict[str, Any], slots: int = 10) -> None:
    if config["architecture"].get("num_queries") != slots:
        config["architecture"]["num_queries"] = slots
        config["identity"] = fingerprint({"release": config["identity"], "num_queries": slots})


def build_qvm2_backbone(config: dict[str, Any], device: str | torch.device):
    """Build a DETR backbone for QV-M^2-GMR (handling UVCOM 10-slot CIM alignment)."""
    model, criterion = build(config, device)
    if config["backbone"] == "uvcom":
        slots = int(config["architecture"]["num_queries"])
        cim = model.native.CIM
        span_weight = cim.decoder.span_embed.weight
        if len(span_weight) != slots:
            cim.decoder.span_embed = torch.nn.Embedding.from_pretrained(
                span_weight[:slots].detach().clone(),
                freeze=False,
            )
        cim.num_queries = slots
        cim.processer_for_tgt.num_slots = slots
    return model, criterion


def export_continuous(outputs: dict[str, Any], metas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Unified continuous-timestamp export shared across Baseline and +DMMA on QV-M^2-GMR."""
    foreground = outputs["pred_logits"].softmax(-1)[..., 0]
    if "pred_quality" in outputs:
        foreground = outputs["pred_quality"].squeeze(-1)
    if "iou_scores" in outputs:
        foreground = foreground * outputs["iou_scores"].squeeze(-1).sigmoid()
    spans = outputs["pred_spans"]
    logit = outputs.get("pred_exist_logits", outputs.get("pred_exist_logit")).reshape(-1)
    if not all(torch.isfinite(x).all() for x in (foreground, spans, logit)):
        raise FloatingPointError("Non-finite prediction in QV-M^2-GMR export")
    rows = []
    for index, meta in enumerate(metas):
        boundaries = torch.stack(
            (spans[index, :, 0] - spans[index, :, 1] / 2.0, spans[index, :, 0] + spans[index, :, 1] / 2.0),
            dim=-1,
        )
        boundaries = boundaries.clamp(0.0, 1.0) * float(meta["duration"])
        scores = foreground[index]
        ordering = torch.argsort(scores, descending=True, stable=True)[:10]
        windows = [[round(float(boundaries[j, 0]), 4), round(float(boundaries[j, 1]), 4), float(scores[j])] for j in ordering]
        rows.append(
            {
                "qid": meta["qid"],
                "vid": meta["vid"],
                "pred_relevant_windows": windows,
                "pred_exist_score": float(logit[index].sigmoid()),
            }
        )
    return rows


@torch.no_grad()
def predict_continuous(
    model: torch.nn.Module,
    dataset: QVM2GMRDataset,
    config: dict[str, Any],
    device: str | torch.device,
) -> list[dict[str, Any]]:
    """Run deterministic evaluation pass returning continuous-timestamp predictions."""
    model.eval()
    rows: list[dict[str, Any]] = []
    loader = DataLoader(
        dataset,
        batch_size=int(config["protocol"]["eval_batch_size"]),
        num_workers=int(config["protocol"]["workers"]),
        collate_fn=collate,
        shuffle=False,
    )
    for metas, inputs, _ in loader:
        outputs = forward(model, config["backbone"], move(inputs, device), metas=metas)
        rows.extend(export_continuous(outputs, metas))
    return rows


def extract_top1_slots(outputs: dict[str, Any], targets: dict[str, Any]) -> torch.Tensor | None:
    """Extract top-1 foreground slot indices for positive queries (for DMMA DQR EMA tracking)."""
    pos_mask = targets.get("exist_label")
    if pos_mask is None:
        return None
    pos_indices = torch.where(pos_mask > 0)[0]
    if len(pos_indices) == 0:
        return None
    if "pred_quality" in outputs:
        foreground = outputs["pred_quality"].squeeze(-1)
    elif "pred_logits" in outputs:
        foreground = outputs["pred_logits"].softmax(-1)[..., 0]
    else:
        return None
    if "iou_scores" in outputs:
        foreground = foreground * outputs["iou_scores"].squeeze(-1).sigmoid()
    return foreground[pos_indices].argmax(dim=-1).detach()


def compute_pred_hit_rate(
    predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    iou_thd: float = 0.5,
    max_pred_windows: int = 10,
) -> float:
    by_qid = {p["qid"]: p for p in predictions}
    hits, total = 0, 0
    for gt in ground_truth:
        gts = gt.get("relevant_windows", [])
        if len(gts) < 2:
            continue
        pred = by_qid[gt["qid"]]
        clean = _clean_pred_windows(pred["pred_relevant_windows"], max_pred_windows=max_pred_windows)
        for win in clean:
            ps, pe = float(win[0]), float(win[1])
            best_iou = 0.0
            for gs, ge in gts:
                inter = max(0.0, min(pe, float(ge)) - max(ps, float(gs)))
                union = max(pe, float(ge)) - min(ps, float(gs))
                iou = inter / union if union > 0 else 0.0
                if iou > best_iou:
                    best_iou = iou
            if best_iou >= iou_thd:
                hits += 1
            total += 1
    return round(100.0 * hits / max(1, total), 2)


def evaluate_qvm2_gmr(predictions: list[dict[str, Any]], ground_truth: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate QV-M^2-GMR localization (mAP, M.AP, Single.AP, Pred%) and presence metrics."""
    res = evaluate(predictions, ground_truth)
    multi_qids = {g["qid"] for g in ground_truth if len(g["relevant_windows"]) >= 2}
    single_qids = {g["qid"] for g in ground_truth if len(g["relevant_windows"]) == 1}
    gt_multi = [g for g in ground_truth if g["qid"] in multi_qids]
    sub_multi = [p for p in predictions if p["qid"] in multi_qids]
    gt_single = [g for g in ground_truth if g["qid"] in single_qids]
    sub_single = [p for p in predictions if p["qid"] in single_qids]

    map_multi = compute_mAP(sub_multi, gt_multi, iou_thds=DEFAULT_IOU_THRESHOLDS, max_pred_windows=10, num_workers=1)
    map_single = compute_mAP(sub_single, gt_single, iou_thds=DEFAULT_IOU_THRESHOLDS, max_pred_windows=10, num_workers=1)
    pred_pct = compute_pred_hit_rate(predictions, ground_truth, iou_thd=0.5, max_pred_windows=10)

    res["brief"]["Multi.AP"] = round(float(map_multi["mAP"]), 2)
    res["brief"]["M.AP"] = res["brief"]["Multi.AP"]
    res["brief"]["Single.AP"] = round(float(map_single["mAP"]), 2)
    res["brief"]["Pred%"] = pred_pct
    res["brief"]["g1_auc_pct"] = res["orc_gap"]["g1_auc_pct"]
    res["brief"]["oracle_g1_pct"] = res["orc_gap"]["oracle_g1_pct"]
    res["brief"]["orc_gap_pct"] = res["orc_gap"]["gap_pct"]
    return res


def resolve_qvm2_data_root(
    exp_root: str | Path | None = None,
    data_root: str | Path | None = None,
) -> Path:
    """Resolve QV-M^2-GMR data root via explicit override, workspace layout, or ``unigmr.paths``."""
    if data_root is not None:
        return Path(data_root).expanduser().resolve()
    if exp_root is not None:
        candidate = Path(exp_root).expanduser().resolve()
        if (candidate / "annotations").is_dir() or (candidate / "data" / "annotations").is_dir():
            return candidate
    return qvm2_data_dir().expanduser().resolve()


def verify_qvm2_split_features(
    dataset: QVM2GMRDataset,
    split_name: str,
    data_root: Path,
) -> None:
    """Validate that required QV-M^2-GMR visual and text feature arrays exist before training."""
    missing: list[Path] = []
    checked_vids: set[str] = set()
    for row in dataset.data:
        vid = str(row["vid"])
        if vid not in checked_vids:
            checked_vids.add(vid)
            for kind in dataset.spec.feature_order:
                vpath = dataset.feature_root / kind / f"{vid}.npz"
                if not vpath.is_file():
                    missing.append(vpath)
        tpath = dataset.feature_root / "clip_text" / f"qid{row['qid']}.npz"
        if not tpath.is_file():
            missing.append(tpath)
        if len(missing) >= 5:
            break
    if not missing:
        return
    examples = ", ".join(str(p) for p in missing[:3])
    if split_name == "train":
        raise FileNotFoundError(
            f"Missing QV-M^2-GMR training feature files under {dataset.feature_root} (data_root={data_root}; "
            f"e.g., {examples}). Training QV-M^2-GMR from scratch requires the optional 5.7 GiB full QV-M^2 "
            "training feature bank (the default evaluation bundle only includes val/test/5-tier features). "
            "Download the full training feature bank, extract via `python -m unigmr.qvm2.features`, or pass --data-root."
        )
    raise FileNotFoundError(
        f"Missing QV-M^2-GMR {split_name!r} feature files under {dataset.feature_root} (data_root={data_root}; "
        f"e.g., {examples}). Run `bash scripts/setup_symlinks.sh <assets_root>`, set UNIGMR_ASSETS, or pass --data-root."
    )


def build_qvm2_config(
    backbone: str,
    method: str,
    data_root: Path | None = None,
    *,
    max_epochs: int = 260,
    patience: int = 50,
    workers: int = 2,
) -> dict[str, Any]:
    """Compose a validated QV-M^2-GMR config from ``configs/backbones`` and ``configs/experiments``."""
    if method not in QVM2_METHODS:
        raise ValueError(f"Unsupported QV-M^2 method {method!r}; expected one of {QVM2_METHODS}")
    experiment = "qvm2" if method == "dmma" else "baseline"
    config = compose_config(backbone, experiment=experiment)
    config["_method"] = "dmma" if method == "dmma" else "baseline"
    config["description"] = f"qvm2_gmr {backbone} {method}"

    root = (Path(data_root) if data_root is not None else qvm2_data_dir()).expanduser().resolve()
    ann_dir = root / "annotations" if (root / "annotations").is_dir() else (root / "data/annotations")
    feat_root = root / "features" if (root / "features").is_dir() else (root / "data/features")

    config["data"]["splits"] = {
        "train": str(ann_dir / "train.jsonl"),
        "val": str(ann_dir / "val.jsonl"),
        "test_standard": str(ann_dir / "test.jsonl"),
        "test_full": str(ann_dir / "test.jsonl"),
    }
    config["data"]["features"] = {"standard": str(feat_root), "full": str(feat_root)}
    config["data"]["max_video_tokens"] = 128
    config["data"]["max_text_tokens"] = 32
    config["data"]["clip_seconds"] = 2.0

    set_query_slots(config, slots=10)
    config["protocol"].update(
        {
            "max_epochs": int(max_epochs),
            "patience": int(patience),
            "batch_size": 8,
            "eval_batch_size": 16,
            "workers": int(workers),
            "learning_rate": 3e-5,
            "weight_decay": 1e-4,
            "gradient_clip": 0.1,
            "seed": 2023,
        }
    )
    config["identity"] = fingerprint({k: v for k, v in config.items() if k != "identity"})
    return config


def train_stage1(
    backbone: str,
    method: str,
    exp_root: str | Path | None = None,
    *,
    data_root: str | Path | None = None,
    device: str = "cuda:0",
    max_epochs: int = 260,
    patience: int = 50,
    resume: bool = False,
    archive_epochs: bool = False,
    smoke_steps: int = 0,
) -> dict[str, Any]:
    """Train and evaluate Stage-1 (Baseline or +DMMA) on QV-M^2-GMR with validation-only selection."""
    root = ensure_output_dir(exp_root, "qvm2_gmr") if exp_root is None else Path(exp_root).expanduser().resolve()
    resolved_data_root = resolve_qvm2_data_root(root, data_root)
    directory = root / "runs" / "stage1" / backbone / method
    with ck.run_lock(directory):
        return _train_stage1_locked(
            backbone,
            method,
            root,
            resolved_data_root,
            directory,
            device,
            max_epochs,
            patience,
            resume,
            archive_epochs,
            smoke_steps,
        )


def _train_stage1_locked(
    backbone: str,
    method: str,
    exp_root: Path,
    data_root: Path,
    directory: Path,
    device: str,
    max_epochs: int,
    patience: int,
    resume: bool,
    archive_epochs: bool,
    smoke_steps: int = 0,
) -> dict[str, Any]:
    workers = 0 if smoke_steps > 0 else 2
    config = build_qvm2_config(backbone, method, data_root, max_epochs=max_epochs, patience=patience, workers=workers)
    for split_key in ("train", "val", "test_standard"):
        split_path = Path(config["data"]["splits"][split_key])
        if not split_path.is_file():
            raise FileNotFoundError(
                f"Missing QV-M^2-GMR annotation file for {split_key!r}: {split_path}. "
                "Run `bash scripts/setup_symlinks.sh <assets_root>`, set UNIGMR_ASSETS, or pass --data-root."
            )

    p = config["protocol"]
    spec = get_spec(backbone)
    training = QVM2GMRDataset(config, "train", spec)
    validation = QVM2GMRDataset(config, "val", spec)
    test_ds = QVM2GMRDataset(config, "test_standard", spec)

    verify_qvm2_split_features(training, "train", data_root)
    verify_qvm2_split_features(validation, "val", data_root)
    verify_qvm2_split_features(test_ds, "test", data_root)

    train_vids = {r["vid"] for r in training.data}
    val_vids = {r["vid"] for r in validation.data}
    test_vids = {r["vid"] for r in test_ds.data}
    if train_vids & val_vids or train_vids & test_vids or val_vids & test_vids:
        raise ValueError("Video leakage detected among QV-M^2-GMR train/val/test splits")

    source = ck.source_identity()
    ann_dir = training.path.parent
    audit_path = ann_dir / "SPLIT_AUDIT.json"
    split_hashes = {
        "train": sha256(training.path),
        "val": sha256(validation.path),
        "test": sha256(test_ds.path),
        "audit": sha256(audit_path) if audit_path.is_file() else None,
    }
    assets = fingerprint(split_hashes)
    identity = fingerprint(dict(config=config["identity"], source=source, assets=assets, dataset="qv_m2_gmr", method=method))

    if smoke_steps <= 0 and (directory / "complete.json").is_file():
        complete = read_json(directory / "complete.json")
        if complete.get("identity") != identity:
            raise ValueError(f"Completed Stage-1 run does not match requested config: {directory}")
        if complete.get("status") != "complete" or complete.get("best_sha256") != sha256(directory / "best.pt"):
            raise ValueError(f"Invalid completed Stage-1 checkpoint: {directory}")
        for name in ("test_metrics.json", "best_val_predictions.jsonl", "test_predictions.jsonl"):
            if not (directory / name).is_file():
                raise FileNotFoundError(directory / name)
        print(f"[qvm2-stage1 {backbone}/{method}] Already complete.", flush=True)
        return complete

    last_path = directory / "last.pt"
    best_path = directory / "best.pt"
    if smoke_steps <= 0 and not resume and (last_path.exists() or best_path.exists()):
        raise ValueError(f"Stage-1 checkpoint already exists; pass resume=True: {directory}")
    archive_dir = exp_root / "checkpoint_backups" / "stage1" / backbone / method
    if archive_epochs and smoke_steps <= 0:
        archive_dir.mkdir(parents=True, exist_ok=True)

    ck.seed_all(p["seed"])
    torch.set_num_threads(2)
    model, criterion = build_qvm2_backbone(config, device)
    optimizer = torch.optim.AdamW([{"params": model.parameters(), "lr": p["learning_rate"]}], weight_decay=p["weight_decay"])
    generator = torch.Generator().manual_seed(p["seed"])
    pin_mem = str(device).startswith("cuda")
    loader = DataLoader(
        training,
        batch_size=p["batch_size"],
        shuffle=True,
        generator=generator,
        collate_fn=collate,
        num_workers=p["workers"],
        pin_memory=pin_mem,
    )

    if smoke_steps > 0:
        model.train()
        criterion.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        steps_run = 0
        for batch_index, (metas, inputs, targets) in enumerate(loader):
            inputs, targets = move(inputs, device), move(targets, device)
            outputs = forward(model, backbone, inputs, targets, metas, epoch=0)
            native_out = outputs.get("native_output", outputs)
            loss, _ = criterion(native_out, targets, 0)
            for module in model.modules():
                if hasattr(module, "update_top1_ema"):
                    top1 = extract_top1_slots(native_out, targets)
                    module.update_top1_ema(top1 % module.num_queries if top1 is not None else None, 0)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite smoke loss at batch {batch_index}")
            loss.backward()
            total_loss += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), p["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            steps_run += 1
            if steps_run >= smoke_steps:
                break
        val_subset = Subset(validation, range(min(len(validation), int(p["eval_batch_size"]))))
        val_preds = predict_continuous(model, val_subset, config, device)
        smoke_result = {
            "status": "smoke_passed",
            "stage": "stage1",
            "backbone": backbone,
            "method": method,
            "steps": steps_run,
            "loss": round(total_loss / max(1, steps_run), 4),
            "val_samples": len(val_preds),
        }
        print(json.dumps(smoke_result), flush=True)
        return smoke_result

    selector = Selector("Val mAP", patience=patience, mode="max")
    epoch = 0
    history: list[dict[str, Any]] = []

    def payload() -> dict[str, Any]:
        return {
            "identity": identity,
            "stage": "gmr",
            "config": config,
            "source": source,
            "train_val_assets": assets,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "selector": selector.state_dict(),
            "epoch": epoch,
            "rng": ck.rng_state(generator),
            "history": history,
        }

    saved = None
    if resume:
        for path in (last_path, best_path):
            if path.is_file():
                snapshot = ck.load(path, identity=identity, stage="gmr")
                if saved is None or snapshot["epoch"] > saved["epoch"]:
                    saved = snapshot
    if saved is not None:
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        selector = Selector.from_state(saved["selector"])
        epoch = saved["epoch"]
        history = saved["history"]
        ck.restore_rng(saved["rng"], generator)
        del saved
    else:
        dump_json(directory / "config.json", config)

    stop_requested: list[int] = []
    previous_handlers: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        def _request_stop(signum, _frame):
            stop_requested.append(signum)

        previous_handlers = {
            sig: signal.signal(sig, _request_stop)
            for sig in (signal.SIGTERM, signal.SIGINT)
        }

    t_start = time.monotonic()
    try:
        while epoch < max_epochs and selector.stale < selector.patience:
            t_ep = time.monotonic()
            model.train()
            criterion.train()
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            batches = len(loader)
            for batch_index, (metas, inputs, targets) in enumerate(loader):
                if stop_requested:
                    print(json.dumps({"backbone": backbone, "method": method, "status": "interrupted", "epoch": epoch}), flush=True)
                    return {"status": "interrupted", "epoch": epoch}
                inputs, targets = move(inputs, device), move(targets, device)
                outputs = forward(model, backbone, inputs, targets, metas, epoch=epoch)
                native_out = outputs.get("native_output", outputs)
                loss, _ = criterion(native_out, targets, epoch)
                for module in model.modules():
                    if hasattr(module, "update_top1_ema"):
                        top1 = extract_top1_slots(native_out, targets)
                        module.update_top1_ema(top1 % module.num_queries if top1 is not None else None, epoch)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch} batch {batch_index}")
                loss.backward()
                total_loss += float(loss.detach())
                torch.nn.utils.clip_grad_norm_(model.parameters(), p["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            epoch += 1
            val_preds = predict_continuous(model, validation, config, device)
            val_metrics = evaluate_qvm2_gmr(val_preds, validation.data)
            val_map = float(val_metrics["brief"]["mAP"])
            decision = selector.update(epoch, val_map)
            improved = decision["improved"]

            history.append(
                {
                    "epoch": epoch,
                    "loss": round(total_loss / batches, 4),
                    "val_mAP": val_map,
                    "val_multi_ap": val_metrics["brief"]["Multi.AP"],
                    "val_multimoment_recall_at3": val_metrics["brief"]["mR+@3"],
                    "val_pred_pct": val_metrics["brief"]["Pred%"],
                    "val_auroc": round(float(val_metrics["brief"]["AUROC"]), 2),
                    "improved": improved,
                    "stale": selector.stale,
                    "sec": round(time.monotonic() - t_ep, 1),
                }
            )
            state = payload()
            if archive_epochs:
                ck.save(
                    archive_dir / f"epoch_{epoch:04d}.pt",
                    {
                        "identity": identity,
                        "stage": "gmr",
                        "epoch": epoch,
                        "config": config,
                        "model": state["model"],
                        "validation": val_metrics["brief"],
                    },
                )
            if improved:
                ck.save(best_path, state)
                dump_json(directory / "best_val_metrics.json", val_metrics)
                dump_jsonl(directory / "best_val_predictions.jsonl", val_preds)
            ck.save(last_path, state)
            dump_jsonl(directory / "history.jsonl", history)

            print(
                json.dumps(
                    {
                        "stage": "stage1",
                        "backbone": backbone,
                        "method": method,
                        "device": device,
                        "epoch": epoch,
                        "val_mAP": val_map,
                        "val_MultiAP": val_metrics["brief"]["Multi.AP"],
                        "val_Pred%": val_metrics["brief"]["Pred%"],
                        "val_AUROC": round(float(val_metrics["brief"]["AUROC"]), 2),
                        "best": round(selector.best, 2),
                        "stale": selector.stale,
                        "loss": round(total_loss / batches, 4),
                        "ep_sec": round(time.monotonic() - t_ep, 1),
                    }
                ),
                flush=True,
            )
            if stop_requested:
                return {"status": "interrupted", "epoch": epoch}

        best_state = ck.load(best_path, identity=identity, stage="gmr")
        if best_state["epoch"] != selector.best_epoch:
            raise ValueError("Selected epoch does not match best.pt")
        model.load_state_dict(best_state["model"], strict=True)
        val_preds_best = predict_continuous(model, validation, config, device)
        dump_json(directory / "best_val_metrics.json", evaluate_qvm2_gmr(val_preds_best, validation.data))
        dump_jsonl(directory / "best_val_predictions.jsonl", val_preds_best)
        test_preds = predict_continuous(model, test_ds, config, device)
        test_metrics = evaluate_qvm2_gmr(test_preds, test_ds.data)
        dump_jsonl(directory / "test_predictions.jsonl", test_preds)
        dump_json(directory / "test_metrics.json", test_metrics)

        completed = {
            "status": "complete",
            "stage": "stage1",
            "backbone": backbone,
            "method": method,
            "dataset": "QV-M2-GMR",
            "identity": identity,
            "split_sha256": split_hashes,
            "completed_epoch": epoch,
            "best_epoch": selector.best_epoch,
            "best_val_mAP": round(selector.best, 2),
            "test_brief": test_metrics["brief"],
            "total_sec": round(time.monotonic() - t_start, 1),
            "best_sha256": sha256(best_path),
            "test_used_for_selection": False,
        }
        dump_json(directory / "complete.json", completed)
        print(json.dumps({"FINAL": completed}, ensure_ascii=False), flush=True)
        return completed
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, choices=sorted(SPECS))
    parser.add_argument("--method", required=True, choices=QVM2_METHODS)
    parser.add_argument("--exp-root", type=Path, default=None, help="Output workspace root (default: runs/qvm2_gmr)")
    parser.add_argument("--data-root", type=Path, default=None, help="QV-M^2 data root (default: data/qvm2_gmr)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-epochs", type=int, default=260)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--archive-epochs", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run a fast 2-batch smoke check")
    parser.add_argument("--smoke-steps", type=int, default=0, help="Run N training batches as a fast smoke check")
    args = parser.parse_args(argv)
    if args.max_epochs < 1 or args.patience < 1:
        parser.error("--max-epochs and --patience must be positive")
    if args.smoke_steps < 0:
        parser.error("--smoke-steps must be non-negative")
    smoke_steps = args.smoke_steps if args.smoke_steps > 0 else (2 if args.smoke else 0)
    train_stage1(
        args.backbone,
        args.method,
        args.exp_root,
        data_root=args.data_root,
        device=args.device,
        max_epochs=args.max_epochs,
        patience=args.patience,
        resume=args.resume,
        archive_epochs=args.archive_epochs,
        smoke_steps=smoke_steps,
    )


if __name__ == "__main__":
    main()
