"""Stage-1 DETR (Baseline / +DMMA / ABC) and Joint-FT training runner.

Strict validation-only checkpoint selection (`test_used_for_selection=False`):
test split annotations are never opened during training.
  - `stage='gmr'`:     Stage-1 training selected by validation mAP (mode='max').
  - `stage='gmr_geq'`: Joint fine-tuning baseline selected by validation Orc-gap (mode='min').
"""

from __future__ import annotations

import json
import signal
import threading
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .. import checkpoint as ck
from ..backbones.registry import build, forward, get_spec
from ..config import compose_config
from ..data import SoccerDataset, collate, move
from ..evaluation import evaluate
from ..evaluation.inference import predict
from ..io import dump_json, dump_jsonl, fingerprint, sha256
from ..modules.geq import GEQFull
from ..paths import checkpoint_path as resolve_checkpoint_path, ensure_output_dir
from ..selection import Selector, score


def extract_top1_slots(outputs: dict[str, Any], targets: dict[str, Any]) -> torch.Tensor | None:
    """Return top-1 winning query slot index per positive query in the batch (for DQR EMA)."""
    pos_mask = targets.get("exist_label", None)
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

    pos_foreground = foreground[pos_indices]
    top1_slots = pos_foreground.argmax(dim=-1)
    return top1_slots.detach()


def train(
    config: dict[str, Any],
    output: str | Path,
    stage: str = "gmr",
    device: str = "cuda:0",
    baseline: str | Path | None = None,
    resume: bool = False,
    smoke_steps: int = 0,
) -> dict[str, Any]:
    """Run Stage-1 (`stage='gmr'`) or Joint-FT (`stage='gmr_geq'`) training with run lock."""
    directory = Path(output).resolve()
    if stage not in ("gmr", "gmr_geq"):
        raise ValueError(f"Unknown stage: {stage!r}; expected 'gmr' or 'gmr_geq'")
    with ck.run_lock(directory):
        return _train(config, directory, stage, device, baseline, resume, smoke_steps=int(smoke_steps))


def _train(
    config: dict[str, Any],
    directory: Path,
    stage: str,
    device: str,
    baseline: str | Path | None,
    resume: bool,
    smoke_steps: int = 0,
) -> dict[str, Any]:
    p = config["protocol"]
    spec = get_spec(config["backbone"])
    training = SoccerDataset(config, "train", spec)
    validation = SoccerDataset(config, "val", spec)
    if not len(training) or not len(validation):
        raise ValueError("Train and Val splits must be nonempty")
    if {Path(r["vid"]).stem for r in training.data} & {Path(r["vid"]).stem for r in validation.data}:
        raise ValueError("Train/Val video leakage detected")

    source = ck.source_identity()
    assets = ck.asset_identity([training, validation])
    identity = fingerprint(
        dict(config=config["identity"], source=source, train_val_assets=assets, stage=stage)
    )

    if smoke_steps == 0 and (directory / "complete.json").exists():
        completed = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
        if completed.get("status") == "complete" and (directory / "best.pt").exists():
            if completed.get("identity") != identity:
                raise ValueError(f"Completed run has a different identity: {directory}")
            if sha256(directory / "best.pt") == completed.get("best_sha256"):
                print(f"Run in {directory} is already complete.", flush=True)
                return completed

    if smoke_steps == 0 and (directory / "last.pt").exists() and not resume:
        raise ValueError(
            f"Existing last.pt in {directory}: pass resume=True to continue, or use a fresh directory"
        )
    if resume and not (directory / "last.pt").is_file():
        raise FileNotFoundError(f"Resume requires existing last.pt in {directory}")

    ck.seed_all(int(p["seed"]))
    baseline_sha = None
    native_epoch_offset = 0
    s1_state_dict = None

    if stage == "gmr_geq":
        if baseline is None:
            raise ValueError("stage='gmr_geq' (Joint FT) requires a finalized Stage-1 checkpoint")
        baseline_path = Path(baseline).resolve()
        if not baseline_path.is_file():
            raise FileNotFoundError(f"Stage-1 checkpoint not found: {baseline_path}")
        baseline_sha = sha256(baseline_path)
        initial = ck.load(baseline_path, allow_legacy=True)
        native_epoch_offset = int(initial.get("epoch", 0))
        s1_state_dict = ck.extract_state_dict(initial, preferred_keys=("model", "state_dict", "model_state_dict"))
        if config["backbone"] == "amr":
            config["architecture"]["stage"] = (
                "distill" if any("new_query_embed" in k for k in s1_state_dict) else "pretrain"
            )

    model, criterion = build(config, device)
    if stage == "gmr_geq":
        assert s1_state_dict is not None
        model.load_state_dict(s1_state_dict, strict=True)
        model = GEQFull(model, spec, freeze_base=False).to(device)
        groups = [
            {"params": model.base.parameters(), "lr": float(p.get("geq_lr_native", 1e-5))},
            {"params": model.geq.parameters(), "lr": float(p.get("geq_lr_head", 3e-5))},
        ]
    else:
        groups = [{"params": model.parameters(), "lr": float(p["learning_rate"])}]

    previous: dict[int, Any] = {}
    try:
        optimizer = torch.optim.AdamW(groups, weight_decay=float(p["weight_decay"]))
        generator = torch.Generator().manual_seed(int(p["seed"]))
        loader = DataLoader(
            training,
            batch_size=int(p["batch_size"]),
            shuffle=True,
            generator=generator,
            collate_fn=collate,
            num_workers=0 if smoke_steps > 0 else int(p["workers"]),
        )
        maximum = int(p.get("geq_max_epochs", 200) if stage == "gmr_geq" else p["max_epochs"])

        if stage == "gmr_geq":
            patience = int(p.get("geq_patience", 20))
            selector = Selector("Val Orc-gap (%)", patience=patience, mode="min")
        else:
            patience = int(p["patience"])
            selector = Selector("Val mAP", patience=patience, mode="max")

        epoch = 0
        history: list[dict[str, Any]] = []

        def payload() -> dict[str, Any]:
            return dict(
                identity=identity,
                stage=stage,
                config=config,
                source=source,
                train_val_assets=assets,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                selector=selector.state_dict(),
                epoch=epoch,
                rng=ck.rng_state(generator),
                history=history,
                baseline_sha256=baseline_sha,
                test_used_for_selection=False,
            )

        if resume:
            saved = ck.load(directory / "last.pt", identity=identity, stage=stage)
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            selector = Selector.from_state(saved["selector"])
            epoch = int(saved["epoch"])
            history = list(saved["history"])
            ck.restore_rng(saved["rng"], generator)
            dump_jsonl(directory / "history.jsonl", history)
        else:
            dump_json(directory / "config.json", config)
            ck.save(directory / "last.pt", payload())

        stop_requested: list[int] = []

        def request_stop(signum, frame):
            stop_requested.append(signum)

        if threading.current_thread() is threading.main_thread():
            previous = {s: signal.signal(s, request_stop) for s in (signal.SIGTERM, signal.SIGINT)}

        accum = int(p["accumulation"])
        grad_clip = float(p["gradient_clip"])
        while epoch < maximum and selector.stale < selector.patience:
            model.train()
            criterion.train()
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            batches = len(loader)
            effective_batches = min(batches, smoke_steps) if smoke_steps > 0 else batches
            for batch_index, (metas, inputs, targets) in enumerate(loader):
                if stop_requested:
                    return dict(
                        status="interrupted",
                        resume_from=str(directory / "last.pt"),
                        completed_epoch=epoch,
                    )
                inputs, targets = move(inputs, device), move(targets, device)
                outputs = forward(
                    model,
                    config["backbone"],
                    inputs,
                    targets=targets,
                    metas=metas,
                    epoch=native_epoch_offset + epoch,
                )
                native_out = outputs.get("native_output", outputs)
                loss, _ = criterion(native_out, targets, epoch)
                for module in model.modules():
                    if hasattr(module, "update_top1_ema"):
                        top1 = extract_top1_slots(native_out, targets)
                        if top1 is not None:
                            module.update_top1_ema(top1 % module.num_queries, epoch)
                if stage == "gmr_geq":
                    loss = loss + F.binary_cross_entropy_with_logits(
                        outputs["geq_logit"], targets["exist_label"]
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                window_start = (batch_index // accum) * accum
                window_size = min(accum, effective_batches - window_start)
                (loss / window_size).backward()
                total_loss += float(loss.detach())
                if (batch_index + 1) % accum == 0 or batch_index + 1 == effective_batches:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), grad_clip, error_if_nonfinite=True
                    )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                if smoke_steps > 0 and batch_index + 1 >= smoke_steps:
                    break

            epoch += 1
            predictions = predict(model, validation, config, device)
            metrics = evaluate(predictions, validation.data)
            value = score(stage, metrics)
            decision = selector.update(epoch, value)
            improved = decision["improved"]

            refresh_stats: dict[str, Any] = {}
            for module in model.modules():
                if hasattr(module, "actual_refresh_count") and hasattr(module, "top1_ema"):
                    refresh_stats = {
                        "actual_refresh_count": int(module.actual_refresh_count.item()),
                        "opportunity_count": int(module.opportunity_count.item()),
                        "top1_ema": [round(float(x), 4) for x in module.top1_ema.cpu().tolist()],
                    }
                    break

            history.append(
                dict(
                    epoch=epoch,
                    loss=total_loss / max(1, effective_batches),
                    selection_score=value,
                    improved=improved,
                    stale=selector.stale,
                    metrics=metrics,
                    refresh_stats=refresh_stats,
                )
            )
            state = payload()
            if improved:
                ck.save(directory / "best.pt", state)
                dump_json(directory / "best_val_metrics.json", metrics)
                dump_jsonl(directory / "best_val_predictions.jsonl", predictions)
            ck.save(directory / "last.pt", state)
            dump_jsonl(directory / "history.jsonl", history)

            log_dict: dict[str, Any] = dict(
                stage=stage,
                backbone=config["backbone"],
                epoch=epoch,
                score=round(value, 2),
                best=round(selector.best, 2),
                stale=selector.stale,
                loss=round(total_loss / max(1, effective_batches), 4),
            )
            if "orc_gap" in metrics:
                log_dict["orc_gap"] = metrics["orc_gap"]["gap_pct"]
                log_dict["auc"] = metrics["orc_gap"]["g1_auc_pct"]
                log_dict["oracle"] = metrics["orc_gap"]["oracle_g1_pct"]
            if refresh_stats and refresh_stats.get("opportunity_count", 0) > 0:
                log_dict["refresh_rate"] = round(
                    refresh_stats["actual_refresh_count"]
                    / max(1, refresh_stats["opportunity_count"]),
                    4,
                )
            print(json.dumps(log_dict), flush=True)

            if smoke_steps > 0:
                return dict(
                    status="smoke_complete",
                    stage=stage,
                    backbone=config["backbone"],
                    identity=identity,
                    completed_epoch=epoch,
                    best_epoch=selector.best_epoch,
                    best_score=selector.best,
                    metric=selector.metric,
                    smoke_steps=smoke_steps,
                    best_sha256=sha256(directory / "best.pt"),
                    test_used_for_selection=False,
                )

            if stop_requested:
                return dict(
                    status="interrupted",
                    resume_from=str(directory / "last.pt"),
                    completed_epoch=epoch,
                )

        completed = dict(
            status="complete",
            stage=stage,
            backbone=config["backbone"],
            identity=identity,
            completed_epoch=epoch,
            best_epoch=selector.best_epoch,
            best_score=selector.best,
            metric=selector.metric,
            reason="patience" if selector.stale >= selector.patience else "max_epochs",
            best_sha256=sha256(directory / "best.pt"),
            source=source,
            train_val_assets=assets,
            baseline_sha256=baseline_sha,
            test_used_for_selection=False,
        )
        dump_json(directory / "complete.json", completed)
        return completed
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        if hasattr(model, "close"):
            model.close()


def train_stage1(
    backbone: str,
    method: str = "dmma",
    output: str | Path | None = None,
    device: str = "cuda:0",
    stage1_checkpoint: str | Path | None = None,
    max_epochs: int | None = None,
    patience: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    workers: int | None = None,
    resume: bool = False,
    overrides: dict[str, Any] | None = None,
    smoke_steps: int = 0,
) -> dict[str, Any]:
    """High-level entrypoint composing hierarchical configs and running Stage-1 or Joint-FT."""
    torch.set_num_threads(2)
    is_joint_ft = method in ("joint-ft", "joint_ft")
    exp_name = "joint_ft" if is_joint_ft else method
    proto_ov: dict[str, Any] = {}
    if max_epochs is not None:
        proto_ov["geq_max_epochs" if is_joint_ft else "max_epochs"] = int(max_epochs)
    if patience is not None:
        proto_ov["geq_patience" if is_joint_ft else "patience"] = int(patience)
    if batch_size is not None:
        proto_ov["batch_size"] = int(batch_size)
    if learning_rate is not None:
        proto_ov["learning_rate"] = float(learning_rate)
    if workers is not None:
        proto_ov["workers"] = int(workers)

    merged_ov: dict[str, Any] = dict(overrides or {})
    if proto_ov:
        merged_ov.setdefault("protocol", {})
        merged_ov["protocol"] = {**merged_ov["protocol"], **proto_ov}

    config = compose_config(backbone, experiment=exp_name, split="val", overrides=merged_ov or None)
    out_dir = ensure_output_dir(output, f"training/{backbone}/{method}")

    stage = "gmr_geq" if is_joint_ft else "gmr"
    base_ckpt = None
    if is_joint_ft:
        base_ckpt = (
            Path(stage1_checkpoint).resolve()
            if stage1_checkpoint is not None
            else resolve_checkpoint_path(backbone, "dmma", must_exist=True)
        )
    return train(
        config,
        out_dir,
        stage=stage,
        device=device,
        baseline=base_ckpt,
        resume=resume,
        smoke_steps=smoke_steps,
    )
