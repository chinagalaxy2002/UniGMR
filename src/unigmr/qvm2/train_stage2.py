"""Stage-2 Frozen GEQ training with Val-AUROC selection on QV-M^2-GMR."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from unigmr import checkpoint as ck
from unigmr.backbones.registry import SPECS, forward, get_spec
from unigmr.data import collate, move
from unigmr.evaluation.official.metrics import compute_gmr_cls
from unigmr.io import dump_json, dump_jsonl, fingerprint, read_json, read_jsonl, sha256
from unigmr.modules.geq import GEQFull
from unigmr.paths import checkpoint_path, ensure_output_dir
from unigmr.qvm2.train_stage1 import (
    QVM2_METHODS,
    QVM2GMRDataset,
    build_qvm2_backbone,
    build_qvm2_config,
    evaluate_qvm2_gmr,
    predict_continuous,
    resolve_qvm2_data_root,
    verify_qvm2_split_features,
)
from unigmr.selection import Selector


class FrozenGEQ(GEQFull):
    """Frozen Stage-1 backbone wrapped with a trainable ``GlobalEventQueryHead``."""

    def __init__(self, base: torch.nn.Module, spec: Any) -> None:
        super().__init__(base, spec, freeze_base=True)
        self.base.requires_grad_(False)
        self.base.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def __enter__(self) -> "FrozenGEQ":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def state_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def combine_stage1_windows(
    stage1_source: str | Path | list[dict[str, Any]],
    geq_predictions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Preserve Stage-1 localization spans exactly and substitute GEQ existence scores by qid."""
    stage1_rows = read_jsonl(stage1_source) if isinstance(stage1_source, (str, Path)) else list(stage1_source)
    geq_by_qid = {row["qid"]: row for row in geq_predictions}
    stage1_qids = {row["qid"] for row in stage1_rows}
    if len(stage1_rows) != len(stage1_qids) or len(geq_predictions) != len(geq_by_qid) or stage1_qids != geq_by_qid.keys():
        raise ValueError("Stage-1 and GEQ predictions must match one-to-one by qid")
    combined = []
    for row in stage1_rows:
        geq = geq_by_qid[row["qid"]]
        if row["vid"] != geq["vid"]:
            raise ValueError(f"Stage-1 and GEQ video mismatch for qid={row['qid']}")
        combined.append({**row, "pred_exist_score": geq["pred_exist_score"]})
    return combined


def train_stage2(
    backbone: str,
    method: str,
    exp_root: str | Path | None = None,
    *,
    data_root: str | Path | None = None,
    stage1_checkpoint: str | Path | None = None,
    device: str = "cuda:0",
    max_epochs: int = 200,
    patience: int = 20,
    resume: bool = False,
    archive_epochs: bool = False,
    smoke_steps: int = 0,
) -> dict[str, Any]:
    """Train Stage-2 Frozen GEQ over a completed Stage-1 QV-M^2-GMR checkpoint."""
    root = ensure_output_dir(exp_root, "qvm2_gmr") if exp_root is None else Path(exp_root).expanduser().resolve()
    resolved_data_root = resolve_qvm2_data_root(root, data_root)
    s2_dir = root / "runs" / "stage2" / backbone / method
    with ck.run_lock(s2_dir):
        return _train_stage2_locked(
            backbone,
            method,
            root,
            resolved_data_root,
            s2_dir,
            stage1_checkpoint,
            device,
            max_epochs,
            patience,
            resume,
            archive_epochs,
            smoke_steps,
        )


def _train_stage2_locked(
    backbone: str,
    method: str,
    exp_root: Path,
    data_root: Path,
    s2_dir: Path,
    stage1_checkpoint: str | Path | None,
    device: str,
    max_epochs: int,
    patience: int,
    resume: bool,
    archive_epochs: bool,
    smoke_steps: int = 0,
) -> dict[str, Any]:
    s1_dir = exp_root / "runs" / "stage1" / backbone / method
    using_external_s1 = stage1_checkpoint is not None
    if stage1_checkpoint is not None:
        s1_ckpt = Path(stage1_checkpoint).expanduser().resolve()
    elif (s1_dir / "best.pt").is_file():
        s1_ckpt = s1_dir / "best.pt"
    elif smoke_steps > 0:
        cand = checkpoint_path(backbone, f"qvm2_stage1_{method}", must_exist=False)
        if cand.is_file():
            s1_ckpt = cand
            using_external_s1 = True
        else:
            raise FileNotFoundError(
                f"Missing Stage-1 checkpoint at {s1_dir / 'best.pt'} or {cand}. "
                "Run `python -m unigmr.qvm2.train_stage1` first or pass --stage1-checkpoint."
            )
    else:
        raise FileNotFoundError(
            f"Missing completed Stage-1 checkpoint at {s1_dir / 'best.pt'}. "
            "Run `python -m unigmr.qvm2.train_stage1` first, or pass --stage1-checkpoint "
            f"(e.g., checkpoints/qvm2/stage1/{backbone}/{method}/best.pt)."
        )

    if not s1_ckpt.is_file():
        raise FileNotFoundError(f"Stage-1 checkpoint not found: {s1_ckpt}")

    s1_best_sha256 = sha256(s1_ckpt)
    s1_complete: dict[str, Any] = {}
    if not using_external_s1:
        s1_complete_path = s1_dir / "complete.json"
        if not s1_complete_path.is_file():
            raise FileNotFoundError(f"Missing Stage-1 completion record: {s1_complete_path}")
        s1_complete = read_json(s1_complete_path)
        if s1_complete.get("status") != "complete" or s1_complete.get("best_sha256") != s1_best_sha256:
            raise ValueError(f"Stage-1 checkpoint does not match completed run: {s1_ckpt}")

    data_config = build_qvm2_config(backbone, method, data_root, max_epochs=260, patience=50, workers=0 if smoke_steps > 0 else 2)
    for split_key in ("train", "val", "test_standard"):
        split_path = Path(data_config["data"]["splits"][split_key])
        if not split_path.is_file():
            raise FileNotFoundError(
                f"Missing QV-M^2-GMR annotation file for {split_key!r}: {split_path}. "
                "Run `bash scripts/setup_symlinks.sh <assets_root>`, set UNIGMR_ASSETS, or pass --data-root."
            )

    saved = ck.load(s1_ckpt, stage="gmr")
    config = saved["config"]
    saved_family = "dmma" if config.get("_method") in ("e9", "dmma") else "baseline"
    if config["backbone"] != backbone or saved_family != method:
        raise ValueError(f"Stage-1 checkpoint has wrong backbone or method: {s1_ckpt}")
    config["data"] = data_config["data"]
    p = config["protocol"]
    spec = get_spec(backbone)

    training = QVM2GMRDataset(config, "train", spec)
    validation = QVM2GMRDataset(config, "val", spec)
    test_ds = QVM2GMRDataset(config, "test_standard", spec)

    verify_qvm2_split_features(training, "train", data_root)
    verify_qvm2_split_features(validation, "val", data_root)
    verify_qvm2_split_features(test_ds, "test", data_root)

    if "split_sha256" in s1_complete:
        ann_dir = training.path.parent
        audit_path = ann_dir / "SPLIT_AUDIT.json"
        split_hashes = {
            "train": sha256(training.path),
            "val": sha256(validation.path),
            "test": sha256(test_ds.path),
            "audit": sha256(audit_path) if audit_path.is_file() else None,
        }
        if split_hashes != s1_complete["split_sha256"]:
            raise ValueError(f"Stage-2 dataset differs from completed Stage-1 run: {s1_dir}")

    archive_dir = None
    if archive_epochs and smoke_steps <= 0:
        archive_dir = exp_root / "checkpoint_backups" / "stage2" / backbone / method
        archive_dir.mkdir(parents=True, exist_ok=True)
        frozen_ckpt = archive_dir / f"base_{s1_best_sha256}.pt"
        if not frozen_ckpt.exists():
            os.link(s1_ckpt, frozen_ckpt)

    if smoke_steps <= 0:
        stage1_pred_paths = (
            (s1_dir / "best_val_predictions.jsonl", s1_dir / "test_predictions.jsonl")
            if not using_external_s1
            else ()
        )
        identity = fingerprint(
            {
                "s1_best_sha256": s1_best_sha256,
                "source": ck.source_identity(),
                "backbone": backbone,
                "method": method,
                "dataset": "qv_m2_gmr",
                "max_epochs": max_epochs,
                "patience": patience,
                "stage1_inputs": {
                    str(path): sha256(path)
                    for path in (training.path, validation.path, test_ds.path, *stage1_pred_paths)
                },
            }
        )

        if (s2_dir / "complete.json").is_file():
            complete = read_json(s2_dir / "complete.json")
            if complete.get("identity") != identity:
                raise ValueError(f"Completed Stage-2 run does not match requested configuration: {s2_dir}")
            if (
                complete.get("status") != "complete"
                or complete.get("exact_localization_parity") is not True
                or complete.get("best_sha256") != sha256(s2_dir / "best.pt")
            ):
                raise ValueError(f"Invalid completed Stage-2 checkpoint: {s2_dir}")
            for name in ("test_metrics.json", "best_val_predictions.jsonl", "test_predictions.jsonl"):
                if not (s2_dir / name).is_file():
                    raise FileNotFoundError(s2_dir / name)
            print(f"[qvm2-stage2 {backbone}/{method}] Already complete.", flush=True)
            return complete

        last = s2_dir / "last.pt"
        if not resume and last.is_file():
            raise ValueError(f"Stage-2 checkpoint already exists; pass resume=True: {s2_dir}")

    ck.seed_all(p["seed"])
    torch.set_num_threads(2)
    base, _ = build_qvm2_backbone(config, device)
    base.load_state_dict(saved["model"], strict=True)
    model = FrozenGEQ(base, spec).to(device)
    base_digest = state_digest(model.base)

    previous_handlers: dict[int, Any] = {}
    try:
        optimizer = torch.optim.AdamW(model.geq.parameters(), lr=p.get("geq_lr_head", 3e-5), weight_decay=p["weight_decay"])
        generator = torch.Generator().manual_seed(p["seed"])
        pin_mem = str(device).startswith("cuda")
        loader = DataLoader(
            training,
            batch_size=p["batch_size"],
            shuffle=True,
            generator=generator,
            collate_fn=collate,
            num_workers=0,
            pin_memory=pin_mem,
        )

        if smoke_steps > 0:
            initial_geq_digest = state_digest(model.geq)
            model.train()
            if any(m.training for m in model.base.modules()):
                raise RuntimeError("Frozen Stage-1 base must stay in eval mode")
            total_loss = 0.0
            steps_run = 0
            for idx, (metas, inputs, targets) in enumerate(loader):
                optimizer.zero_grad(set_to_none=True)
                outputs = forward(model, backbone, move(inputs, device), metas=metas)
                if outputs["native_output"]["pred_spans"].requires_grad:
                    raise RuntimeError("Frozen localization entered gradient graph")
                loss = F.binary_cross_entropy_with_logits(outputs["geq_logit"], targets["exist_label"].to(device))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite GEQ smoke loss at step {idx}")
                loss.backward()
                if any(param.grad is not None for param in model.base.parameters()):
                    raise RuntimeError("Frozen Stage-1 parameters received gradients")
                if not all(param.grad is not None for param in model.geq.parameters()):
                    raise RuntimeError("Missing GEQ gradients")
                torch.nn.utils.clip_grad_norm_(model.geq.parameters(), p["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
                total_loss += float(loss.detach())
                steps_run += 1
                if steps_run >= smoke_steps:
                    break
            if state_digest(model.base) != base_digest:
                raise RuntimeError("Frozen Stage-1 base mutated during Stage-2 smoke test")
            if state_digest(model.geq) == initial_geq_digest:
                raise RuntimeError("GEQ parameters did not update during Stage-2 smoke test")
            smoke_result = {
                "status": "smoke_passed",
                "stage": "stage2",
                "backbone": backbone,
                "method": method,
                "steps": steps_run,
                "loss": round(total_loss / max(1, steps_run), 4),
                "base_digest": base_digest,
            }
            print(json.dumps(smoke_result), flush=True)
            return smoke_result

        selector = Selector("Val AUROC (%)", patience=patience, mode="max")
        history: list[dict[str, Any]] = []
        best_geq = None
        start_epoch = 1
        if resume and last.is_file():
            previous = ck.load(last, identity=identity, stage=f"frozen_{method}_geq_resume")
            model.geq.load_state_dict(previous["geq"], strict=True)
            optimizer.load_state_dict(previous["optimizer"])
            selector = Selector.from_state(previous["selector"])
            best_geq = previous["best_geq"]
            history = previous["history"]
            start_epoch = previous["epoch"] + 1
            ck.restore_rng(previous["rng"], generator)

        stop_requested: list[int] = []
        if threading.current_thread() is threading.main_thread():
            def _request_stop(signum, _frame):
                stop_requested.append(signum)

            previous_handlers = {
                sig: signal.signal(sig, _request_stop)
                for sig in (signal.SIGTERM, signal.SIGINT)
            }

        t_start = time.monotonic()
        for epoch in range(start_epoch, max_epochs + 1):
            if selector.stale >= patience:
                break
            t_ep = time.monotonic()
            model.train()
            if any(m.training for m in model.base.modules()):
                raise RuntimeError("Frozen Stage-1 base must stay in eval mode")

            total_loss = 0.0
            for idx, (metas, inputs, targets) in enumerate(loader):
                if stop_requested:
                    return {"status": "interrupted", "epoch": epoch - 1}
                optimizer.zero_grad(set_to_none=True)
                outputs = forward(model, backbone, move(inputs, device), metas=metas)
                if outputs["native_output"]["pred_spans"].requires_grad:
                    raise RuntimeError("Frozen localization entered gradient graph")
                loss = F.binary_cross_entropy_with_logits(outputs["geq_logit"], targets["exist_label"].to(device))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite GEQ loss at epoch {epoch}")
                loss.backward()
                if idx == 0:
                    if any(param.grad is not None for param in model.base.parameters()):
                        raise RuntimeError("Frozen Stage-1 parameters received gradients")
                    if not all(param.grad is not None for param in model.geq.parameters()):
                        raise RuntimeError("Missing GEQ gradients")
                torch.nn.utils.clip_grad_norm_(model.geq.parameters(), p["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
                total_loss += float(loss.detach())

            if state_digest(model.base) != base_digest:
                raise RuntimeError("Frozen Stage-1 base mutated during Stage-2 training")

            val_preds = predict_continuous(model, validation, config, device)
            val_auroc = float(compute_gmr_cls(val_preds, validation.data)["AUROC"])
            decision = selector.update(epoch, val_auroc)
            improved = decision["improved"]
            if improved:
                best_geq = {k: v.detach().cpu().clone() for k, v in model.geq.state_dict().items()}

            row = {
                "stage": "stage2",
                "backbone": backbone,
                "method": method,
                "device": device,
                "epoch": epoch,
                "loss": round(total_loss / len(loader), 4),
                "val_AUROC": round(val_auroc, 2),
                "best": round(selector.best, 2),
                "improved": improved,
                "stale": selector.stale,
                "ep_sec": round(time.monotonic() - t_ep, 1),
            }
            if archive_dir is not None:
                ck.save(
                    archive_dir / f"epoch_{epoch:04d}.pt",
                    {
                        "stage": f"frozen_{method}_geq",
                        "epoch": epoch,
                        "identity": identity,
                        "geq": model.geq.state_dict(),
                        "s1_best_sha256": s1_best_sha256,
                        "base_digest": base_digest,
                        "validation": row,
                    },
                )
            history.append(row)
            ck.save(
                last,
                {
                    "identity": identity,
                    "stage": f"frozen_{method}_geq_resume",
                    "epoch": epoch,
                    "geq": model.geq.state_dict(),
                    "best_geq": best_geq,
                    "optimizer": optimizer.state_dict(),
                    "selector": selector.state_dict(),
                    "history": history,
                    "rng": ck.rng_state(generator),
                },
            )
            dump_jsonl(s2_dir / "history.jsonl", history)
            print(json.dumps(row), flush=True)
            if stop_requested:
                return {"status": "interrupted", "epoch": epoch}

        if best_geq is None:
            raise RuntimeError("No best GEQ checkpoint selected")
        model.geq.load_state_dict(best_geq, strict=True)
        model.eval()

        s1_val_source = (
            s1_dir / "best_val_predictions.jsonl"
            if (not using_external_s1 and (s1_dir / "best_val_predictions.jsonl").is_file())
            else predict_continuous(model.base, validation, config, device)
        )
        s1_test_source = (
            s1_dir / "test_predictions.jsonl"
            if (not using_external_s1 and (s1_dir / "test_predictions.jsonl").is_file())
            else predict_continuous(model.base, test_ds, config, device)
        )
        val_preds_best = combine_stage1_windows(
            s1_val_source,
            predict_continuous(model, validation, config, device),
        )
        test_preds_best = combine_stage1_windows(
            s1_test_source,
            predict_continuous(model, test_ds, config, device),
        )
        if state_digest(model.base) != base_digest:
            raise RuntimeError("Frozen Stage-1 base mutated during evaluation")

        val_metrics = evaluate_qvm2_gmr(val_preds_best, validation.data)
        test_metrics = evaluate_qvm2_gmr(test_preds_best, test_ds.data)

        ck.save(
            s2_dir / "best.pt",
            {
                "identity": identity,
                "stage": f"frozen_{method}_geq",
                "epoch": selector.best_epoch,
                "geq": best_geq,
                "s1_best_sha256": s1_best_sha256,
                "base_digest": base_digest,
            },
        )
        dump_jsonl(s2_dir / "best_val_predictions.jsonl", val_preds_best)
        dump_json(s2_dir / "best_val_metrics.json", val_metrics)
        dump_jsonl(s2_dir / "test_predictions.jsonl", test_preds_best)
        dump_json(s2_dir / "test_metrics.json", test_metrics)

        completed = {
            "status": "complete",
            "identity": identity,
            "stage": "stage2",
            "backbone": backbone,
            "method": method,
            "completed_epoch": len(history),
            "best_epoch": selector.best_epoch,
            "best_val_AUROC": round(selector.best, 2),
            "exact_localization_parity": True,
            "localization_source": "stage1_predictions",
            "test_brief": test_metrics["brief"],
            "total_sec": round(time.monotonic() - t_start, 1),
            "best_sha256": sha256(s2_dir / "best.pt"),
            "s1_best_sha256": s1_best_sha256,
            "test_used_for_selection": False,
        }
        dump_json(s2_dir / "complete.json", completed)
        print(json.dumps({"FINAL": completed}, ensure_ascii=False), flush=True)
        return completed
    finally:
        model.close()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, choices=sorted(SPECS))
    parser.add_argument("--method", required=True, choices=QVM2_METHODS)
    parser.add_argument("--exp-root", type=Path, default=None, help="Output workspace root (default: runs/qvm2_gmr)")
    parser.add_argument("--data-root", type=Path, default=None, help="QV-M^2 data root (default: data/qvm2_gmr)")
    parser.add_argument("--stage1-checkpoint", type=Path, default=None, help="Optional Stage-1 checkpoint override")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--archive-epochs", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run a fast 2-batch frozen-GEQ smoke check")
    parser.add_argument("--smoke-steps", type=int, default=0, help="Run N frozen-GEQ batches as a fast smoke check")
    args = parser.parse_args(argv)
    if args.max_epochs < 1 or args.patience < 1:
        parser.error("--max-epochs and --patience must be positive")
    if args.smoke_steps < 0:
        parser.error("--smoke-steps must be non-negative")
    smoke_steps = args.smoke_steps if args.smoke_steps > 0 else (2 if args.smoke else 0)
    train_stage2(
        args.backbone,
        args.method,
        args.exp_root,
        data_root=args.data_root,
        stage1_checkpoint=args.stage1_checkpoint,
        device=args.device,
        max_epochs=args.max_epochs,
        patience=args.patience,
        resume=args.resume,
        archive_epochs=args.archive_epochs,
        smoke_steps=smoke_steps,
    )


if __name__ == "__main__":
    main()
