"""Stage-2 Decoupled Frozen GEQ training loop.

Promoted cleanly from the Stage-2 GEQ training pipeline: strictly freezes the
entire Stage-1 localization backbone (verified by SHA-256 state digest before
and after every epoch + gradient isolation check), trains only `GEQ` (`q_geq`
and Evidence-Reading blocks `ER_0..ER_{L_enc}`) via BCE loss (`lr=3e-5`), and
selects `best_auroc.pt` (and tracks `best_bce.pt`) strictly on validation
(`test_used_for_selection=False`).
"""

from __future__ import annotations

import hashlib
import json
import signal
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .. import checkpoint as ck
from ..backbones.registry import build, forward, get_spec
from ..config import compose_config, config_from_checkpoint
from ..data import SoccerDataset, collate, move
from ..evaluation import compute_orc_gap
from ..evaluation.inference import export_predictions
from ..io import dump_json, dump_jsonl, fingerprint, read_json, sha256
from ..modules.geq import GEQFull
from ..paths import checkpoint_path as resolve_checkpoint_path, ensure_output_dir
from ..selection import Selector


class FrozenGEQ(GEQFull):
    """GEQFull wrapper that strictly keeps the Stage-1 localization backbone in eval mode."""

    def __init__(self, base: torch.nn.Module, spec: Any) -> None:
        super().__init__(base, spec, freeze_base=True)
        self.base.requires_grad_(False)
        self.base.eval()

    def train(self, mode: bool = True) -> "FrozenGEQ":
        super().train(mode)
        self.base.eval()
        return self


def state_digest(module: torch.nn.Module) -> str:
    """Deterministic SHA-256 digest of every parameter and buffer in `module`."""
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(str((value.shape, value.dtype)).encode("utf-8"))
        digest.update(value.tobytes())
    return digest.hexdigest()


@torch.no_grad()
def validate_geq(
    model: FrozenGEQ,
    dataset: SoccerDataset,
    config: dict[str, Any],
    device: str = "cuda:0",
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Evaluate GEQ head on validation split (exact BCE, AUROC, and Orc-gap)."""
    model.eval()
    predictions: list[dict[str, Any]] = []
    logits_list: list[torch.Tensor] = []
    labels_list: list[torch.Tensor] = []
    loader = DataLoader(
        dataset,
        batch_size=int(config["protocol"]["eval_batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )
    for metas, inputs, targets in loader:
        outputs = forward(model, config["backbone"], move(inputs, device), metas=metas)
        batch_logits = outputs["geq_logit"].reshape(-1)
        logits_list.append(batch_logits.cpu())
        labels_list.append(targets["exist_label"].reshape(-1).cpu())
        rows = export_predictions(outputs.get("native_output", outputs), metas)
        probs = batch_logits.sigmoid().cpu().tolist()
        for row, prob in zip(rows, probs, strict=True):
            row["pred_exist_score"] = float(prob)
        predictions.extend(rows)

    raw = torch.cat(logits_list).to(torch.float64)
    y = torch.cat(labels_list).to(torch.float64)
    if not torch.isfinite(raw).all() or y.unique().numel() != 2:
        raise ValueError("GEQ validation requires finite logits and both positive/negative classes")
    probabilities = raw.sigmoid().numpy()
    val_bce = float(F.binary_cross_entropy_with_logits(raw, y))
    val_auroc = 100.0 * float(roc_auc_score(y.numpy(), raw.numpy()))
    g1_auc, oracle, orc_gap = compute_orc_gap(predictions, dataset.data)
    return predictions, {
        "val_bce": val_bce,
        "val_auroc_exact": val_auroc,
        "val_gmiou_1_auc": g1_auc,
        "val_gmiou_1_oracle": oracle,
        "val_orc_gap": orc_gap,
        "val_score_median": float(np.median(probabilities)),
        "val_score_mean": float(probabilities.mean()),
    }


def _geq_step(
    model: FrozenGEQ,
    backbone: str,
    batch: tuple,
    optimizer: torch.optim.Optimizer,
    gradient_clip: float,
    device: str,
    check_gradients: bool = False,
) -> torch.Tensor:
    metas, inputs, targets = batch
    optimizer.zero_grad(set_to_none=True)
    outputs = forward(model, backbone, move(inputs, device), metas=metas)
    if outputs["native_output"]["pred_spans"].requires_grad:
        raise RuntimeError("Frozen localization entered the gradient graph")
    logits = outputs["geq_logit"].reshape(-1)
    loss = F.binary_cross_entropy_with_logits(logits, targets["exist_label"].to(device).reshape(-1))
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite GEQ presence BCE loss")
    loss.backward()
    if check_gradients:
        if any(par.grad is not None for par in model.base.parameters()):
            raise RuntimeError("Frozen Stage-1 parameters received gradients")
        if not all(par.grad is not None for par in model.geq.parameters()):
            raise RuntimeError("Missing GEQ parameter gradients")
    torch.nn.utils.clip_grad_norm_(model.geq.parameters(), gradient_clip, error_if_nonfinite=True)
    optimizer.step()
    return loss.detach()


def train_stage2_geq(
    backbone: str,
    variant: str = "dmma",
    stage1_checkpoint: str | Path | None = None,
    output: str | Path | None = None,
    device: str = "cuda:0",
    max_epochs: int | None = None,
    patience: int = 20,
    lr_head: float = 3e-5,
    resume: bool = False,
    smoke: bool = False,
    config: dict[str, Any] | None = None,
    smoke_steps: int = 0,
) -> dict[str, Any]:
    """Train Stage-2 Frozen GEQ over a frozen Stage-1 Baseline or +DMMA checkpoint.

    Saves `best_auroc.pt` (authoritative v16 GEQ head), `best_bce.pt`, `last.pt`,
    `history.jsonl`, and `complete.json` with `test_used_for_selection=False`.
    """
    torch.set_num_threads(2)
    is_baseline = variant in ("baseline", "baseline-geq", "baseline_geq")
    base_key = "baseline" if is_baseline else "dmma"
    mode = f"frozen_{base_key}_geq"

    ckpt_path = (
        Path(stage1_checkpoint).resolve()
        if stage1_checkpoint is not None
        else resolve_checkpoint_path(backbone, base_key, must_exist=True)
    )
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Stage-1 {base_key} checkpoint not found: {ckpt_path}")

    if config is None:
        config = config_from_checkpoint(
            ckpt_path,
            backbone=backbone,
            experiment="baseline" if is_baseline else "dmma",
            split="val",
        )
    p = config["protocol"]
    max_ep = int(max_epochs if max_epochs is not None else p.get("geq_max_epochs", 200))
    pat = int(patience)
    wd = float(p.get("weight_decay", 1e-4))
    grad_clip = float(p.get("gradient_clip", 0.1))
    batch_size = int(p.get("batch_size", 8))

    out_dir = ensure_output_dir(output, f"stage2_geq/{backbone}/{base_key}")
    spec = get_spec(backbone)
    training = SoccerDataset(config, "train", spec)
    validation = SoccerDataset(config, "val", spec)
    if not len(training) or not len(validation):
        raise ValueError("Train and Val splits must be nonempty")
    if {Path(r["vid"]).stem for r in training.data} & {Path(r["vid"]).stem for r in validation.data}:
        raise ValueError("Train/Val video leakage detected")

    base_sha = sha256(ckpt_path)
    source_id = ck.source_identity()
    assets_id = ck.asset_identity([training, validation])
    identity = fingerprint(
        {
            "backbone": backbone,
            "base_sha256": base_sha,
            "mode": mode,
            "lr_head": lr_head,
            "max_epochs": max_ep,
            "patience": pat,
            "source": source_id,
            "assets": assets_id,
        }
    )

    with ck.run_lock(out_dir):
        ck.seed_all(int(p["seed"]))
        saved_s1 = ck.load(ckpt_path, allow_legacy=True)
        s1_state = ck.extract_state_dict(saved_s1, preferred_keys=("model", "state_dict", "model_state_dict"))
        # Auto-infer AMR distill/pretrain and adapter type cleanly
        if backbone == "amr":
            config["architecture"]["stage"] = (
                "distill" if any("new_query_embed" in k for k in s1_state) else "pretrain"
            )
        base, _ = build(config, device)
        base.load_state_dict(s1_state, strict=True)
        model = FrozenGEQ(base, spec).to(device)
        previous_handlers: dict[int, Any] = {}
        try:
            base_digest = state_digest(model.base)

            if smoke:
                initial_geq = state_digest(model.geq)
                loader = DataLoader(training, batch_size=batch_size, shuffle=False, collate_fn=collate, num_workers=0)
                batch = next(iter(loader))
                model.train()
                optimizer = torch.optim.AdamW(model.geq.parameters(), lr=lr_head, weight_decay=wd)
                loss = _geq_step(model, backbone, batch, optimizer, grad_clip, device, check_gradients=True)
                if state_digest(model.base) != base_digest:
                    raise RuntimeError("Smoke failed: frozen Stage-1 weights changed")
                if state_digest(model.geq) == initial_geq:
                    raise RuntimeError("Smoke failed: GEQ parameters did not update")
                result = {
                    "status": "smoke_passed",
                    "backbone": backbone,
                    "mode": mode,
                    "bce_loss": float(loss.item()),
                    "base_params": sum(par.numel() for par in model.base.parameters()),
                    "geq_params": sum(par.numel() for par in model.geq.parameters()),
                }
                print(json.dumps(result), flush=True)
                return result

            best_auroc_path = out_dir / "best_auroc.pt"
            best_bce_path = out_dir / "best_bce.pt"
            last_path = out_dir / "last.pt"
            complete_path = out_dir / "complete.json"

            hashes = {f"{base_key}_sha256": base_sha, f"{base_key}_state_sha256": base_digest}

            if smoke_steps == 0 and complete_path.exists() and best_auroc_path.exists():
                completed = read_json(complete_path)
                if completed.get("identity") == identity and sha256(best_auroc_path) == completed.get("best_sha256"):
                    print(f"[stage2-geq] Already complete in {out_dir}", flush=True)
                    return completed

            if smoke_steps == 0 and last_path.exists() and not resume:
                raise ValueError(f"Existing last.pt in {out_dir}; pass resume=True or use a fresh output dir")
            if resume and not last_path.is_file():
                raise FileNotFoundError(f"Resume requires last.pt in {out_dir}")

            optimizer = torch.optim.AdamW(model.geq.parameters(), lr=lr_head, weight_decay=wd)
            generator = torch.Generator().manual_seed(int(p["seed"]))
            loader = DataLoader(
                training,
                batch_size=batch_size,
                shuffle=True,
                generator=generator,
                collate_fn=collate,
                num_workers=0,
            )
            selectors = {
                "auroc": Selector("Val AUROC (%)", patience=pat, mode="max"),
                "bce": Selector("Val BCE (logits)", patience=pat, mode="min"),
            }
            history: list[dict[str, Any]] = []
            best_geq: dict[str, dict[str, torch.Tensor] | None] = {"auroc": None, "bce": None}

            def _last_payload(completed_ep: int) -> dict[str, Any]:
                return {
                    "identity": identity,
                    "stage": mode,
                    "backbone": backbone,
                    "epoch": completed_ep,
                    "geq": model.geq.state_dict(),
                    "best_geq": best_geq,
                    "optimizer": optimizer.state_dict(),
                    "selectors": {k: s.state_dict() for k, s in selectors.items()},
                    "history": history,
                    "rng": ck.rng_state(generator),
                    "test_used_for_selection": False,
                    **hashes,
                }

            if resume:
                prior = ck.load(last_path, identity=identity, stage=mode)
                if prior.get(f"{base_key}_state_sha256") != base_digest:
                    raise ValueError("Frozen Stage-1 state digest mismatch on resume")
                model.geq.load_state_dict(prior["geq"], strict=True)
                optimizer.load_state_dict(prior["optimizer"])
                selectors = {k: Selector.from_state(v) for k, v in prior["selectors"].items()}
                history = list(prior["history"])
                best_geq = prior["best_geq"]
                ck.restore_rng(prior["rng"], generator)
                dump_jsonl(out_dir / "history.jsonl", history)
            else:
                dump_json(
                    out_dir / "config.json",
                    {
                        "backbone": backbone,
                        "mode": mode,
                        "config": config,
                        "stage1_checkpoint": str(ckpt_path),
                        **hashes,
                        "training_queries": len(training),
                        "validation_queries": len(validation),
                        "max_epochs": max_ep,
                        "patience": pat,
                        "lr_head": lr_head,
                        "base_parameters": sum(par.numel() for par in model.base.parameters()),
                        "trainable_geq_parameters": sum(par.numel() for par in model.geq.parameters()),
                    },
                )
                ck.save(last_path, _last_payload(0))

            stop_requested: list[int] = []

            def _request_stop(signum, frame):
                stop_requested.append(signum)

            if threading.current_thread() is threading.main_thread():
                previous_handlers = {
                    s: signal.signal(s, _request_stop) for s in (signal.SIGTERM, signal.SIGINT)
                }

            print(
                f"[stage2-geq] {backbone}/{base_key}: {len(training)} train / {len(validation)} val "
                f"(frozen {base_sha[:12]})",
                flush=True,
            )

            for epoch in range(len(history) + 1, max_ep + 1):
                if all(sel.stale >= pat for sel in selectors.values()):
                    break
                started = time.monotonic()
                model.train()
                if any(mod.training for mod in model.base.modules()):
                    raise RuntimeError("Frozen Stage-1 backbone entered training mode")
                losses = []
                for idx, batch in enumerate(loader):
                    if stop_requested:
                        return {
                            "status": "interrupted",
                            "resume_from": str(last_path),
                            "completed_epoch": len(history),
                        }
                    loss = _geq_step(
                        model, backbone, batch, optimizer, grad_clip, device, check_gradients=(idx == 0)
                    )
                    losses.append(loss)
                    if smoke_steps > 0 and idx + 1 >= smoke_steps:
                        break

                if state_digest(model.base) != base_digest:
                    raise RuntimeError(f"Frozen Stage-1 parameters changed during epoch {epoch}")

                _, val_metrics = validate_geq(model, validation, config, device)
                row: dict[str, Any] = {
                    "epoch": epoch,
                    "loss": float(torch.stack(losses).mean()),
                    **val_metrics,
                    "seconds": round(time.monotonic() - started, 2),
                }
                cur_weights = {k: v.detach().cpu().clone() for k, v in model.geq.state_dict().items()}
                for key, metric_key in (("auroc", "val_auroc_exact"), ("bce", "val_bce")):
                    decision = selectors[key].update(epoch, val_metrics[metric_key])
                    row[f"{key}_improved"] = decision["improved"]
                    row[f"{key}_stale"] = decision["stale"]
                    row[f"{key}_best_epoch"] = decision["best_epoch"]
                    if decision["improved"]:
                        best_geq[key] = cur_weights
                        target_path = best_auroc_path if key == "auroc" else best_bce_path
                        ck.save(
                            target_path,
                            {
                                "identity": identity,
                                "stage": mode,
                                "backbone": backbone,
                                "epoch": epoch,
                                "selection_metric": selectors[key].metric,
                                "selection_value": selectors[key].best,
                                "geq": cur_weights,
                                "test_used_for_selection": False,
                                **hashes,
                            },
                        )
                history.append(row)
                ck.save(last_path, _last_payload(epoch))
                dump_jsonl(out_dir / "history.jsonl", history)
                print(json.dumps(row), flush=True)

                if smoke_steps > 0:
                    return {
                        "status": "smoke_complete",
                        "stage": mode,
                        "backbone": backbone,
                        "identity": identity,
                        "completed_epoch": len(history),
                        "best_epoch": selectors["auroc"].best_epoch,
                        "best_auroc": selectors["auroc"].best,
                        "smoke_steps": int(smoke_steps),
                        "best_sha256": sha256(best_auroc_path),
                        "test_used_for_selection": False,
                        **hashes,
                    }

                if stop_requested:
                    return {
                        "status": "interrupted",
                        "resume_from": str(last_path),
                        "completed_epoch": len(history),
                    }

            if selectors["auroc"].best_epoch < 1 or not best_auroc_path.is_file():
                raise RuntimeError("No best_auroc.pt checkpoint was selected")

            completed = {
                "status": "complete",
                "stage": mode,
                "backbone": backbone,
                "identity": identity,
                "completed_epoch": len(history),
                "best_epoch": selectors["auroc"].best_epoch,
                "best_auroc": selectors["auroc"].best,
                "best_bce_epoch": selectors["bce"].best_epoch,
                "best_bce": selectors["bce"].best,
                "best_sha256": sha256(best_auroc_path),
                "best_bce_sha256": sha256(best_bce_path) if best_bce_path.is_file() else "",
                "test_used_for_selection": False,
                **hashes,
            }
            dump_json(complete_path, completed)
            print(
                f"[stage2-geq] DONE {backbone}/{base_key}: best AUROC={selectors['auroc'].best:.2f} "
                f"(ep={selectors['auroc'].best_epoch}), completed={len(history)} epochs",
                flush=True,
            )
            return completed
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
            model.close()
