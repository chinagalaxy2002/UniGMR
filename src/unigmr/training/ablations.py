"""Unified Stage-1 ablation trainers for UniGMR:
  1. Table 2(a):     2^3 DMMA component ablation (`none/A/B/C/AB/AC/BC/ABC`)
  2. Table 2(b)/S2:  Capacity & L_bind controls (`mlp_adapter`, `rtr_noloss`,
                     `dmma_noloss`, `baseline_native_lbind`)
  3. Fig. 3(a)/S3(a): `-SA+QD` (disable decoder self-attention + 25% query dropout)
                     across all 9 DETR backbones.
"""

from __future__ import annotations

import functools
import signal
import threading
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .. import checkpoint as ck
from ..backbones.registry import build, forward, get_decoder_module, get_spec
from ..config import compose_config
from ..data import SoccerDataset, collate, move
from ..evaluation import evaluate
from ..evaluation.inference import predict
from ..io import dump_json, dump_jsonl, fingerprint, read_json, sha256
from ..modules.dmma import ZeroInitMLPShell, normalize_active_modules
from ..paths import BACKBONES, ensure_output_dir
from ..selection import Selector, score
from .stage1 import extract_top1_slots, train as run_stage1_loop

CAPACITY_LBIND_VARIANTS: tuple[str, ...] = (
    "mlp_adapter",
    "rtr_noloss",
    "dmma_noloss",
    "baseline_native_lbind",
)


# ---------------------------------------------------------------------------
# Table 2(a): 2^3 DMMA component ablation
# ---------------------------------------------------------------------------


def train_dmma_abc(
    backbone: str,
    mask: str,
    output: str | Path | None = None,
    device: str = "cuda:0",
    max_epochs: int | None = None,
    patience: int | None = None,
    workers: int = 0,
    resume: bool = False,
    smoke_steps: int = 0,
) -> dict[str, Any]:
    """Train one (backbone, mask) cell of the 2^3 DMMA ablation under unified 200-ep protocol."""
    torch.set_num_threads(2)
    norm_mask = normalize_active_modules(mask)
    proto_ov: dict[str, Any] = {"workers": int(workers)}
    if max_epochs is not None:
        proto_ov["max_epochs"] = int(max_epochs)
    if patience is not None:
        proto_ov["patience"] = int(patience)
    cfg = compose_config(
        backbone,
        experiment=f"abc/{norm_mask}",
        split="val",
        overrides={"protocol": proto_ov},
    )
    out_dir = ensure_output_dir(output, f"dmma_abc/{norm_mask}/{backbone}")
    return run_stage1_loop(cfg, out_dir, stage="gmr", device=device, resume=resume, smoke_steps=smoke_steps)


# ---------------------------------------------------------------------------
# Table 2(b) / Table S2: Capacity-matched controls & L_bind decoupling
# ---------------------------------------------------------------------------


def _install_zero_init_mlp_shell(model: torch.nn.Module, backbone: str) -> ZeroInitMLPShell:
    shell = ZeroInitMLPShell(hidden_dim=256, mlp_dim=1924)
    model.query_cgp = shell
    decoder = get_decoder_module(model, backbone)
    decoder.interlayer_adapter = shell
    return shell


def attach_native_lbind_hook(model: torch.nn.Module, backbone: str) -> torch.nn.Module:
    """Attach zero-parameter L_bind capture hook onto native Decoder Layer-1 cross-attention."""
    decoder = get_decoder_module(model, backbone)
    layer0 = decoder.layers[0]
    cross_attn = getattr(layer0, "cross_attn", None) or getattr(layer0, "multihead_attn", None)
    if cross_attn is None:
        raise AttributeError(f"No cross_attn/multihead_attn found on {backbone} decoder layer 0")

    captured: dict[str, torch.Tensor | None] = {"attn": None}

    def _hook(module, args, output):
        if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
            raise RuntimeError(f"Native cross-attention on {backbone} did not return attention weights")
        attn = output[1]
        if attn.ndim == 4:
            attn = attn.mean(dim=1)
        captured["attn"] = attn

    handle = cross_attn.register_forward_hook(_hook)
    orig_forward = model.forward

    @functools.wraps(orig_forward)
    def wrapped_forward(*args, **kwargs):
        captured["attn"] = None
        out = orig_forward(*args, **kwargs)
        attn = captured["attn"]
        captured["attn"] = None
        if attn is None:
            raise RuntimeError(f"Native Layer-0 cross-attention hook did not fire for {backbone}")
        src_vid_mask = kwargs.get("src_vid_mask")
        if src_vid_mask is None:
            raise RuntimeError(f"Missing src_vid_mask in kwargs for {backbone}")
        video_len = int(src_vid_mask.shape[1])
        valid = src_vid_mask.bool().unsqueeze(1)
        attn_vid = attn[:, :, :video_len] * valid.to(attn.dtype)
        denom = attn_vid.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(attn.dtype).eps)
        out["query_cgp_temporal_attention"] = attn_vid / denom
        out["query_cgp_video_mask"] = src_vid_mask.bool()
        return out

    model.forward = wrapped_forward
    model._native_lbind_handle = handle
    model._native_lbind_orig_forward = orig_forward
    return cross_attn


def detach_native_lbind_hook(model: torch.nn.Module) -> None:
    """Remove native L_bind forward hook and restore original model.forward idempotently."""
    handle = getattr(model, "_native_lbind_handle", None)
    if handle is not None:
        handle.remove()
        model._native_lbind_handle = None
    orig_forward = getattr(model, "_native_lbind_orig_forward", None)
    if orig_forward is not None:
        model.forward = orig_forward
        model._native_lbind_orig_forward = None


def train_capacity_lbind(
    backbone: str,
    variant: str,
    output: str | Path | None = None,
    device: str = "cuda:0",
    max_epochs: int = 200,
    patience: int = 50,
    lr: float | None = None,
    smoke_steps: int = 0,
    resume: bool = False,
) -> dict[str, Any]:
    """Train one Table 2(b)/S2 capacity or L_bind control variant under val-only mAP selection."""
    if variant not in CAPACITY_LBIND_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {CAPACITY_LBIND_VARIANTS}")
    torch.set_num_threads(2)

    exp_map = {
        "rtr_noloss": "abc/A",
        "dmma_noloss": "abc/ABC",
        "mlp_adapter": "baseline",
        "baseline_native_lbind": "baseline",
    }
    proto_ov: dict[str, Any] = {
        "batch_size": 8,
        "workers": 0,
        "max_epochs": int(max_epochs),
        "patience": int(patience),
    }
    if lr is not None:
        proto_ov["learning_rate"] = float(lr)

    arch_ov: dict[str, Any] = {}
    if variant in ("rtr_noloss", "dmma_noloss"):
        arch_ov["dmma_loss_coef"] = 0.0
    elif variant == "mlp_adapter":
        arch_ov["interlayer_adapter_type"] = "mlp_shell"
        arch_ov["mlp_shell_dim"] = 1924
        arch_ov["dmma_loss_coef"] = 0.0
    elif variant == "baseline_native_lbind":
        arch_ov["dmma_loss_coef"] = 0.2

    cfg = compose_config(
        backbone,
        experiment=exp_map[variant],
        split="val",
        overrides={"protocol": proto_ov, "architecture": arch_ov},
    )
    out_dir = ensure_output_dir(output, f"ablation_capacity_lbind/{variant}/{backbone}")

    with ck.run_lock(out_dir):
        best_path = out_dir / "best.pt"
        last_path = out_dir / "last.pt"
        complete_path = out_dir / "complete.json"

        if not resume and smoke_steps == 0 and (best_path.exists() or last_path.exists()):
            raise ValueError(
                f"Existing best.pt/last.pt in {out_dir}: pass a unique --output directory per (variant, backbone) "
                "or pass --resume to continue."
            )

        seed = int(cfg["protocol"]["seed"])
        ck.seed_all(seed)
        spec = get_spec(backbone)
        train_ds = SoccerDataset(cfg, "train", spec)
        val_ds = SoccerDataset(cfg, "val", spec)
        if not len(train_ds) or not len(val_ds):
            raise ValueError("Train and Val splits must be nonempty")
        if {Path(r["vid"]).stem for r in train_ds.data} & {Path(r["vid"]).stem for r in val_ds.data}:
            raise ValueError("Train/Val video leakage detected")

        source_id = ck.source_identity()
        assets_id = ck.asset_identity([train_ds, val_ds])
        identity = fingerprint(
            {
                "config": cfg["identity"],
                "variant": variant,
                "source": source_id,
                "train_val_assets": assets_id,
                "stage": "gmr",
            }
        )

        if resume and smoke_steps == 0 and complete_path.is_file() and best_path.is_file():
            completed = read_json(complete_path)
            if completed.get("status") == "complete":
                if completed.get("identity") != identity:
                    raise ValueError(f"Completed run has a different identity: {out_dir}")
                if sha256(best_path) == completed.get("best_sha256"):
                    print(f"[{variant}/{backbone}] Run in {out_dir} is already complete.", flush=True)
                    return completed

        if resume and not last_path.is_file():
            raise FileNotFoundError(f"Resume requires existing last.pt in {out_dir}")

        model, criterion = build(cfg, device)
        previous_handlers: dict[int, Any] = {}
        try:
            if variant in ("rtr_noloss", "dmma_noloss"):
                for k in ("loss_query_cgp_bind", "loss_query_cgp_route"):
                    if k in criterion.weight_dict:
                        criterion.weight_dict[k] = 0.0
            elif variant == "baseline_native_lbind":
                attach_native_lbind_hook(model, backbone)
                criterion.weight_dict["loss_query_cgp_bind"] = 0.2
            elif variant == "mlp_adapter":
                if not isinstance(getattr(model, "query_cgp", None), ZeroInitMLPShell):
                    _install_zero_init_mlp_shell(model, backbone).to(device)
                if "loss_query_cgp_bind" in criterion.weight_dict:
                    criterion.weight_dict["loss_query_cgp_bind"] = 0.0

            generator = torch.Generator().manual_seed(seed)
            train_loader = DataLoader(
                train_ds,
                batch_size=int(cfg["protocol"]["batch_size"]),
                shuffle=True,
                generator=generator,
                collate_fn=collate,
            )

            optimizer = torch.optim.AdamW(
                [par for par in model.parameters() if par.requires_grad],
                lr=float(cfg["protocol"]["learning_rate"]),
                weight_decay=float(cfg["protocol"]["weight_decay"]),
            )
            clip = float(cfg["protocol"].get("gradient_clip", 0.1))
            max_ep = int(cfg["protocol"]["max_epochs"])
            pat = int(cfg["protocol"]["patience"])
            selector = Selector("Val mAP", patience=pat, mode="max")
            epoch = 0
            history: list[dict[str, Any]] = []

            def payload() -> dict[str, Any]:
                return {
                    "identity": identity,
                    "stage": "gmr",
                    "variant": variant,
                    "backbone": backbone,
                    "epoch": epoch,
                    "config": cfg,
                    "source": source_id,
                    "train_val_assets": assets_id,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "selector": selector.state_dict(),
                    "rng": ck.rng_state(generator),
                    "history": history,
                    "test_used_for_selection": False,
                }

            if resume:
                saved = ck.load(last_path, identity=identity, stage="gmr")
                model.load_state_dict(saved["model"], strict=True)
                optimizer.load_state_dict(saved["optimizer"])
                selector = Selector.from_state(saved["selector"])
                epoch = int(saved["epoch"])
                history = list(saved["history"])
                ck.restore_rng(saved["rng"], generator)
                dump_jsonl(out_dir / "history.jsonl", history)
            else:
                dump_json(out_dir / "config.json", cfg)
                ck.save(last_path, payload())

            stop_requested: list[int] = []

            def _request_stop(signum, frame):
                stop_requested.append(signum)

            if threading.current_thread() is threading.main_thread():
                previous_handlers = {
                    s: signal.signal(s, _request_stop) for s in (signal.SIGTERM, signal.SIGINT)
                }

            while epoch < max_ep and selector.stale < selector.patience:
                model.train()
                criterion.train()
                steps = 0
                total_loss = 0.0
                for metas, inputs, targets in train_loader:
                    if stop_requested:
                        return {
                            "status": "interrupted",
                            "resume_from": str(last_path),
                            "completed_epoch": epoch,
                        }
                    optimizer.zero_grad(set_to_none=True)
                    moved_in, moved_tgt = move(inputs, device), move(targets, device)
                    outputs = forward(model, backbone, moved_in, moved_tgt, metas, epoch=epoch)
                    native_out = outputs.get("native_output", outputs)
                    loss, _ = criterion(native_out, moved_tgt, epoch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite {variant}/{backbone} loss at ep={epoch + 1}")
                    for module in model.modules():
                        if hasattr(module, "update_top1_ema"):
                            top1 = extract_top1_slots(native_out, moved_tgt)
                            if top1 is not None:
                                module.update_top1_ema(top1 % module.num_queries, epoch)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
                    optimizer.step()
                    total_loss += float(loss.detach().item())
                    steps += 1
                    if smoke_steps > 0 and steps >= smoke_steps:
                        break

                epoch += 1
                predictions = predict(model, val_ds, cfg, device)
                metrics = evaluate(predictions, val_ds.data)
                val_map = float(score("gmr", metrics))
                decision = selector.update(epoch, val_map)
                history.append(
                    {
                        "epoch": epoch,
                        "loss": total_loss / max(1, steps),
                        "selection_score": val_map,
                        "improved": decision["improved"],
                        "stale": selector.stale,
                        "metrics": metrics,
                    }
                )
                state = payload()
                if decision["improved"]:
                    ck.save(best_path, state)
                    dump_json(out_dir / "best_val_metrics.json", metrics)
                    dump_jsonl(out_dir / "best_val_predictions.jsonl", predictions)
                ck.save(last_path, state)
                dump_jsonl(out_dir / "history.jsonl", history)

                if smoke_steps > 0:
                    summary = {
                        "status": "smoke_complete",
                        "stage": "gmr",
                        "variant": variant,
                        "backbone": backbone,
                        "identity": identity,
                        "completed_epoch": epoch,
                        "best_epoch": selector.best_epoch,
                        "best_val_mAP": selector.best,
                        "best_score": selector.best,
                        "metric": selector.metric,
                        "smoke_steps": int(smoke_steps),
                        "best_sha256": sha256(best_path) if best_path.is_file() else "",
                        "test_used_for_selection": False,
                    }
                    dump_json(out_dir / "summary.json", summary)
                    return summary

                if stop_requested:
                    return {
                        "status": "interrupted",
                        "resume_from": str(last_path),
                        "completed_epoch": epoch,
                    }

                if selector.stale >= selector.patience:
                    print(
                        f"[{variant}/{backbone}] Early stop ep={epoch}, best_ep={selector.best_epoch}, "
                        f"best_val_mAP={selector.best:.2f}",
                        flush=True,
                    )
                    break

            summary = {
                "status": "complete",
                "stage": "gmr",
                "variant": variant,
                "backbone": backbone,
                "identity": identity,
                "completed_epoch": epoch,
                "best_epoch": selector.best_epoch,
                "best_val_mAP": selector.best,
                "best_score": selector.best,
                "metric": selector.metric,
                "reason": "patience" if selector.stale >= selector.patience else "max_epochs",
                "best_sha256": sha256(best_path),
                "source": source_id,
                "train_val_assets": assets_id,
                "test_used_for_selection": False,
            }
            dump_json(complete_path, summary)
            dump_json(out_dir / "summary.json", summary)
            return summary
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
            detach_native_lbind_hook(model)


# ---------------------------------------------------------------------------
# Fig. 3(a) / Table S3(a): -SA+QD ablation across all 9 DETR backbones
# ---------------------------------------------------------------------------


def _eatr_no_sa_layer_forward(
    self_layer,
    tgt,
    memory,
    tgt_mask=None,
    memory_mask=None,
    tgt_key_padding_mask=None,
    memory_key_padding_mask=None,
    pos=None,
    query_pos=None,
    query_sine_embed=None,
    src_txt_global=None,
):
    if hasattr(self_layer, "gate_cross_attn"):
        tgt2 = self_layer.gate_cross_attn(
            query=tgt,
            key=src_txt_global,
            value=src_txt_global,
        )[0]
        gate = (tgt * tgt2).sigmoid()
        tgt2 = tgt + tgt2
        tgt = self_layer.gate_dropout(self_layer.activation(self_layer.gate_linear(gate * tgt2))) + tgt
        tgt = self_layer.gate_norm(tgt)

    q_content = self_layer.ca_qcontent_proj(tgt)
    k_content = self_layer.ca_kcontent_proj(memory)
    v = self_layer.ca_v_proj(memory)

    num_queries, bs, n_model = q_content.shape
    hw, _, _ = k_content.shape

    k_pos = self_layer.ca_kpos_proj(pos)
    if hasattr(self_layer, "ca_qpos_proj") and self_layer.ca_qpos_proj is not None and query_pos is not None:
        q_pos = self_layer.ca_qpos_proj(query_pos)
        q = q_content + q_pos
        k = k_content + k_pos
    else:
        q = q_content
        k = k_content

    q = q.view(num_queries, bs, self_layer.nhead, n_model // self_layer.nhead)
    query_sine_embed = self_layer.ca_qpos_sine_proj(query_sine_embed)
    query_sine_embed = query_sine_embed.view(num_queries, bs, self_layer.nhead, n_model // self_layer.nhead)
    q = torch.cat([q, query_sine_embed], dim=3).view(num_queries, bs, n_model * 2)
    k = k.view(hw, bs, self_layer.nhead, n_model // self_layer.nhead)
    k_pos = k_pos.view(hw, bs, self_layer.nhead, n_model // self_layer.nhead)
    k = torch.cat([k, k_pos], dim=3).view(hw, bs, n_model * 2)

    tgt2 = self_layer.cross_attn(
        query=q,
        key=k,
        value=v,
        attn_mask=memory_mask,
        key_padding_mask=memory_key_padding_mask,
    )[0]

    tgt = tgt + self_layer.dropout2(tgt2)
    tgt = self_layer.norm2(tgt)
    tgt2 = self_layer.linear2(self_layer.dropout(self_layer.activation(self_layer.linear1(tgt))))
    tgt = tgt + self_layer.dropout3(tgt2)
    tgt = self_layer.norm3(tgt)
    return tgt


def patch_sa_only(model: torch.nn.Module, backbone: str, freeze_sa: bool = True) -> int:
    """Disable inter-query self-attention across all decoder layers for any of the 9 backbones."""
    if backbone not in BACKBONES:
        raise ValueError(f"Unsupported backbone for -SA+QD: {backbone!r}")
    decoder = get_decoder_module(model, backbone)
    removed_sa_layers = 0

    if backbone in ("qd_detr", "cg_detr", "sim_detr", "bam_detr", "bm_detr", "uvcom", "amr"):
        for layer in decoder.layers:
            layer.rm_self_attn_decoder = True
            if freeze_sa:
                for name, par in layer.named_parameters():
                    if name.startswith(("sa_", "self_attn", "norm1")):
                        par.requires_grad_(False)
            removed_sa_layers += 1
    elif backbone == "moment_detr":
        for layer in decoder.layers:
            if freeze_sa:
                for name, par in layer.named_parameters():
                    if name.startswith(("self_attn", "norm1")):
                        par.requires_grad_(False)

            def _no_sa_forward(
                self_layer,
                tgt,
                memory,
                tgt_mask=None,
                memory_mask=None,
                tgt_key_padding_mask=None,
                memory_key_padding_mask=None,
                pos=None,
                query_pos=None,
            ):
                if self_layer.normalize_before:
                    tgt2 = self_layer.norm2(tgt)
                    tgt2 = self_layer.multihead_attn(
                        query=self_layer.with_pos_embed(tgt2, query_pos),
                        key=self_layer.with_pos_embed(memory, pos),
                        value=memory,
                        attn_mask=memory_mask,
                        key_padding_mask=memory_key_padding_mask,
                    )[0]
                    tgt = tgt + self_layer.dropout2(tgt2)
                    tgt2 = self_layer.norm3(tgt)
                    tgt2 = self_layer.linear2(
                        self_layer.dropout(self_layer.activation(self_layer.linear1(tgt2)))
                    )
                    return tgt + self_layer.dropout3(tgt2)
                tgt2 = self_layer.multihead_attn(
                    query=self_layer.with_pos_embed(tgt, query_pos),
                    key=self_layer.with_pos_embed(memory, pos),
                    value=memory,
                    attn_mask=memory_mask,
                    key_padding_mask=memory_key_padding_mask,
                )[0]
                tgt = self_layer.norm2(tgt + self_layer.dropout2(tgt2))
                tgt2 = self_layer.linear2(
                    self_layer.dropout(self_layer.activation(self_layer.linear1(tgt)))
                )
                return self_layer.norm3(tgt + self_layer.dropout3(tgt2))

            layer.forward = functools.partial(_no_sa_forward, layer)
            removed_sa_layers += 1
    elif backbone == "eatr":
        for layer in decoder.layers:
            if freeze_sa:
                for name, par in layer.named_parameters():
                    if name.startswith(("sa_", "self_attn", "norm1", "gate_self_attn")):
                        par.requires_grad_(False)
            layer.forward = functools.partial(_eatr_no_sa_layer_forward, layer)
            removed_sa_layers += 1

    return removed_sa_layers


def patch_sa_qd(model: torch.nn.Module, backbone: str, qd_rate: float = 0.25) -> dict[str, Any]:
    """Apply -SA+QD (remove decoder self-attention + training query dropout) to any of the 9 backbones."""
    removed_sa_layers = patch_sa_only(model, backbone, freeze_sa=True)
    decoder = get_decoder_module(model, backbone)

    if backbone in ("bam_detr", "bm_detr", "uvcom", "amr"):
        orig_dec_forward = decoder.forward

        @functools.wraps(orig_dec_forward)
        def _qd_dec_forward(tgt, memory, *args, **kwargs):
            refpoints_unsigmoid = kwargs.get("refpoints_unsigmoid")
            if decoder.training and qd_rate > 0.0:
                mask = torch.bernoulli(
                    torch.full((tgt.shape[0], 1, 1), 1.0 - qd_rate, device=tgt.device, dtype=tgt.dtype)
                )
                tgt = tgt * mask
                if refpoints_unsigmoid is not None:
                    kwargs["refpoints_unsigmoid"] = refpoints_unsigmoid * mask
            return orig_dec_forward(tgt, memory, *args, **kwargs)

        decoder.forward = _qd_dec_forward
    elif backbone == "eatr":
        orig_slot_forward = decoder.slot_atten.forward

        @functools.wraps(orig_slot_forward)
        def _qd_slot_forward(*args, **kwargs):
            slots = orig_slot_forward(*args, **kwargs)
            if decoder.training and qd_rate > 0.0:
                mask = torch.bernoulli(
                    torch.full((1, slots.shape[1], 1), 1.0 - qd_rate, device=slots.device, dtype=slots.dtype)
                )
                slots = slots * mask
            return slots

        decoder.slot_atten.forward = _qd_slot_forward
    else:
        transformer = (
            model.semantic_model.base_model.transformer
            if backbone == "sim_detr" and hasattr(model, "semantic_model")
            else model.transformer
        )
        orig_tf_forward = transformer.forward

        @functools.wraps(orig_tf_forward)
        def _qd_tf_forward(src, mask, query_embed, pos_embed, *args, **kwargs):
            if transformer.training and qd_rate > 0.0:
                qmask = torch.bernoulli(
                    torch.full((query_embed.shape[0], 1), 1.0 - qd_rate, device=query_embed.device, dtype=query_embed.dtype)
                )
                query_embed = query_embed * qmask
            return orig_tf_forward(src, mask, query_embed, pos_embed, *args, **kwargs)

        transformer.forward = _qd_tf_forward

    return {"removed_sa_layers": removed_sa_layers, "qd_rate": float(qd_rate)}


def train_sa_qd(
    backbone: str,
    output: str | Path | None = None,
    device: str = "cuda:0",
    qd_rate: float = 0.25,
    batch_size: int | None = None,
    lr: float | None = None,
    max_epochs: int | None = None,
    patience: int | None = None,
    smoke_steps: int = 0,
    resume: bool = False,
) -> dict[str, Any]:
    """Train `-SA+QD` Stage-1 ablation on a standard DETR backbone (for AMR use `train_amr_sa_qd`)."""
    if backbone == "amr":
        from .amr_stage2 import train_amr_sa_qd

        return train_amr_sa_qd(
            output_root=output,
            device=device,
            qd_rate=qd_rate,
            stage1_max_epochs=max_epochs or 200,
            stage1_patience=patience or 50,
            resume=resume,
            smoke_steps=smoke_steps,
        )

    torch.set_num_threads(2)
    proto_ov: dict[str, Any] = {"workers": 0}
    if batch_size is not None:
        proto_ov["batch_size"] = int(batch_size)
    if lr is not None:
        proto_ov["learning_rate"] = float(lr)
    if max_epochs is not None:
        proto_ov["max_epochs"] = int(max_epochs)
    if patience is not None:
        proto_ov["patience"] = int(patience)

    cfg = compose_config(backbone, experiment="sa_qd", split="val", overrides={"protocol": proto_ov})
    out_dir = ensure_output_dir(output, f"ablation_sa_qd/{backbone}")

    with ck.run_lock(out_dir):
        best_path = out_dir / "best.pt"
        last_path = out_dir / "last.pt"
        complete_path = out_dir / "complete.json"

        if not resume and smoke_steps == 0 and (best_path.exists() or last_path.exists()):
            raise ValueError(
                f"Existing best.pt/last.pt in {out_dir}: pass a unique --output directory per backbone "
                "or pass --resume to continue."
            )

        seed = int(cfg["protocol"]["seed"])
        ck.seed_all(seed)
        spec = get_spec(backbone)
        train_ds = SoccerDataset(cfg, "train", spec)
        val_ds = SoccerDataset(cfg, "val", spec)
        if not len(train_ds) or not len(val_ds):
            raise ValueError("Train and Val splits must be nonempty")
        if {Path(r["vid"]).stem for r in train_ds.data} & {Path(r["vid"]).stem for r in val_ds.data}:
            raise ValueError("Train/Val video leakage detected")

        source_id = ck.source_identity()
        assets_id = ck.asset_identity([train_ds, val_ds])
        identity = fingerprint(
            {
                "config": cfg["identity"],
                "variant": "sa_qd",
                "qd_rate": float(qd_rate),
                "source": source_id,
                "train_val_assets": assets_id,
                "stage": "gmr",
            }
        )

        if resume and smoke_steps == 0 and complete_path.is_file() and best_path.is_file():
            completed = read_json(complete_path)
            if completed.get("status") == "complete":
                if completed.get("identity") != identity:
                    raise ValueError(f"Completed run has a different identity: {out_dir}")
                if sha256(best_path) == completed.get("best_sha256"):
                    print(f"[sa_qd/{backbone}] Run in {out_dir} is already complete.", flush=True)
                    return completed

        if resume and not last_path.is_file():
            raise FileNotFoundError(f"Resume requires existing last.pt in {out_dir}")

        model, criterion = build(cfg, device)
        info = patch_sa_qd(model, backbone, qd_rate=qd_rate)
        print(f"[sa_qd/{backbone}] Patched {info}", flush=True)

        generator = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=int(cfg["protocol"]["batch_size"]),
            shuffle=True,
            generator=generator,
            collate_fn=collate,
        )

        trainable = [par for par in model.parameters() if par.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable,
            lr=float(cfg["protocol"]["learning_rate"]),
            weight_decay=float(cfg["protocol"]["weight_decay"]),
        )
        clip = float(cfg["protocol"].get("gradient_clip", 0.1))
        max_ep = int(cfg["protocol"]["max_epochs"])
        pat = int(cfg["protocol"]["patience"])
        selector = Selector("Val mAP", patience=pat, mode="max")
        epoch = 0
        history: list[dict[str, Any]] = []

        def payload() -> dict[str, Any]:
            return {
                "identity": identity,
                "stage": "gmr",
                "variant": "sa_qd",
                "qd_rate": float(qd_rate),
                "backbone": backbone,
                "epoch": epoch,
                "config": cfg,
                "source": source_id,
                "train_val_assets": assets_id,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "selector": selector.state_dict(),
                "rng": ck.rng_state(generator),
                "history": history,
                "test_used_for_selection": False,
            }

        if resume:
            saved = ck.load(last_path, identity=identity, stage="gmr")
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            selector = Selector.from_state(saved["selector"])
            epoch = int(saved["epoch"])
            history = list(saved["history"])
            ck.restore_rng(saved["rng"], generator)
            dump_jsonl(out_dir / "history.jsonl", history)
        else:
            dump_json(out_dir / "config.json", cfg)
            ck.save(last_path, payload())

        stop_requested: list[int] = []

        def _request_stop(signum, frame):
            stop_requested.append(signum)

        previous_handlers: dict[int, Any] = {}
        if threading.current_thread() is threading.main_thread():
            previous_handlers = {
                s: signal.signal(s, _request_stop) for s in (signal.SIGTERM, signal.SIGINT)
            }

        try:
            while epoch < max_ep and selector.stale < selector.patience:
                t0 = time.monotonic()
                model.train()
                criterion.train()
                total_loss = 0.0
                n_steps = 0
                for metas, inputs, targets in train_loader:
                    if stop_requested:
                        return {
                            "status": "interrupted",
                            "resume_from": str(last_path),
                            "completed_epoch": epoch,
                        }
                    optimizer.zero_grad(set_to_none=True)
                    moved_in, moved_tgt = move(inputs, device), move(targets, device)
                    outputs = forward(model, backbone, moved_in, moved_tgt, metas, epoch=epoch)
                    loss, _ = criterion(outputs.get("native_output", outputs), moved_tgt, epoch)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite sa_qd/{backbone} loss at ep={epoch + 1}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, clip, error_if_nonfinite=True)
                    optimizer.step()
                    total_loss += float(loss.detach().item())
                    n_steps += 1
                    if smoke_steps > 0 and n_steps >= smoke_steps:
                        break

                epoch += 1
                predictions = predict(model, val_ds, cfg, device)
                metrics = evaluate(predictions, val_ds.data)
                val_map = float(score("gmr", metrics))
                decision = selector.update(epoch, val_map)
                history.append(
                    {
                        "epoch": epoch,
                        "loss": total_loss / max(n_steps, 1),
                        "selection_score": val_map,
                        "improved": decision["improved"],
                        "stale": selector.stale,
                        "metrics": metrics,
                    }
                )
                state = payload()
                if decision["improved"]:
                    ck.save(best_path, state)
                    dump_json(out_dir / "best_val_metrics.json", metrics)
                    dump_jsonl(out_dir / "best_val_predictions.jsonl", predictions)
                ck.save(last_path, state)
                dump_jsonl(out_dir / "history.jsonl", history)

                print(
                    f"[sa_qd/{backbone}] ep={epoch:03d}/{max_ep} loss={total_loss / max(n_steps, 1):.4f} "
                    f"val_mAP={val_map:.2f} best={selector.best:.2f} (ep={selector.best_epoch}, "
                    f"stale={selector.stale}/{pat}) dt={time.monotonic() - t0:.1f}s",
                    flush=True,
                )

                if smoke_steps > 0:
                    summary = {
                        "status": "smoke_complete",
                        "stage": "gmr",
                        "variant": "sa_qd",
                        "backbone": backbone,
                        "qd_rate": float(qd_rate),
                        "identity": identity,
                        "completed_epoch": epoch,
                        "best_epoch": selector.best_epoch,
                        "best_val_mAP": selector.best,
                        "best_score": selector.best,
                        "metric": selector.metric,
                        "smoke_steps": int(smoke_steps),
                        "best_sha256": sha256(best_path) if best_path.is_file() else "",
                        "test_used_for_selection": False,
                    }
                    dump_json(out_dir / "summary.json", summary)
                    return summary

                if stop_requested:
                    return {
                        "status": "interrupted",
                        "resume_from": str(last_path),
                        "completed_epoch": epoch,
                    }

            summary = {
                "status": "complete",
                "stage": "gmr",
                "variant": "sa_qd",
                "backbone": backbone,
                "qd_rate": float(qd_rate),
                "identity": identity,
                "completed_epoch": epoch,
                "best_epoch": selector.best_epoch,
                "best_val_mAP": selector.best,
                "best_score": selector.best,
                "metric": selector.metric,
                "reason": "patience" if selector.stale >= selector.patience else "max_epochs",
                "best_sha256": sha256(best_path),
                "source": source_id,
                "train_val_assets": assets_id,
                "test_used_for_selection": False,
            }
            dump_json(complete_path, summary)
            dump_json(out_dir / "summary.json", summary)
            return summary
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
