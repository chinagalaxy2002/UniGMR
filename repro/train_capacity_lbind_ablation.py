#!/usr/bin/env python3
"""Train Appendix Table 12 (tab_r1) capacity vs. L_bind decoupling ablations.

Supported variants (matches `checkpoints/ablation_capacity_lbind/<variant>/<backbone>/best.pt`):
  - `mlp_adapter`:           Baseline + 0.99M zero-initialized slot-wise residual MLP shell (no L_bind)
  - `rtr_noloss`:            DMMA mask A (RTR only) with L_bind disabled (weight = 0.0)
  - `dmma_noloss`:           Full DMMA (mask ABC) with L_bind disabled (weight = 0.0)
  - `baseline_native_lbind`: Baseline + 0-parameter L_bind on native Decoder Layer-0 cross-attention
"""
from __future__ import annotations

import argparse
import functools
import sys
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import BACKBONES, ROOT, configure_data, output_dir, read, setup_sources  # noqa: E402

VARIANTS = ("mlp_adapter", "rtr_noloss", "dmma_noloss", "baseline_native_lbind")


def _install_zero_init_mlp_shell(model, backbone: str):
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

    shell = ZeroInitMLPShell(hidden_dim=256, mlp_dim=1924)
    model.query_cgp = shell
    if backbone in ("moment_detr", "qd_detr", "cg_detr", "eatr", "sim_detr"):
        model.transformer.decoder.interlayer_adapter = shell
    elif backbone in ("bam_detr", "bm_detr"):
        model.native.transformer.decoder.interlayer_adapter = shell
    elif backbone == "uvcom":
        model.native.CIM.decoder.interlayer_adapter = shell
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    return shell


def _attach_native_lbind_hook(model, backbone: str):
    import torch

    if backbone in ("moment_detr", "qd_detr", "cg_detr", "eatr", "sim_detr"):
        layer0 = model.transformer.decoder.layers[0]
    elif backbone == "uvcom":
        layer0 = model.native.CIM.decoder.layers[0]
    elif backbone in ("bam_detr", "bm_detr"):
        layer0 = model.native.transformer.decoder.layers[0]
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    cross_attn = getattr(layer0, "cross_attn", None) or getattr(layer0, "multihead_attn", None)
    if cross_attn is None:
        raise AttributeError(f"No cross_attn/multihead_attn found on {backbone} layer 0")

    captured = {"attn": None}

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
    return cross_attn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    use_abc = args.variant in ("rtr_noloss", "dmma_noloss")
    setup_sources("checkpoints/dmma_abc/A" if use_abc else None)

    import torch
    from torch.utils.data import DataLoader
    from soccergmr.backbones import registry
    from soccergmr.checkpoint import save, seed_all
    from soccergmr.data import SoccerDataset, collate, move
    from soccergmr.evaluation import evaluate
    from soccergmr.io import dump_json
    from soccergmr.predict import predict
    from soccergmr.selection import score

    cfg_path = (
        ROOT / "configs/dmma_abc/A" / f"{args.backbone}.json"
        if use_abc
        else ROOT / "configs/baseline_original" / f"{args.backbone}.json"
    )
    if not cfg_path.is_file():
        cfg_path = ROOT / "configs/dmma_main" / f"{args.backbone}.json"
    cfg = read(cfg_path)
    cfg["_method"] = "e9" if use_abc else "baseline"
    cfg["architecture"]["use_query_cgp"] = False
    if args.variant == "rtr_noloss":
        cfg["architecture"]["abc_active_modules"] = "A"
    elif args.variant == "dmma_noloss":
        cfg["architecture"]["abc_active_modules"] = "ABC"
    cfg["protocol"]["batch_size"] = 8
    cfg["protocol"]["workers"] = 0
    cfg["protocol"]["max_epochs"] = int(args.max_epochs)
    cfg["protocol"]["patience"] = int(args.patience)
    if args.lr is not None:
        cfg["protocol"]["learning_rate"] = float(args.lr)
    configure_data(cfg, "val")

    out = output_dir(args.output, f"ablation_capacity_lbind/{args.variant}/{args.backbone}")
    seed_all(cfg["protocol"]["seed"])
    spec = registry.get_spec(args.backbone)
    model, criterion = registry.build(cfg, args.device)

    if args.variant in ("rtr_noloss", "dmma_noloss"):
        for k in ("loss_query_cgp_bind", "loss_query_cgp_route"):
            if k in criterion.weight_dict:
                criterion.weight_dict[k] = 0.0
    elif args.variant == "baseline_native_lbind":
        _attach_native_lbind_hook(model, args.backbone)
        criterion.weight_dict["loss_query_cgp_bind"] = 0.2
    elif args.variant == "mlp_adapter":
        _install_zero_init_mlp_shell(model, args.backbone).to(args.device)
        if "loss_query_cgp_bind" in criterion.weight_dict:
            criterion.weight_dict["loss_query_cgp_bind"] = 0.0

    train_ds = SoccerDataset(cfg, "train", spec)
    val_ds = SoccerDataset(cfg, "val", spec)
    train_loader = DataLoader(train_ds, batch_size=cfg["protocol"]["batch_size"], shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=cfg["protocol"]["eval_batch_size"], shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["protocol"]["learning_rate"]),
        weight_decay=float(cfg["protocol"]["weight_decay"]),
    )
    clip = float(cfg["protocol"].get("grad_clip", 0.1))
    best_val = -1.0
    best_epoch = -1
    bad = 0

    for epoch in range(int(cfg["protocol"]["max_epochs"])):
        model.train()
        for metas, inputs, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = registry.forward(model, args.backbone, move(inputs, args.device), move(targets, args.device), metas, epoch=epoch)
            loss, _ = criterion(outputs.get("native_output", outputs), move(targets, args.device), epoch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()

        predictions = predict(model, val_ds, cfg, args.device)
        metrics = evaluate(predictions, val_ds.data)
        val_map = float(score("gmr", metrics))
        if val_map > best_val:
            best_val = val_map
            best_epoch = epoch
            bad = 0
            save(
                out / "best.pt",
                {
                    "stage": "gmr",
                    "epoch": epoch,
                    "config": cfg,
                    "model": model.state_dict(),
                    "selector": {"metric": "val_mAP", "best": best_val, "test_used": False},
                },
            )
        else:
            bad += 1
            if bad >= int(cfg["protocol"]["patience"]):
                print(f"[{args.variant}/{args.backbone}] Early stop at ep={epoch}, best_ep={best_epoch}, best_val_mAP={best_val:.2f}", flush=True)
                break

    dump_json(out / "summary.json", {"variant": args.variant, "backbone": args.backbone, "best_epoch": best_epoch, "best_val_mAP": best_val})
    print(f"[{args.variant}/{args.backbone}] Saved best checkpoint to {out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
