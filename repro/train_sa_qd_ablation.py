#!/usr/bin/env python3
"""Train Appendix Table 13 (tab_r2) -SA+QD multi-moment baseline ablation.

Applies Pujol-Perich et al. (CVPR 2026) -SA+QD to DETR VMR backbones:
  1. -SA: Remove self-attention sublayer in every decoder layer.
  2. +QD: Randomly zero out qd_rate=25% of learnable decoder queries during training.

Matches archived checkpoints under `checkpoints/ablation_sa_qd/<backbone>/best.pt`.
"""
from __future__ import annotations

import argparse
import functools
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import ROOT, configure_data, output_dir, read, setup_sources  # noqa: E402

SA_QD_BACKBONES = ("moment_detr", "qd_detr", "cg_detr", "bam_detr")


def patch_sa_qd(model, backbone: str, qd_rate: float = 0.25) -> dict:
    import torch

    removed_sa_layers = 0
    if backbone in ("qd_detr", "cg_detr"):
        for layer in model.transformer.decoder.layers:
            layer.rm_self_attn_decoder = True
            for name, p in layer.named_parameters():
                if name.startswith(("sa_", "self_attn", "norm1")):
                    p.requires_grad_(False)
            removed_sa_layers += 1
        transformer = model.transformer
    elif backbone == "bam_detr":
        for layer in model.native.transformer.decoder.layers:
            layer.rm_self_attn_decoder = True
            for name, p in layer.named_parameters():
                if name.startswith(("sa_", "self_attn", "norm1")):
                    p.requires_grad_(False)
            removed_sa_layers += 1
        transformer = model.native.transformer
    elif backbone == "moment_detr":
        for layer in model.transformer.decoder.layers:
            for name, p in layer.named_parameters():
                if name.startswith(("self_attn", "norm1")):
                    p.requires_grad_(False)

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
            removed_sa_layers += 1
        transformer = model.transformer
    else:
        raise ValueError(f"Unsupported backbone for -SA+QD: {backbone}")

    if backbone == "bam_detr":
        orig_dec_forward = transformer.decoder.forward

        @functools.wraps(orig_dec_forward)
        def _qd_dec_forward(tgt, memory, src, *args, **kwargs):
            refpoints_unsigmoid = kwargs.get("refpoints_unsigmoid")
            if transformer.training and qd_rate > 0.0:
                m = torch.bernoulli(torch.full((tgt.shape[0], 1, 1), 1.0 - qd_rate, device=tgt.device, dtype=tgt.dtype))
                tgt = tgt * m
                if refpoints_unsigmoid is not None:
                    kwargs["refpoints_unsigmoid"] = refpoints_unsigmoid * m
            return orig_dec_forward(tgt, memory, src, *args, **kwargs)

        transformer.decoder.forward = _qd_dec_forward
    else:
        orig_tf_forward = transformer.forward

        @functools.wraps(orig_tf_forward)
        def _qd_tf_forward(src, mask, query_embed, pos_embed, *args, **kwargs):
            if transformer.training and qd_rate > 0.0:
                m = torch.bernoulli(torch.full((query_embed.shape[0], 1), 1.0 - qd_rate, device=query_embed.device, dtype=query_embed.dtype))
                query_embed = query_embed * m
            return orig_tf_forward(src, mask, query_embed, pos_embed, *args, **kwargs)

        transformer.forward = _qd_tf_forward

    return {"removed_sa_layers": removed_sa_layers, "qd_rate": qd_rate}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=SA_QD_BACKBONES, required=True)
    parser.add_argument("--qd-rate", type=float, default=0.25)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    setup_sources(None)

    import torch
    from torch.utils.data import DataLoader
    from soccergmr.backbones import registry
    from soccergmr.checkpoint import save, seed_all
    from soccergmr.data import SoccerDataset, collate, move
    from soccergmr.evaluation import evaluate
    from soccergmr.io import dump_json

    cfg = read(ROOT / "configs/baseline_original" / f"{args.backbone}.json")
    cfg["_method"] = "baseline"
    cfg["architecture"]["use_query_cgp"] = False
    cfg["protocol"]["batch_size"] = 8
    cfg["protocol"]["workers"] = 0
    cfg["protocol"]["max_epochs"] = int(args.max_epochs)
    cfg["protocol"]["patience"] = int(args.patience)
    configure_data(cfg, "val")

    out = output_dir(args.output, f"ablation_sa_qd/{args.backbone}")
    seed_all(cfg["protocol"]["seed"])
    spec = registry.get_spec(args.backbone)
    model, criterion = registry.build(cfg, args.device)
    info = patch_sa_qd(model, args.backbone, qd_rate=args.qd_rate)
    print(f"[sa_qd/{args.backbone}] Patched {info}", flush=True)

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

        metrics = evaluate(model, args.backbone, val_loader, cfg["data"]["splits"]["val"], args.device, cfg)
        val_map = float(metrics["brief"]["mAP"])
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
                print(f"[sa_qd/{args.backbone}] Early stop at ep={epoch}, best_ep={best_epoch}, best_val_mAP={best_val:.2f}", flush=True)
                break

    dump_json(out / "summary.json", {"variant": "sa_qd", "backbone": args.backbone, "best_epoch": best_epoch, "best_val_mAP": best_val})
    print(f"[sa_qd/{args.backbone}] Saved best checkpoint to {out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
