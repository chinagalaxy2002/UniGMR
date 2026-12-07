#!/usr/bin/env python3
"""Train Appendix Table 13 (tab_r2) -SA+QD multi-moment baseline ablation across all 8 DETR backbones.

Applies Pujol-Perich et al. (CVPR 2026) -SA+QD to DETR VMR backbones:
  1. -SA: Remove inter-query self-attention sublayer in every decoder layer.
  2. +QD: Randomly zero out qd_rate=25% of learnable/event decoder queries during training.

Matches archived checkpoints under `checkpoints/ablation_sa_qd/<backbone>/best.pt`.
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import BACKBONES, DATA, ROOT, configure_data, output_dir, read, read_lines, setup_sources  # noqa: E402

SA_QD_BACKBONES = tuple(BACKBONES)

# Matched Table S1 baseline recipes per backbone
DEFAULT_RECIPES = {
    "moment_detr": {"batch_size": 8, "lr": 3e-5, "max_epochs": 200, "patience": 50},
    "qd_detr": {"batch_size": 8, "lr": 3e-5, "max_epochs": 200, "patience": 50},
    "cg_detr": {"batch_size": 8, "lr": 3e-5, "max_epochs": 200, "patience": 50},
    "bam_detr": {"batch_size": 8, "lr": 3e-5, "max_epochs": 200, "patience": 50},
    "sim_detr": {"batch_size": 8, "lr": 5e-5, "max_epochs": 400, "patience": 50},
    "eatr": {"batch_size": 32, "lr": 3e-5, "max_epochs": 200, "patience": 50},
    "bm_detr": {"batch_size": 8, "lr": 3e-5, "max_epochs": 200, "patience": 50},
    "uvcom": {"batch_size": 8, "lr": 3e-5, "max_epochs": 200, "patience": 50},
}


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
    import torch

    # First decoder layer includes text-conditioned gated fusion; drop inter-query gate_self_attn too.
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


def patch_sa_only(model, backbone: str, freeze_sa: bool = True) -> int:
    removed_sa_layers = 0
    if backbone in ("qd_detr", "cg_detr"):
        for layer in model.transformer.decoder.layers:
            layer.rm_self_attn_decoder = True
            if freeze_sa:
                for name, p in layer.named_parameters():
                    if name.startswith(("sa_", "self_attn", "norm1")):
                        p.requires_grad_(False)
            removed_sa_layers += 1
    elif backbone == "sim_detr":
        tf = model.semantic_model.base_model.transformer if hasattr(model, "semantic_model") else model.transformer
        for layer in tf.decoder.layers:
            layer.rm_self_attn_decoder = True
            if freeze_sa:
                for name, p in layer.named_parameters():
                    if name.startswith(("sa_", "self_attn", "norm1")):
                        p.requires_grad_(False)
            removed_sa_layers += 1
    elif backbone in ("bam_detr", "bm_detr"):
        for layer in model.native.transformer.decoder.layers:
            layer.rm_self_attn_decoder = True
            if freeze_sa:
                for name, p in layer.named_parameters():
                    if name.startswith(("sa_", "self_attn", "norm1")):
                        p.requires_grad_(False)
            removed_sa_layers += 1
    elif backbone == "uvcom":
        for layer in model.native.CIM.decoder.layers:
            layer.rm_self_attn_decoder = True
            if freeze_sa:
                for name, p in layer.named_parameters():
                    if name.startswith(("sa_", "self_attn", "norm1")):
                        p.requires_grad_(False)
            removed_sa_layers += 1
    elif backbone == "moment_detr":
        for layer in model.transformer.decoder.layers:
            if freeze_sa:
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
    elif backbone == "eatr":
        for layer in model.transformer.decoder.layers:
            if freeze_sa:
                for name, p in layer.named_parameters():
                    if name.startswith(("sa_", "self_attn", "norm1", "gate_self_attn")):
                        p.requires_grad_(False)
            layer.forward = functools.partial(_eatr_no_sa_layer_forward, layer)
            removed_sa_layers += 1
    else:
        raise ValueError(f"Unsupported backbone for -SA+QD: {backbone}")
    return removed_sa_layers


def patch_sa_qd(model, backbone: str, qd_rate: float = 0.25) -> dict:
    import torch

    removed_sa_layers = patch_sa_only(model, backbone, freeze_sa=True)

    if backbone == "bam_detr":
        transformer = model.native.transformer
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
    elif backbone == "bm_detr":
        transformer = model.native.transformer
        orig_dec_forward = transformer.decoder.forward

        @functools.wraps(orig_dec_forward)
        def _qd_bm_dec_forward(tgt, memory, *args, **kwargs):
            refpoints_unsigmoid = kwargs.get("refpoints_unsigmoid")
            if transformer.training and qd_rate > 0.0:
                m = torch.bernoulli(torch.full((tgt.shape[0], 1, 1), 1.0 - qd_rate, device=tgt.device, dtype=tgt.dtype))
                tgt = tgt * m
                if refpoints_unsigmoid is not None:
                    kwargs["refpoints_unsigmoid"] = refpoints_unsigmoid * m
            return orig_dec_forward(tgt, memory, *args, **kwargs)

        transformer.decoder.forward = _qd_bm_dec_forward
    elif backbone == "uvcom":
        cim = model.native.CIM
        orig_dec_forward = cim.decoder.forward

        @functools.wraps(orig_dec_forward)
        def _qd_uv_dec_forward(tgt, memory, *args, **kwargs):
            refpoints_unsigmoid = kwargs.get("refpoints_unsigmoid")
            if cim.training and qd_rate > 0.0:
                m = torch.bernoulli(torch.full((tgt.shape[0], 1, 1), 1.0 - qd_rate, device=tgt.device, dtype=tgt.dtype))
                tgt = tgt * m
                if refpoints_unsigmoid is not None:
                    kwargs["refpoints_unsigmoid"] = refpoints_unsigmoid * m
            return orig_dec_forward(tgt, memory, *args, **kwargs)

        cim.decoder.forward = _qd_uv_dec_forward
    elif backbone == "eatr":
        decoder = model.transformer.decoder
        orig_slot_forward = decoder.slot_atten.forward

        @functools.wraps(orig_slot_forward)
        def _qd_slot_forward(*args, **kwargs):
            slots = orig_slot_forward(*args, **kwargs)  # [bsz, num_queries, d]
            if decoder.training and qd_rate > 0.0:
                m = torch.bernoulli(torch.full((1, slots.shape[1], 1), 1.0 - qd_rate, device=slots.device, dtype=slots.dtype))
                slots = slots * m
            return slots

        decoder.slot_atten.forward = _qd_slot_forward
    else:
        # moment_detr, qd_detr, cg_detr, sim_detr
        transformer = (
            model.semantic_model.base_model.transformer
            if backbone == "sim_detr" and hasattr(model, "semantic_model")
            else model.transformer
        )
        orig_tf_forward = transformer.forward

        @functools.wraps(orig_tf_forward)
        def _qd_tf_forward(src, mask, query_embed, pos_embed, *args, **kwargs):
            if transformer.training and qd_rate > 0.0:
                m = torch.bernoulli(torch.full((query_embed.shape[0], 1), 1.0 - qd_rate, device=query_embed.device, dtype=query_embed.dtype))
                query_embed = query_embed * m
            return orig_tf_forward(src, mask, query_embed, pos_embed, *args, **kwargs)

        transformer.forward = _qd_tf_forward

    return {"removed_sa_layers": removed_sa_layers, "qd_rate": qd_rate}


def evaluate_best_on_tests(backbone: str, best_ckpt: Path, out: Path, device: str) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from localization import native_export
    from soccergmr.backbones import registry
    from soccergmr.data import SoccerDataset, collate, move
    from soccergmr.evaluation.official.metrics import compute_mAP
    from soccergmr.io import dump_json, dump_jsonl
    from soccergmr.predict import export
    from appendix_tables import compute_3way_and_oracle

    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    cfg["protocol"]["workers"] = 0
    configure_data(cfg, "val")
    spec = registry.get_spec(backbone)
    model, _ = registry.build(cfg, device)
    patch_sa_only(model, backbone, freeze_sa=False)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    results = {}
    for sp in ("test_standard", "test_full"):
        configure_data(cfg, sp)
        ds = SoccerDataset(cfg, sp, spec)
        loader = DataLoader(ds, batch_size=cfg["protocol"]["eval_batch_size"], shuffle=False, collate_fn=collate)
        local_rows, native_rows = [], []
        with torch.inference_mode():
            for metas, inputs, _ in loader:
                outputs = registry.forward(model, backbone, move(inputs, device), metas=metas)
                loc = outputs.get("native_output", outputs)
                local_rows.extend(export(loc, metas))
                native_rows.extend(native_export(loc, metas))
        dump_jsonl(out / f"{sp}_local.jsonl", local_rows)
        dump_jsonl(out / f"{sp}_native.jsonl", native_rows)
        lbl = read_lines(Path(cfg["data"]["splits"][sp]))
        diag = compute_3way_and_oracle(native_rows, lbl)
        overall_map = float(diag["mAP"])
        results[sp] = {"mAP": round(overall_map, 2), "diag_3way": diag}
        print(
            f"[sa_qd/{backbone}] {sp}: mAP={overall_map:.2f} "
            f"SlotPrec={diag['SlotPrec%']:.2f} BgMiss={diag['BgMiss%']:.2f} "
            f"Multi.AP={diag['Multi.AP']:.2f} ActSlots={diag['Act_Slots']:.2f} "
            f"OracleNoBg={diag['Oracle_NoBg']:.2f}",
            flush=True,
        )
    dump_json(out / "test_eval.json", results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=SA_QD_BACKBONES, required=True)
    parser.add_argument("--qd-rate", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--eval-after-train", action="store_true", help="Evaluate best.pt on test_standard and test_full after training.")
    parser.add_argument("--smoke-steps", type=int, default=0, help="Run N training steps and exit (for smoke verification).")
    args = parser.parse_args()

    setup_sources(None)

    import torch
    from torch.utils.data import DataLoader
    from soccergmr.backbones import registry
    from soccergmr.checkpoint import save, seed_all
    from soccergmr.data import SoccerDataset, collate, move
    from soccergmr.evaluation import evaluate
    from soccergmr.io import dump_json
    from soccergmr.predict import predict
    from soccergmr.selection import score

    recipe = DEFAULT_RECIPES[args.backbone]
    batch_size = int(args.batch_size or recipe["batch_size"])
    lr = float(args.lr or recipe["lr"])
    max_epochs = int(args.max_epochs or recipe["max_epochs"])
    patience = int(args.patience or recipe["patience"])

    cfg = read(ROOT / "configs/baseline_original" / f"{args.backbone}.json")
    cfg["_method"] = "baseline"
    cfg["architecture"]["use_query_cgp"] = False
    cfg["protocol"]["batch_size"] = batch_size
    cfg["protocol"]["learning_rate"] = lr
    cfg["protocol"]["workers"] = 0
    cfg["protocol"]["max_epochs"] = max_epochs
    cfg["protocol"]["patience"] = patience
    configure_data(cfg, "val")

    out = output_dir(args.output, f"ablation_sa_qd/{args.backbone}")
    seed_all(cfg["protocol"]["seed"])
    spec = registry.get_spec(args.backbone)
    model, criterion = registry.build(cfg, args.device)
    info = patch_sa_qd(model, args.backbone, qd_rate=args.qd_rate)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(
        f"[sa_qd/{args.backbone}] Patched {info} | bs={batch_size} lr={lr} max_ep={max_epochs} pat={patience} | "
        f"trainable={trainable:,} frozen_sa={frozen:,}",
        flush=True,
    )

    train_ds = SoccerDataset(cfg, "train", spec)
    val_ds = SoccerDataset(cfg, "val", spec)
    train_loader = DataLoader(train_ds, batch_size=cfg["protocol"]["batch_size"], shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=cfg["protocol"]["eval_batch_size"], shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["protocol"]["learning_rate"]),
        weight_decay=float(cfg["protocol"]["weight_decay"]),
    )
    clip = float(cfg["protocol"].get("gradient_clip", cfg["protocol"].get("grad_clip", 0.1)))
    best_val = -1.0
    best_epoch = -1
    bad = 0

    for epoch in range(int(cfg["protocol"]["max_epochs"])):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        n_steps = 0
        for metas, inputs, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = registry.forward(model, args.backbone, move(inputs, args.device), move(targets, args.device), metas, epoch=epoch)
            loss, _ = criterion(outputs.get("native_output", outputs), move(targets, args.device), epoch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            total_loss += float(loss.detach().item())
            n_steps += 1
            if args.smoke_steps > 0 and n_steps >= args.smoke_steps:
                break

        predictions = predict(model, val_ds, cfg, args.device)
        metrics = evaluate(predictions, val_ds.data)
        val_map = float(score("gmr", metrics))
        improved = val_map > best_val
        if improved:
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

        print(
            f"[sa_qd/{args.backbone}] ep={epoch:03d}/{max_epochs} loss={total_loss/max(n_steps,1):.4f} "
            f"val_mAP={val_map:.2f} best={best_val:.2f} (ep={best_epoch}, stale={bad}/{patience}) "
            f"dt={time.time()-t0:.1f}s",
            flush=True,
        )
        if args.smoke_steps > 0:
            print(f"[sa_qd/{args.backbone}] FULL SMOKE TRAIN+VAL+SAVE OK", flush=True)
            break
        if bad >= int(cfg["protocol"]["patience"]):
            print(f"[sa_qd/{args.backbone}] Early stop at ep={epoch}, best_ep={best_epoch}, best_val_mAP={best_val:.2f}", flush=True)
            break

    summary = {"variant": "sa_qd", "backbone": args.backbone, "best_epoch": best_epoch, "best_val_mAP": best_val, "recipe": recipe}
    if args.eval_after_train and (out / "best.pt").is_file():
        summary["test_eval"] = evaluate_best_on_tests(args.backbone, out / "best.pt", out, args.device)
    dump_json(out / "summary.json", summary)
    print(f"[sa_qd/{args.backbone}] COMPLETE -> {out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
