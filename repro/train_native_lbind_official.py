"""Train Baseline + 0-parameter Native L_bind under the official Baseline training recipe.

Uses `configs/baseline_original/<backbone>.json` with `protocol.{batch_size,learning_rate,max_epochs,patience}`
aligned to the official recipe (patience=50), and attaches a 0-parameter forward hook on Decoder Layer-0
cross-attention to supervise `loss_query_cgp_bind` (weight=0.2) without adding any parameters.
"""
import argparse
import functools
from pathlib import Path

from common import ROOT, configure_data, output_dir, read, setup_sources


def _get_layer0_cross_attn(model, backbone: str):
    if backbone in ("moment_detr", "qd_detr", "cg_detr", "eatr"):
        layer0 = model.transformer.decoder.layers[0]
    elif backbone == "sim_detr":
        layer0 = model.semantic_model.base_model.transformer.decoder.layers[0]
    elif backbone == "uvcom":
        layer0 = model.native.CIM.decoder.layers[0]
    elif backbone in ("bam_detr", "bm_detr"):
        layer0 = model.native.transformer.decoder.layers[0]
    else:
        raise ValueError(f"Unsupported backbone for native L_bind hook: {backbone}")
    if hasattr(layer0, "cross_attn"):
        return layer0.cross_attn
    if hasattr(layer0, "multihead_attn"):
        return layer0.multihead_attn
    raise AttributeError(f"Cannot find cross_attn or multihead_attn on {backbone} layer 0 ({type(layer0)})")


def attach_native_lbind_hook(model, backbone: str):
    import torch

    cross_attn = _get_layer0_cross_attn(model, backbone)
    captured = {"attn": None}

    def _hook(module, args, output):
        if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
            raise RuntimeError(f"Native cross-attention on {backbone} did not return attention weights")
        attn = output[1]
        if attn.ndim == 4:
            attn = attn.mean(dim=1)
        elif attn.ndim != 3:
            raise RuntimeError(f"Unexpected native attention shape on {backbone}: {tuple(attn.shape)}")
        captured["attn"] = attn

    cross_attn.register_forward_hook(_hook)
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
    return cross_attn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=("cg_detr", "sim_detr", "qd_detr", "eatr", "moment_detr"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    setup_sources(None)

    import torch
    import soccergmr.train as train_mod
    from soccergmr.io import fingerprint

    torch.set_num_threads(2)
    dmma_cfg = read(ROOT / "configs/dmma_official_recipe" / f"{args.backbone}.json")
    config = configure_data(read(ROOT / "configs/baseline_original" / f"{args.backbone}.json"), "val")
    config["_method"] = "baseline"
    config["description"] = f"{args.backbone} baseline + native L_bind (official recipe)"
    config["architecture"]["use_query_cgp"] = False
    config["protocol"]["workers"] = 0
    for k in ("batch_size", "learning_rate", "max_epochs"):
        config["protocol"][k] = dmma_cfg["protocol"][k]
    config["protocol"]["patience"] = int(args.patience)
    config.pop("identity", None)
    config["identity"] = fingerprint(config)

    orig_build = train_mod.build

    def hooked_build(cfg, device):
        model, criterion = orig_build(cfg, device)
        attach_native_lbind_hook(model, args.backbone)
        criterion.weight_dict["loss_query_cgp_bind"] = 0.2
        return model, criterion

    train_mod.build = hooked_build
    p = config["protocol"]
    print(
        f"[native-lbind-official] {args.backbone}: bs={p['batch_size']} lr={p['learning_rate']} "
        f"max_epochs={p['max_epochs']} patience={p['patience']} params=0_extra",
        flush=True,
    )
    out = output_dir(args.output, "native_lbind_official") / args.backbone / "native_lbind"
    print(train_mod.train(config, out, "gmr", args.device, None, args.resume))


if __name__ == "__main__":
    main()
