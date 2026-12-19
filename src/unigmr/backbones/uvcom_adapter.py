"""UVCOM GMR & DMMA adapter retaining global/local similarity and saliency losses."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..modules.binding_loss import compute_binding_loss
from ..modules.dmma import build_interlayer_adapter
from .bam_adapter import BAMLoss
from .loss import select


class UVModel(nn.Module):
    def __init__(self, native: nn.Module, dimension: int, options=None) -> None:
        super().__init__()
        self.native = native
        self.exist_head = nn.Sequential(nn.Linear(dimension, dimension), nn.ReLU(), nn.Linear(dimension, 1))
        self._decoder_features = None
        self.native.class_embed.register_forward_pre_hook(self._capture)

        num_queries = getattr(options, "num_queries", getattr(native, "num_queries", 30))
        hidden_dim = getattr(options, "hidden_dim", getattr(native, "hidden_dim", 256))
        if options is None:
            raise ValueError("Explicit Baseline or DMMA options are required for UVCOM")
        self.query_cgp = build_interlayer_adapter(options, hidden_dim, num_queries)
        self.native.CIM.decoder.interlayer_adapter = self.query_cgp

    def _capture(self, module, args) -> None:
        self._decoder_features = args[0][-1]

    def forward(self, **inputs) -> dict:
        src_vid = inputs.get("src_vid")
        src_txt = inputs.get("src_txt")
        src_txt_mask = inputs.get("src_txt_mask")
        src_vid_mask = inputs.get("src_vid_mask")
        if self.query_cgp is not None and src_txt is not None:
            self.query_cgp.clear_diagnostics()
            txt_proj = self.native.input_txt_proj(src_txt)
            semantic_mask = src_txt_mask.bool()
            semantic_count = semantic_mask.sum(dim=1, keepdim=True).clamp_min(1)
            query_semantic = (txt_proj * semantic_mask.unsqueeze(-1).to(txt_proj.dtype)).sum(dim=1) / semantic_count.to(
                txt_proj.dtype
            )
            self.native.CIM.decoder.interlayer_adapter_kwargs = {
                "query_semantic": query_semantic,
                "video_length": src_vid.shape[1],
            }
        self._decoder_features = None
        try:
            out = self.native(**inputs)
            if self._decoder_features is None:
                raise RuntimeError("Missing UVCOM final decoder representation")
            out["pred_exist_logits"] = self.exist_head(self._decoder_features.amax(dim=1)).squeeze(-1)
            if self.query_cgp is not None and self.query_cgp.last_output is not None:
                out["query_cgp_temporal_attention"] = self.query_cgp.last_output.temporal_attention
                if getattr(self.query_cgp.last_output, "basis_weights", None) is not None:
                    out["query_cgp_basis_weights"] = self.query_cgp.last_output.basis_weights
                out["query_cgp_video_mask"] = src_vid_mask.bool()
            return out
        finally:
            self._decoder_features = None


class UVLoss(BAMLoss):
    def similarity(self, outputs: dict, targets: dict) -> torch.Tensor:
        sim = outputs["sim"]["VLA_Sim"]
        clip, mask = outputs["sim"]["CTA_Sim"]
        positive = torch.where(targets["exist_label"] > 0)[0]
        if len(positive):
            inter = sim[positive][:, positive]
            groups = targets["video_group"][positive]
            duplicate = groups[:, None].eq(groups[None, :])
            duplicate.fill_diagonal_(False)
            inter = inter.masked_fill(duplicate, float("-inf"))
            label = torch.arange(len(positive), device=sim.device)
            inter_loss = (F.cross_entropy(inter, label) + F.cross_entropy(inter.T, label)) / 2
        else:
            inter_loss = sim.sum() * 0
        mask = mask.bool()
        clip_logp = F.log_softmax(clip.masked_fill(~mask, float("-inf")), dim=-1)
        gt = targets["saliency_all_labels"].bool() & mask
        intra = -(clip_logp.masked_fill(~gt, 0)).mean()
        return 0.5 * (inter_loss + intra)

    def forward(self, outputs: dict, targets: dict, epoch: int = 0) -> tuple[torch.Tensor, dict]:
        logit = outputs["pred_exist_logits"].reshape(-1)
        batch = len(logit)
        positive = torch.where(targets["exist_label"] > 0)[0]
        losses = {}
        primary_matches = None
        levels = [outputs] + list(outputs.get("aux_outputs", []))
        for level, out in enumerate(levels):
            suffix = "" if level == 0 else f"_{level - 1}"
            matches = [(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)) for _ in range(batch)]
            if len(positive):
                pos_out = select({k: v for k, v in out.items() if k not in ("aux_outputs", "sim")}, positive, batch)
                pos_targets = select(targets, positive, batch)
                pos_matches = self.native.matcher(pos_out, pos_targets)
                for index, match in zip(positive.tolist(), pos_matches):
                    matches[index] = match
                for key, value in self.native.loss_spans(pos_out, pos_targets, pos_matches).items():
                    losses[key + suffix] = value
            else:
                losses["loss_span" + suffix] = logit.sum() * 0
                losses["loss_giou" + suffix] = logit.sum() * 0
            losses["loss_label" + suffix] = self.native.loss_labels(out, targets, matches, log=False)["loss_label"]
            if level == 0:
                primary_matches = matches
        losses["loss_saliency"] = self.saliency(outputs, targets)
        losses["loss_sim"] = self.similarity(outputs, targets)
        losses["loss_exist"] = F.binary_cross_entropy_with_logits(logit, targets["exist_label"])
        if "loss_query_cgp_bind" not in losses and "query_cgp_temporal_attention" in outputs:
            losses.update(compute_binding_loss(outputs, targets, indices=primary_matches))
        total = sum(value * self.weight_dict[key] for key, value in losses.items() if key in self.weight_dict)
        if not torch.isfinite(total):
            raise FloatingPointError("Non-finite UVCOM loss")
        return total, losses
