"""Shared matched temporal-attention supervision used by SI-Bind E9.

Extracted unchanged from the trained source's shared loss helper. Legacy output
and loss keys are retained for compatibility with the native adapters. E9 has
no prompt-basis routes, so the optional routing term evaluates to zero.
"""
from __future__ import annotations
import torch
from torch import Tensor

def span_cxw_to_xx(cxw: Tensor) -> Tensor:
    cx, w = cxw.unbind(-1)
    b = [cx - 0.5 * w, cx + 0.5 * w]
    return torch.stack(b, dim=-1)


def compute_binding_loss(outputs: dict, targets: dict, matcher=None, indices=None, span_loss_type: str = "l1") -> dict:
    """Compute native binding loss and optional routing entropy regularization."""
    required = {
        "query_cgp_temporal_attention",
        "query_cgp_video_mask",
    }
    if (
        targets is None
        or "span_labels" not in targets
        or not required.issubset(outputs)
    ):
        zero = outputs.get("pred_logits", torch.tensor(0.0)).sum() * 0.0
        return {
            "loss_query_cgp_bind": zero,
            "loss_query_cgp_route": zero,
        }

    attention = outputs["query_cgp_temporal_attention"]
    basis_weights = outputs.get("query_cgp_basis_weights", None)
    video_mask = outputs["query_cgp_video_mask"].bool()
    binding_terms = []
    matched_routes = []
    eps = torch.finfo(attention.dtype).eps

    if indices is None:
        if matcher is None:
            zero = attention.sum() * 0.0
            return {"loss_query_cgp_bind": zero, "loss_query_cgp_route": zero}
        out_no_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}
        indices = matcher(out_no_aux, targets)

    for batch_index, (src_indices, target_indices) in enumerate(indices):
        if src_indices.numel() == 0:
            continue
        valid_length = int(video_mask[batch_index].sum().item())
        if valid_length <= 0:
            continue

        device = attention.device
        src_indices = src_indices.to(device)
        target_indices = target_indices.to(device)
        matched_attention = attention[batch_index, src_indices, :valid_length]
        target_spans = targets["span_labels"][batch_index]["spans"][target_indices]

        if span_loss_type == "l1":
            target_xx = span_cxw_to_xx(target_spans).clamp(0.0, 1.0)
            clip_starts = torch.arange(
                valid_length, device=device, dtype=attention.dtype
            ) / float(valid_length)
            clip_ends = clip_starts + 1.0 / float(valid_length)
            overlap = (
                (clip_starts.unsqueeze(0) < target_xx[:, 1:])
                & (clip_ends.unsqueeze(0) > target_xx[:, :1])
            )
            empty_overlap = ~overlap.any(dim=1)
            if bool(empty_overlap.any()):
                clip_centers = 0.5 * (clip_starts + clip_ends)
                nearest = (
                    clip_centers.unsqueeze(0) - target_xx[:, :1]
                ).abs().argmin(dim=1)
                overlap[empty_overlap] = False
                overlap[empty_overlap, nearest[empty_overlap]] = True
        else:
            clip_indices = torch.arange(valid_length, device=device).unsqueeze(0)
            overlap = (
                (clip_indices >= target_spans[:, :1])
                & (clip_indices <= target_spans[:, 1:])
            )

        target_mass = (matched_attention * overlap.to(attention.dtype)).sum(dim=1)
        binding_terms.append(-target_mass.clamp_min(eps).log())
        if basis_weights is not None:
            matched_routes.append(basis_weights[batch_index, src_indices])

    if binding_terms:
        binding_loss = torch.cat(binding_terms).mean()
        if basis_weights is not None and matched_routes:
            routes = torch.cat(matched_routes, dim=0)
            route_eps = torch.finfo(routes.dtype).eps
            conditional_entropy = -(
                routes * routes.clamp_min(route_eps).log()
            ).sum(dim=-1).mean()
            marginal = routes.mean(dim=0)
            marginal_entropy = -(
                marginal * marginal.clamp_min(route_eps).log()
            ).sum()
            route_loss = conditional_entropy - marginal_entropy
        else:
            route_loss = binding_loss * 0.0
    else:
        binding_loss = attention.sum() * 0.0
        route_loss = binding_loss * 0.0

    return {
        "loss_query_cgp_bind": binding_loss,
        "loss_query_cgp_route": route_loss,
    }
