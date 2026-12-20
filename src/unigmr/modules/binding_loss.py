"""Matched foreground temporal-attention binding loss L_bind [Eq. (2)]."""
from __future__ import annotations

import torch
from torch import Tensor


def span_cxw_to_xx(cxw: Tensor) -> Tensor:
    """Convert normalized ``(center, width)`` spans to ``(start, end)`` intervals."""
    cx, w = cxw.unbind(-1)
    return torch.stack([cx - 0.5 * w, cx + 0.5 * w], dim=-1)


def compute_binding_loss(
    outputs: dict,
    targets: dict,
    matcher=None,
    indices=None,
    span_loss_type: str = "l1",
) -> dict[str, Tensor]:
    """Compute foreground binding loss ``L_bind`` over Hungarian-matched slots.

    For each matched positive slot ``k_hat`` with ground-truth interval
    ``[t_s, t_e]``, penalizes ``-log(sum_{t in [t_s, t_e]} a_{k_hat, t} + eps)``.
    Returns zero when no matched positive spans exist in the batch.
    """
    required = {
        "query_cgp_temporal_attention",
        "query_cgp_video_mask",
    }
    if targets is None or "span_labels" not in targets or not required.issubset(outputs):
        ref = outputs.get("pred_logits")
        if ref is None:
            ref = outputs.get("query_cgp_temporal_attention")
        zero = (ref.sum() * 0.0) if torch.is_tensor(ref) else torch.tensor(0.0)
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
        if matcher is None or not any(len(item["spans"]) for item in targets["span_labels"]):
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
            clip_starts = torch.arange(valid_length, device=device, dtype=attention.dtype) / float(valid_length)
            clip_ends = clip_starts + 1.0 / float(valid_length)
            overlap = (clip_starts.unsqueeze(0) < target_xx[:, 1:]) & (clip_ends.unsqueeze(0) > target_xx[:, :1])
            empty_overlap = ~overlap.any(dim=1)
            if bool(empty_overlap.any()):
                clip_centers = 0.5 * (clip_starts + clip_ends)
                nearest = (clip_centers.unsqueeze(0) - target_xx[:, :1]).abs().argmin(dim=1)
                overlap[empty_overlap] = False
                overlap[empty_overlap, nearest[empty_overlap]] = True
        else:
            clip_indices = torch.arange(valid_length, device=device).unsqueeze(0)
            overlap = (clip_indices >= target_spans[:, :1]) & (clip_indices <= target_spans[:, 1:])

        target_mass = (matched_attention * overlap.to(attention.dtype)).sum(dim=1)
        binding_terms.append(-target_mass.clamp_min(eps).log())
        if basis_weights is not None:
            matched_routes.append(basis_weights[batch_index, src_indices])

    if binding_terms:
        binding_loss = torch.cat(binding_terms).mean()
        if basis_weights is not None and matched_routes:
            routes = torch.cat(matched_routes, dim=0)
            route_eps = torch.finfo(routes.dtype).eps
            conditional_entropy = -(routes * routes.clamp_min(route_eps).log()).sum(dim=-1).mean()
            marginal = routes.mean(dim=0)
            marginal_entropy = -(marginal * marginal.clamp_min(route_eps).log()).sum()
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
