"""Stage-2 Decoupled Global Event Query (GEQ) head [Eq. (5)].

Progressively reads text tokens ``T`` via ``ER_0`` and hierarchical frozen
multimodal encoder memories ``{M_1, ..., M_{L_enc}}`` via ``ER_1..ER_{L_enc}``
to predict global event presence ``p_geq = sigma(MLP(e_{L_enc}))`` without
perturbing Stage-1 localization weights.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class EvidenceRead(nn.Module):
    """Single cross-attention + FFN evidence-reading block (8 heads, FFN 2d, ReLU, dropout 0.1)."""

    def __init__(self, width: int = 256, n_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(width, n_heads, dropout=dropout, batch_first=True)
        self.feedforward = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
        )
        self.norm_attention = nn.LayerNorm(width)
        self.norm_feedforward = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, state: Tensor, memory: Tensor, valid: Tensor | None = None) -> tuple[Tensor, Tensor]:
        key_padding_mask = ~valid.bool() if valid is not None else None
        evidence, attention = self.attention(
            state,
            memory,
            memory,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        state = self.norm_attention(state + self.dropout(evidence))
        state = self.norm_feedforward(state + self.dropout(self.feedforward(state)))
        attn_out = attention.mean(dim=1).squeeze(1) if attention.ndim == 4 else attention.mean(dim=1)
        return state, attn_out


class GlobalEventQueryHead(nn.Module):
    """Trainable global query ``q_geq`` + progressive evidence-reading blocks."""

    def __init__(self, depth: int, width: int = 256, n_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.token = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.text_read = EvidenceRead(width, n_heads=n_heads, dropout=dropout)
        self.video_reads = nn.ModuleList([EvidenceRead(width, n_heads=n_heads, dropout=dropout) for _ in range(depth)])
        self.global_head = nn.Linear(width, 1)

    def forward(
        self,
        text: Tensor,
        text_valid: Tensor,
        video: list[Tensor],
        video_valid: Tensor,
    ) -> Tensor:
        state, _ = self.text_read(self.token.expand(text.shape[0], -1, -1), text, text_valid)
        if len(video) != len(self.video_reads):
            raise RuntimeError(f"Expected {len(self.video_reads)} encoder memory levels, got {len(video)}")
        for reader, memory in zip(self.video_reads, video):
            state, _ = reader(state, memory, video_valid)
        return self.global_head(state[:, 0]).squeeze(-1)


class GEQFull(nn.Module):
    """Wraps a Stage-1 DETR backbone with non-invasive forward hooks for Stage-2 GEQ."""

    def __init__(self, base: nn.Module, spec, freeze_base: bool = False) -> None:
        super().__init__()
        from ..backbones.registry import encoder_layers, encoder_root

        self.base = base.requires_grad_(False) if freeze_base else base
        self.spec = spec
        self.freeze_base = bool(freeze_base)
        root = encoder_root(base, spec.name)
        layers = encoder_layers(base, spec.name)
        self.geq = GlobalEventQueryHead(len(layers))
        self.context: dict | None = None
        self.video_length: int = 0
        self._closed: bool = False
        self.handles = [root.input_txt_proj.register_forward_hook(self.capture_text)]
        self.handles.extend(layer.register_forward_hook(self.capture_video) for layer in layers)

    def __enter__(self) -> "GEQFull":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def capture_text(self, module, args, output) -> None:
        if self.context is not None and "text" not in self.context:
            self.context["text"] = output

    def capture_video(self, module, args, output) -> None:
        if self.context is not None:
            start = self.spec.encoder_offset
            self.context["video"].append(output.transpose(0, 1)[:, start : start + self.video_length])

    def forward(self, **inputs) -> dict:
        if self._closed or not self.handles:
            raise RuntimeError("Cannot run forward() on a closed GEQFull wrapper; forward hooks were removed.")
        if self.context is not None:
            raise RuntimeError("Reentrant GEQFull forward")
        self.video_length = int(inputs["src_vid_mask"].shape[1])
        context: dict = {"video": []}
        self.context = context
        try:
            if self.freeze_base:
                with torch.no_grad():
                    native = self.base(**inputs)
            else:
                native = self.base(**inputs)
        finally:
            self.context = None

        if "text" not in context:
            raise RuntimeError("GEQFull failed to capture projected text features from encoder root.")

        depth = len(self.geq.video_reads)
        passes = self.spec.encoder_passes + int(
            bool(self.spec.extra_encoder_input) and self.spec.extra_encoder_input in inputs
        )
        if len(context["video"]) != depth * passes:
            raise RuntimeError(f"Unexpected encoder passes: {len(context['video'])} vs expected {depth * passes}")
        video = context["video"][:depth]
        if any(x.shape[:2] != inputs["src_vid_mask"].shape for x in video):
            raise RuntimeError("Incorrect encoder evidence dimensions")

        text_feat = context["text"].detach() if self.freeze_base else context["text"]
        video_feats = [v.detach() for v in video] if self.freeze_base else video
        logit = self.geq(text_feat, inputs["src_txt_mask"], video_feats, inputs["src_vid_mask"])
        return {
            **native,
            "native_output": native,
            "geq_logit": logit,
            "pred_exist_logits": logit,
            "pred_exist_logit": logit,
        }

    def close(self) -> None:
        """Idempotently remove all registered forward hooks from ``self.base``."""
        for handle in list(self.handles):
            handle.remove()
        self.handles.clear()
        self._closed = True

    def __del__(self) -> None:
        try:
            if hasattr(self, "handles") and self.handles:
                self.close()
        except Exception:
            pass
