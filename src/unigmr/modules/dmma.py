"""Stage-1 Diversified Multi-Moment Adapter (DMMA).

Implements the anchor-then-differentiate pre-layer decoder adapter inserted
after DETR Decoder Layer 1 (H^(1) -> H_tilde^(1)), unifying full DMMA and all
2^3 component ablations in a single module:
  1. Shared cross-modal probing kernel F(h_k; M_L, s)          [Eq. (1)]
  2. DQR (Dominant-Query Regularization, mask bit 'C', train-only after warmup) [Eq. (3)]
  3. RTR (Query-Aware Temporal Re-binding + L_bind, mask bit 'A')               [Eq. (2)]
  4. GSD (Gradient-Isolated Slot Differentiation, mask bit 'B')                 [Eq. (4)]

Attribute names and tensor initialization order match all released checkpoints
for exact state_dict and RNG parity (zero missing/unexpected keys).
"""
from __future__ import annotations

from contextlib import nullcontext
import math
from typing import Iterable, NamedTuple, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

VALID_MASKS: tuple[str, ...] = ("none", "A", "B", "C", "AB", "AC", "BC", "ABC")

_TOKEN_TO_BIT: dict[str, str] = {
    "A": "A",
    "RTR": "A",
    "B": "B",
    "GSD": "B",
    "C": "C",
    "DQR": "C",
}

MASK_TO_PAPER_NAME: dict[str, str] = {
    "none": "Baseline",
    "A": "RTR",
    "B": "GSD",
    "C": "DQR",
    "AB": "RTR+GSD",
    "AC": "RTR+DQR",
    "BC": "DQR+GSD",
    "ABC": "Full DMMA",
}


def normalize_active_modules(spec: str | Iterable[str] | None) -> str:
    """Normalize a DMMA component specification to canonical mask in ``VALID_MASKS``.

    Accepts canonical masks (``"none"``, ``"A"``, ``"AB"``, ``"AC"``, ``"BC"``, ``"ABC"``),
    paper names (``"RTR"``, ``"DQR"``, ``"GSD"``, ``"RTR+DQR"``, ``"RTR+GSD"``,
    ``"DQR+GSD"``, ``"RTR+DQR+GSD"``, ``"Full DMMA"``, ``"Baseline"``), or an
    iterable of component names.
    """
    if spec is None:
        return "ABC"
    if isinstance(spec, str):
        raw = spec.strip()
        if not raw or raw.lower() in ("none", "baseline", "noop", "no-op", "empty"):
            return "none"
        if raw.lower() in ("full", "full dmma", "dmma", "all"):
            return "ABC"
        upper = raw.upper()
        if upper in ("A", "B", "C", "AB", "AC", "BC", "ABC"):
            return upper
        # Check delimited paper names like "RTR+DQR", "RTR,GSD", "DQR + GSD"
        tokens = [t.strip() for t in upper.replace(",", "+").replace(" ", "+").split("+") if t.strip()]
        if all(t in _TOKEN_TO_BIT for t in tokens):
            bits = {_TOKEN_TO_BIT[t] for t in tokens}
        elif set(upper) <= {"A", "B", "C"}:
            bits = set(upper)
        else:
            raise ValueError(f"Invalid DMMA active_modules specification: {spec!r}")
    else:
        bits = set()
        for item in spec:
            token = str(item).strip().upper()
            if token not in _TOKEN_TO_BIT:
                raise ValueError(f"Unknown DMMA component {item!r}; expected RTR/DQR/GSD or A/B/C")
            bits.add(_TOKEN_TO_BIT[token])

    if not bits:
        return "none"
    return "".join(b for b in ("A", "B", "C") if b in bits)


class DMMAOutput(NamedTuple):
    """Outputs and diagnostics from a DMMA forward pass.

    All tensors follow batch-first format ``[batch, num_queries, ...]`` except
    ``adapted_state`` which matches decoder layout ``[num_queries, batch, hidden_dim]``.
    """

    adapted_state: Tensor
    temporal_logits: Tensor
    temporal_attention: Tensor
    temporal_context: Tensor
    residual_update: Optional[Tensor]
    basis_weights: Optional[Tensor] = None
    actual_refresh_count: int = 0
    opportunity_count: int = 0


# Backwards-compatible alias
InterLayerBindOutput = DMMAOutput


class DMMA(nn.Module):
    """Diversified Multi-Moment Adapter (DQR -> RTR -> GSD over shared probing F)."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_queries: int = 10,
        beta: float = 0.05,
        enable_residual: bool = True,
        use_innovation: bool = True,
        lambda_nov: float = 0.2,
        refresh_mode: str = "dominance",  # "none", "dominance", "uniform"
        p_max: float = 0.25,
        alpha: float = 0.25,
        warmup_epochs: int = 5,
        ema_decay: float = 0.95,
        frf_hidden_dim: Optional[int] = None,
        binding_loss_coef: float = 0.2,
        variant_name: str = "DMMA",
        active_modules: str | Iterable[str] = "ABC",
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_queries = int(num_queries)
        self.lambda_nov = float(lambda_nov)
        self.p_max = float(p_max)
        self.alpha = float(alpha)
        self.warmup_epochs = int(warmup_epochs)
        self.ema_decay = float(ema_decay)
        self.binding_loss_coef = float(binding_loss_coef)
        self.variant_name = str(variant_name)

        if frf_hidden_dim is None:
            frf_hidden_dim = 2 * self.hidden_dim
        self.frf_hidden_dim = int(frf_hidden_dim)

        requested_refresh_mode = str(refresh_mode).lower()
        if requested_refresh_mode not in ("none", "dominance", "uniform"):
            raise ValueError(f"Unknown refresh_mode: {refresh_mode!r}")

        # Always construct all parameter tensors in deterministic canonical order
        # so paired-seed 2^3 ablations and released checkpoints align 1-to-1.
        self.register_buffer("beta", torch.tensor(float(beta)))

        # Shared cross-modal probing kernel F(h_k; M_L, s)
        self.decoder_norm = nn.LayerNorm(self.hidden_dim)
        self.candidate_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.semantic_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.memory_norm = nn.LayerNorm(self.hidden_dim)
        self.memory_key_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.memory_value_projection = nn.Linear(self.hidden_dim, self.hidden_dim)

        # RTR (bit A): scaled residual MLP [3d -> frf_hidden_dim -> d] + LayerNorm
        self.residual_fc = nn.Linear(3 * self.hidden_dim, self.frf_hidden_dim)
        self.residual_out = nn.Linear(self.frf_hidden_dim, self.hidden_dim)
        self.residual_norm = nn.LayerNorm(self.hidden_dim)

        # GSD (bit B): stop-grad mean-centered novelty projection W_nov
        self.innovation_projection = nn.Linear(self.hidden_dim, self.hidden_dim)

        # DQR (bit C): dominance-aware soft refresh anchor projection W_rf
        self.refresh_fc = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
        self.refresh_norm = nn.LayerNorm(self.hidden_dim)

        # Training-time dominance EMA and refresh counters (never updated in eval)
        self.register_buffer(
            "top1_ema",
            torch.full((self.num_queries,), 1.0 / self.num_queries, dtype=torch.float32),
        )
        self.register_buffer("current_epoch", torch.tensor(0, dtype=torch.long))
        self.register_buffer("actual_refresh_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("opportunity_count", torch.tensor(0, dtype=torch.long))

        # Runtime storage for diagnostics & L_bind extraction
        self.last_output: Optional[DMMAOutput] = None

        # Normalize active component mask (A=RTR, B=GSD, C=DQR)
        self.active_modules: str = normalize_active_modules(active_modules)
        active = set() if self.active_modules == "none" else set(self.active_modules)
        self.enable_residual: bool = ("A" in active) and bool(enable_residual)
        self.use_innovation: bool = ("B" in active) and bool(use_innovation)
        if "C" in active:
            self.refresh_mode: str = (
                requested_refresh_mode if requested_refresh_mode in ("dominance", "uniform") else "dominance"
            )
        else:
            self.refresh_mode = "none"

        # Freeze unused paths while keeping state_dict layout identical across masks.
        for name, parameter in self.named_parameters():
            enabled = bool(active)
            if name.startswith("residual_"):
                enabled = self.enable_residual
            elif name.startswith("innovation_"):
                enabled = self.use_innovation
            elif name.startswith("refresh_"):
                enabled = self.refresh_mode in ("dominance", "uniform")
            parameter.requires_grad_(enabled)

    @property
    def paper_name(self) -> str:
        """Human-readable paper ablation label (e.g., ``'RTR+DQR'``, ``'Full DMMA'``)."""
        return MASK_TO_PAPER_NAME[self.active_modules]

    def clear_diagnostics(self) -> None:
        self.last_output = None

    def update_top1_ema(self, top1_slots: Optional[Tensor], epoch: int) -> None:
        """Update positive-query top-1 win-rate EMA (training only, never val/test)."""
        if self.refresh_mode not in ("dominance", "uniform"):
            return
        self.current_epoch.fill_(int(epoch))
        if top1_slots is None or top1_slots.numel() == 0:
            return
        with torch.no_grad():
            slots = top1_slots.detach().reshape(-1).long() % self.num_queries
            counts = torch.bincount(slots, minlength=self.num_queries).float()
            total = counts.sum()
            if total > 0:
                dist = counts / total
                decay = self.ema_decay
                self.top1_ema.mul_(decay).add_(dist.to(self.top1_ema.device) * (1.0 - decay))
                self.top1_ema.div_(self.top1_ema.sum().clamp_min(1e-6))

    @staticmethod
    def _masked_temporal_softmax(logits: Tensor, padding_mask: Tensor) -> Tensor:
        """Softmax over valid video frames, returning zeros for all-padding rows."""
        valid = ~padding_mask.bool()
        masked_logits = logits.masked_fill(~valid.unsqueeze(1), torch.finfo(logits.dtype).min)
        attention = torch.softmax(masked_logits, dim=-1)
        attention = attention * valid.unsqueeze(1).to(attention.dtype)
        denominator = attention.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(attention.dtype).eps)
        return attention / denominator

    def _probe(
        self,
        slots: Tensor,
        q_sem: Tensor,
        temporal_key: Tensor,
        video_value: Tensor,
        video_padding_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Shared cross-modal probing kernel F(h_k; M_L, s) [Eq. (1)]."""
        cand_norm = self.decoder_norm(slots)
        temporal_query = self.candidate_projection(cand_norm) + q_sem
        temporal_logits = torch.einsum("bmd,btd->bmt", temporal_query, temporal_key) / math.sqrt(self.hidden_dim)
        temporal_attention = self._masked_temporal_softmax(temporal_logits, video_padding_mask)
        temporal_context = torch.einsum("bmt,btd->bmd", temporal_attention, video_value)
        return temporal_logits, temporal_attention, temporal_context

    def forward(
        self,
        decoder_state: Tensor,
        memory: Tensor,
        memory_key_padding_mask: Tensor,
        query_semantic: Tensor,
        video_length: int,
    ) -> Tensor:
        """Apply DMMA after Decoder Layer 1.

        Args:
            decoder_state: ``[num_queries, batch, hidden_dim]``
            memory: ``[source_length, batch, hidden_dim]``
            memory_key_padding_mask: ``[batch, source_length]`` (True = padding)
            query_semantic: ``[batch, hidden_dim]`` pooled text vector ``s``
            video_length: number of leading video tokens ``N_v`` in ``memory``
        Returns:
            adapted_state: ``[num_queries, batch, hidden_dim]``
        """
        if self.active_modules == "none":
            self.last_output = None
            return decoder_state

        num_queries, batch_size, _ = decoder_state.shape
        candidate = decoder_state.transpose(0, 1)  # [B, K, d]
        video_memory = memory[:video_length].transpose(0, 1)  # [B, N_v, d]
        video_padding_mask = memory_key_padding_mask[:, :video_length].bool()

        # Precompute shared text/video projections for F
        q_sem = self.semantic_projection(query_semantic).unsqueeze(1)  # [B, 1, d]
        temporal_key = self.memory_key_projection(self.memory_norm(video_memory))  # [B, N_v, d]
        video_value = self.memory_value_projection(video_memory)  # [B, N_v, d]

        temporal_logits, temporal_attention, temporal_context = self._probe(
            candidate, q_sem, temporal_key, video_value, video_padding_mask
        )

        sem_expand = query_semantic.unsqueeze(1).expand(-1, num_queries, -1)
        beta_val = self.beta.to(candidate.dtype)

        # Step 1: DQR (mask C) — Dominant-Query Regularization (train-only after warmup)
        h_c = candidate
        refresh_count = 0
        opportunity = 0
        if (
            self.training
            and self.refresh_mode in ("dominance", "uniform")
            and self.current_epoch.item() >= self.warmup_epochs
        ):
            excess = torch.clamp(self.top1_ema - 1.0 / self.num_queries, min=0.0)
            max_excess = excess.max()
            if max_excess > 1e-6:
                if self.refresh_mode == "dominance":
                    p_i = self.p_max * excess / (max_excess + 1e-7)
                else:
                    p_val = (self.p_max * excess / (max_excess + 1e-7)).mean()
                    p_i = torch.full_like(self.top1_ema, float(p_val))
            else:
                p_i = torch.zeros_like(self.top1_ema)

            p_expand = p_i.unsqueeze(0).expand(batch_size, -1)
            z = torch.bernoulli(p_expand)  # [B, K]
            refresh_count = int(z.sum().item())
            opportunity = int(z.numel())
            self.actual_refresh_count.add_(refresh_count)
            self.opportunity_count.add_(opportunity)

            if refresh_count > 0:
                cat_cs = torch.cat([temporal_context, sem_expand], dim=-1)
                refreshed_state = self.refresh_norm(self.refresh_fc(cat_cs))
                z_expand = z.unsqueeze(-1)
                h_c = (1.0 - self.alpha * z_expand) * candidate + (self.alpha * z_expand) * refreshed_state

        # Step 2: RTR (mask A) — Query-Aware Temporal Re-binding & Foreground Anchoring
        if refresh_count > 0:
            temporal_logits_c, temporal_attention_c, temporal_context_c = self._probe(
                h_c, q_sem, temporal_key, video_value, video_padding_mask
            )
        else:
            temporal_logits_c = temporal_logits
            temporal_attention_c = temporal_attention
            temporal_context_c = temporal_context

        r_a = None
        h_a = h_c
        if self.enable_residual:
            res_in = torch.cat([h_c, temporal_context_c, sem_expand], dim=-1)
            r_a = self.residual_norm(self.residual_out(F.gelu(self.residual_fc(res_in))))
            h_a = h_c + beta_val * r_a

        # Step 3: GSD (mask B) — Gradient-Isolated Slot Differentiation
        adapted_candidate = h_a
        if self.use_innovation:
            _, _, temporal_context_a = self._probe(
                h_a, q_sem, temporal_key, video_value, video_padding_mask
            )
            c_bar_a = temporal_context_a.mean(dim=1, keepdim=True).detach()
            n_a = self.innovation_projection(temporal_context_a - c_bar_a)
            adapted_candidate = h_a + beta_val * (self.lambda_nov * n_a)

        adapted_state = adapted_candidate.transpose(0, 1)  # [K, B, d]

        # Only expose probing attention for L_bind when RTR (mask A) is active.
        self.last_output = (
            DMMAOutput(
                adapted_state=adapted_state,
                temporal_logits=temporal_logits_c,
                temporal_attention=temporal_attention_c,
                temporal_context=temporal_context_c,
                residual_update=r_a,
                basis_weights=None,
                actual_refresh_count=refresh_count,
                opportunity_count=opportunity,
            )
            if self.enable_residual
            else None
        )
        return adapted_state


class ZeroInitMLPShell(nn.Module):
    """Capacity-matched (+0.99M) zero-initialized slot-wise residual MLP control (Table 2(b)/S2)."""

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
        decoder_state: Tensor,
        memory: Optional[Tensor] = None,
        memory_key_padding_mask: Optional[Tensor] = None,
        query_semantic: Optional[Tensor] = None,
        video_length: Optional[int] = None,
    ) -> Tensor:
        self.last_output = None
        return decoder_state + self.fc2(self.act(self.fc1(self.norm(decoder_state))))


# Backwards-compatible class alias
InterLayerBind = DMMA


def _opt_get(options, *names, default=None):
    for name in names:
        if hasattr(options, name):
            val = getattr(options, name)
            if val is not None:
                return val
        if isinstance(options, dict) and name in options and options[name] is not None:
            return options[name]
    return default


def build_dmma(options, hidden_dim: int, num_queries: int) -> Optional[nn.Module]:
    """Build DMMA, capacity-matched MLP shell, or ``None`` for Baseline."""
    if options is None:
        return None

    adapter_type = _opt_get(options, "interlayer_adapter_type", default=None)
    if adapter_type in (None, "none"):
        if _opt_get(options, "use_query_cgp", default=False):
            raise ValueError("Legacy use_query_cgp is unsupported; use interlayer_adapter_type='dmma'")
        return None

    adapter_key = str(adapter_type).lower()
    if adapter_key in ("mlp_shell", "mlp_adapter"):
        mlp_dim = int(_opt_get(options, "mlp_shell_dim", default=1924))
        return ZeroInitMLPShell(hidden_dim=hidden_dim, mlp_dim=mlp_dim)

    if adapter_key not in ("dmma", "si_bind"):
        raise ValueError(f"Unsupported interlayer_adapter_type: {adapter_type!r}")

    active_raw = _opt_get(options, "dmma_active_modules", "abc_active_modules", default="ABC")
    active_modules = normalize_active_modules(active_raw)
    variant = str(_opt_get(options, "interlayer_variant", default="DMMA"))

    # Fork RNG for no-op mask 'none' so backbone parameter initialization matches Baseline exactly.
    init_rng = torch.random.fork_rng(devices=[]) if active_modules == "none" else nullcontext()
    with init_rng:
        return DMMA(
            hidden_dim=hidden_dim,
            num_queries=num_queries,
            beta=float(_opt_get(options, "dmma_beta", "si_bind_beta", default=0.05)),
            enable_residual=bool(_opt_get(options, "dmma_enable_residual", "si_bind_enable_residual", default=True)),
            use_innovation=bool(_opt_get(options, "dmma_innovation", "si_bind_innovation", default=True)),
            lambda_nov=float(_opt_get(options, "dmma_lambda_nov", "si_bind_lambda_nov", default=0.2)),
            refresh_mode=str(_opt_get(options, "dmma_refresh_mode", "si_bind_refresh_mode", default="dominance")),
            p_max=float(_opt_get(options, "dmma_p_max", "si_bind_p_max", default=0.25)),
            alpha=float(_opt_get(options, "dmma_alpha", "si_bind_alpha", default=0.25)),
            warmup_epochs=int(_opt_get(options, "dmma_warmup", "si_bind_warmup", default=5)),
            ema_decay=float(_opt_get(options, "dmma_ema_decay", "si_bind_ema_decay", default=0.95)),
            frf_hidden_dim=int(_opt_get(options, "dmma_frf_hidden_dim", "si_bind_frf_hidden_dim", default=2 * hidden_dim)),
            binding_loss_coef=float(_opt_get(options, "dmma_loss_coef", "si_bind_loss_coef", default=0.2)),
            variant_name=variant,
            active_modules=active_modules,
        )


# Backwards-compatible factory alias imported by vendored DETR backbones
build_interlayer_adapter = build_dmma
