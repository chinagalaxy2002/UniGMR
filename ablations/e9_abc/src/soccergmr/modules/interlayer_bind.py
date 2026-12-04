"""SI-Bind E9: serial controlled refresh, temporal re-binding, context innovation.

Isolated factorial experiment: inactive operators are bypassed explicitly.
All parameter tensors are initialized in the release order for paired seeds.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import NamedTuple, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class InterLayerBindOutput(NamedTuple):
    """Outputs and diagnostics from an InterLayerBind forward pass.

    All tensors follow batch-first format [batch, num_queries, ...] except
    adapted_state which matches decoder input layout [num_queries, batch, hidden_dim].
    """
    adapted_state: Tensor
    temporal_logits: Tensor
    temporal_attention: Tensor
    temporal_context: Tensor
    residual_update: Optional[Tensor]
    basis_weights: Optional[Tensor] = None
    actual_refresh_count: int = 0
    opportunity_count: int = 0


class InterLayerBind(nn.Module):
    """Lightweight Interlayer Binding Module with Slot-Private Innovation & Dominance Refresh."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_queries: int = 10,
        beta: float = 0.05,
        enable_residual: bool = True,
        use_innovation: bool = False,
        lambda_nov: float = 0.2,
        refresh_mode: str = "none",  # "none", "dominance", "uniform"
        p_max: float = 0.25,
        alpha: float = 0.25,
        warmup_epochs: int = 5,
        ema_decay: float = 0.95,
        frf_hidden_dim: Optional[int] = None,
        binding_loss_coef: float = 0.2,
        variant_name: str = "E9",
        active_modules: str = "ABC",
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_queries = int(num_queries)
        self.enable_residual = bool(enable_residual)
        self.use_innovation = bool(use_innovation)
        self.lambda_nov = float(lambda_nov)
        self.refresh_mode = str(refresh_mode).lower()
        self.p_max = float(p_max)
        self.alpha = float(alpha)
        self.warmup_epochs = int(warmup_epochs)
        self.ema_decay = float(ema_decay)
        self.binding_loss_coef = float(binding_loss_coef)
        self.variant_name = str(variant_name).upper()

        if self.variant_name != "E9":
            raise ValueError("Only SI-Bind E9 is supported")
        self.refresh_mode = "dominance"
        self.enable_residual = True
        self.use_innovation = True

        if frf_hidden_dim is None:
            frf_hidden_dim = 2 * hidden_dim
        self.frf_hidden_dim = int(frf_hidden_dim)

        if self.refresh_mode not in ("none", "dominance", "uniform"):
            raise ValueError(f"Unknown refresh_mode: {refresh_mode}")

        # Beta as a buffer for visibility
        self.register_buffer("beta", torch.tensor(float(beta)))

        # Temporal binding components (A)
        self.decoder_norm = nn.LayerNorm(self.hidden_dim)
        self.candidate_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.semantic_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.memory_norm = nn.LayerNorm(self.hidden_dim)
        self.memory_key_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.memory_value_projection = nn.Linear(self.hidden_dim, self.hidden_dim)

        # Lightweight residual mapping (Wr: [3d -> frf_dim], Wo: [frf_dim -> d])
        if self.enable_residual:
            self.residual_fc = nn.Linear(3 * self.hidden_dim, self.frf_hidden_dim)
            self.residual_out = nn.Linear(self.frf_hidden_dim, self.hidden_dim)
            self.residual_norm = nn.LayerNorm(self.hidden_dim)

        # Slot-Private Innovation (B)
        if self.use_innovation:
            self.innovation_projection = nn.Linear(self.hidden_dim, self.hidden_dim)

        # Dominance-Aware Refresh components (C)
        if self.refresh_mode in ("dominance", "uniform"):
            self.refresh_fc = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
            self.refresh_norm = nn.LayerNorm(self.hidden_dim)

        # Registered buffers for training-time statistics & EMA
        self.register_buffer("top1_ema", torch.full((self.num_queries,), 1.0 / self.num_queries, dtype=torch.float32))
        self.register_buffer("current_epoch", torch.tensor(0, dtype=torch.long))
        self.register_buffer("actual_refresh_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("opportunity_count", torch.tensor(0, dtype=torch.long))

        # Runtime storage for diagnostics
        self.last_output: Optional[InterLayerBindOutput] = None

        if active_modules not in ("none", "A", "B", "C", "AB", "AC", "BC", "ABC"):
            raise ValueError(f"Invalid ABC mask: {active_modules}")
        self.active_modules = active_modules
        active = set() if active_modules == "none" else set(active_modules)
        self.enable_residual = "A" in active
        self.use_innovation = "B" in active
        self.refresh_mode = "dominance" if "C" in active else "none"
        # Keep tensor layout/RNG identical across masks, but freeze unused paths.
        for name, parameter in self.named_parameters():
            enabled = bool(active)
            if name.startswith(("residual_",)):
                enabled = "A" in active
            elif name.startswith("innovation_"):
                enabled = "B" in active
            elif name.startswith("refresh_"):
                enabled = "C" in active
            parameter.requires_grad_(enabled)

    def clear_diagnostics(self) -> None:
        self.last_output = None

    def update_top1_ema(self, top1_slots: Optional[Tensor], epoch: int) -> None:
        """Updates slot dominance EMA using positive training samples only.
        
        Must NOT be called during validation or testing.
        """
        if self.refresh_mode not in ("dominance", "uniform"):
            return
        self.current_epoch.fill_(epoch)
        if top1_slots is None or top1_slots.numel() == 0:
            return

        with torch.no_grad():
            counts = torch.bincount(top1_slots.detach().view(-1), minlength=self.num_queries).float()
            total = counts.sum()
            if total > 0:
                dist = counts / total
                # EMA update
                decay = self.ema_decay
                self.top1_ema.mul_(decay).add_(dist.to(self.top1_ema.device) * (1.0 - decay))
                self.top1_ema.div_(self.top1_ema.sum().clamp_min(1e-6))

    @staticmethod
    def _masked_temporal_softmax(logits: Tensor, padding_mask: Tensor) -> Tensor:
        """Softmax over valid frames, returning zeros for an all-padding row."""
        valid = ~padding_mask.bool()
        masked_logits = logits.masked_fill(~valid.unsqueeze(1), torch.finfo(logits.dtype).min)
        attention = torch.softmax(masked_logits, dim=-1)
        attention = attention * valid.unsqueeze(1).to(attention.dtype)
        denominator = attention.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(attention.dtype).eps)
        return attention / denominator

    def forward(
        self,
        decoder_state: Tensor,
        memory: Tensor,
        memory_key_padding_mask: Tensor,
        query_semantic: Tensor,
        video_length: int,
    ) -> Tensor:
        """Performs interlayer binding forward pass.

        Args:
            decoder_state: [num_queries, batch, hidden_dim]
            memory: [source_length, batch, hidden_dim]
            memory_key_padding_mask: [batch, source_length] (True = padding)
            query_semantic: [batch, hidden_dim]
            video_length: int number of video frames
        Returns:
            adapted_state: [num_queries, batch, hidden_dim]
        """
        if self.active_modules == "none":
            self.last_output = None
            return decoder_state
        num_queries, batch_size, d = decoder_state.shape
        candidate = decoder_state.transpose(0, 1)  # [B, K, d]
        video_memory = memory[:video_length].transpose(0, 1)  # [B, T, d]
        video_padding_mask = memory_key_padding_mask[:, :video_length].bool()

        # 1. Temporal attention (A)
        # q_i = Wq LN(h_i) + Ws s
        cand_norm = self.decoder_norm(candidate)
        q_cand = self.candidate_projection(cand_norm)  # [B, K, d]
        q_sem = self.semantic_projection(query_semantic).unsqueeze(1)  # [B, 1, d]
        temporal_query = q_cand + q_sem  # [B, K, d]

        # k_t = Wk LN(v_t)
        v_norm = self.memory_norm(video_memory)
        temporal_key = self.memory_key_projection(v_norm)  # [B, T, d]

        # a_it = masked_softmax(<q_i, k_t> / sqrt(d))
        temporal_logits = torch.einsum("bmd,btd->bmt", temporal_query, temporal_key) / math.sqrt(self.hidden_dim)
        temporal_attention = self._masked_temporal_softmax(temporal_logits, video_padding_mask)  # [B, K, T]

        # c_i = sum_t a_it Wv v_t
        video_value = self.memory_value_projection(video_memory)  # [B, T, d]
        temporal_context = torch.einsum("bmt,btd->bmd", temporal_attention, video_value)  # [B, K, d]

        # E9: Strict serial C -> A -> B (Refresh C -> Re-bound A -> Context Innovation B)
        sem_expand = query_semantic.unsqueeze(1).expand(-1, num_queries, -1)
        beta_val = self.beta.to(candidate.dtype)

        # Step 1: Mechanism C - Controlled Soft Refresh
        h_C = candidate
        refresh_count = 0
        opportunity = 0
        if self.training and self.refresh_mode in ("dominance", "uniform") and self.current_epoch.item() >= self.warmup_epochs:
            excess = torch.clamp(self.top1_ema - 1.0 / self.num_queries, min=0.0)
            max_excess = excess.max()
            if max_excess > 1e-6:
                if self.refresh_mode == "dominance":
                    p_i = self.p_max * excess / (max_excess + 1e-7)
                else:  # uniform control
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
                # Construct refresh candidate from c_0 and s
                cat_cs = torch.cat([temporal_context, sem_expand], dim=-1)
                refreshed_state = self.refresh_norm(self.refresh_fc(cat_cs))
                z_expand = z.unsqueeze(-1)  # [B, K, 1]
                h_C = (1.0 - self.alpha * z_expand) * candidate + (self.alpha * z_expand) * refreshed_state

        # Step 2: Mechanism A - Temporal Re-binding and Residual Update from S_C
        if refresh_count > 0:
            # S_C != S: recompute temporal attention and context c_C = T(S_C, V, s)
            cand_norm_C = self.decoder_norm(h_C)
            q_cand_C = self.candidate_projection(cand_norm_C)
            temporal_query_C = q_cand_C + q_sem
            temporal_logits_C = torch.einsum("bmd,btd->bmt", temporal_query_C, temporal_key) / math.sqrt(self.hidden_dim)
            temporal_attention_C = self._masked_temporal_softmax(temporal_logits_C, video_padding_mask)
            temporal_context_C = torch.einsum("bmt,btd->bmd", temporal_attention_C, video_value)
        else:
            # S_C == S: reuse c_0 and attention directly
            temporal_logits_C = temporal_logits
            temporal_attention_C = temporal_attention
            temporal_context_C = temporal_context

        # r_A = R([S_C ; c_C ; s])
        r_A = None
        h_A = h_C
        if self.enable_residual:
            res_in_A = torch.cat([h_C, temporal_context_C, sem_expand], dim=-1)
            r_A = self.residual_norm(self.residual_out(F.gelu(self.residual_fc(res_in_A))))
            h_A = h_C + beta_val * r_A

        # Step 3: Mechanism B - Context Innovation using updated slot state H_A
        # c_A = T(H_A, V, s)
        adapted_candidate = h_A
        if self.use_innovation:
            cand_norm_A = self.decoder_norm(h_A)
            q_cand_A = self.candidate_projection(cand_norm_A)
            temporal_query_A = q_cand_A + q_sem
            temporal_logits_A = torch.einsum("bmd,btd->bmt", temporal_query_A, temporal_key) / math.sqrt(self.hidden_dim)
            temporal_attention_A = self._masked_temporal_softmax(temporal_logits_A, video_padding_mask)
            temporal_context_A = torch.einsum("bmt,btd->bmd", temporal_attention_A, video_value)
            c_bar_A = temporal_context_A.mean(dim=1, keepdim=True).detach()
            n_A = self.innovation_projection(temporal_context_A - c_bar_A)
            adapted_candidate = h_A + beta_val * (self.lambda_nov * n_A)
        adapted_state = adapted_candidate.transpose(0, 1)  # [K, B, d]

        # A is a package: residual temporal binding + matched attention loss.
        # B/C may use the shared reader, without A's auxiliary supervision.
        self.last_output = InterLayerBindOutput(
            adapted_state=adapted_state,
            temporal_logits=temporal_logits_C,
            temporal_attention=temporal_attention_C,
            temporal_context=temporal_context_C,
            residual_update=r_A,
            basis_weights=None,
            actual_refresh_count=refresh_count,
            opportunity_count=opportunity,
        ) if self.enable_residual else None
        return adapted_state


def build_interlayer_adapter(options, hidden_dim: int, num_queries: int) -> Optional[nn.Module]:
    """Build the trained SI-Bind adapter, or no adapter for Baseline."""
    adapter_type = getattr(options, "interlayer_adapter_type", None)

    if adapter_type not in (None, "si_bind") or (adapter_type is None and getattr(options, "use_query_cgp", False)):
        raise ValueError("This release supports Baseline and SI-Bind E9 adapters only")

    if adapter_type == "si_bind":
        variant = str(getattr(options, "interlayer_variant", "E9")).upper()
        if variant != "E9":
            raise ValueError("Only the trained E9 variant is supported")
        enable_residual = True
        use_innovation = True
        refresh_mode = "dominance"
        binding_loss_coef = float(getattr(options, "si_bind_loss_coef", 0.2))

        # Allow explicit overrides from options if specified
        if hasattr(options, "si_bind_enable_residual"):
            enable_residual = bool(options.si_bind_enable_residual)
        if hasattr(options, "si_bind_innovation"):
            use_innovation = bool(options.si_bind_innovation)
        if hasattr(options, "si_bind_refresh_mode"):
            refresh_mode = str(options.si_bind_refresh_mode)

        active_modules = str(getattr(options, "abc_active_modules", "ABC"))
        init_rng = torch.random.fork_rng(devices=[]) if active_modules == "none" else nullcontext()
        with init_rng:
            return InterLayerBind(
                hidden_dim=hidden_dim,
                num_queries=num_queries,
                beta=float(getattr(options, "si_bind_beta", 0.05)),
                enable_residual=enable_residual,
                use_innovation=use_innovation,
                lambda_nov=float(getattr(options, "si_bind_lambda_nov", 0.2)),
                refresh_mode=refresh_mode,
                p_max=float(getattr(options, "si_bind_p_max", 0.25)),
                alpha=float(getattr(options, "si_bind_alpha", 0.25)),
                warmup_epochs=int(getattr(options, "si_bind_warmup", 5)),
                ema_decay=float(getattr(options, "si_bind_ema_decay", 0.95)),
                frf_hidden_dim=int(getattr(options, "si_bind_frf_hidden_dim", 2 * hidden_dim)),
                binding_loss_coef=binding_loss_coef,
                variant_name=variant,
                active_modules=active_modules,
            )

    return None
