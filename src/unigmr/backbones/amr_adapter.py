"""AMR two-stage (pretrain K=10 -> distill K=20) GMR & shared-DMMA adapter."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..config import Options
from ..modules.binding_loss import compute_binding_loss
from ..modules.dmma import build_interlayer_adapter
from .loss import select


class AMRAdapter(nn.Module):
    """Wraps native AMR with GMR Baseline Head and a single shared DMMA across pretrain/distill."""

    def __init__(self, native: nn.Module, dimension: int, options=None) -> None:
        super().__init__()
        self.native = native
        self.exist_head = nn.Sequential(
            nn.Linear(dimension, dimension),
            nn.ReLU(),
            nn.Linear(dimension, 1),
        )

        hidden_dim = int(getattr(native, "hidden_dim", dimension))
        num_queries = int(
            getattr(options, "num_queries", getattr(native, "num_queries", 10))
            if options is not None
            else getattr(native, "num_queries", 10)
        )
        self.query_cgp = (
            build_interlayer_adapter(options, hidden_dim=hidden_dim, num_queries=num_queries)
            if options is not None
            else None
        )
        self.native.transformer.decoder.interlayer_adapter = self.query_cgp

    def forward(self, **inputs) -> dict:
        src_vid = inputs.get("src_vid")
        src_txt = inputs.get("src_txt")
        src_txt_mask = inputs.get("src_txt_mask")
        src_vid_mask = inputs.get("src_vid_mask")

        if self.query_cgp is not None:
            self.query_cgp.clear_diagnostics()
            if src_txt is not None:
                txt_proj = self.native.input_txt_proj(src_txt)
                if src_txt_mask is not None:
                    semantic_mask = src_txt_mask.bool()
                    semantic_count = semantic_mask.sum(dim=1, keepdim=True).clamp_min(1)
                    query_semantic = (
                        txt_proj * semantic_mask.unsqueeze(-1).to(txt_proj.dtype)
                    ).sum(dim=1) / semantic_count.to(txt_proj.dtype)
                else:
                    query_semantic = txt_proj.mean(dim=1)
                self.native.transformer.decoder.interlayer_adapter_kwargs = {
                    "query_semantic": query_semantic,
                    "video_length": src_vid.shape[1],
                }

        # Collect probing attention from every decoder invocation (1 pass in pretrain K=10;
        # 2 passes concatenated to K=20 in distill).
        cgp_attns = []
        cgp_bases = []
        cgp_handle = None
        if self.query_cgp is not None:

            def _collect_cgp(_mod, _args, _out):
                last = getattr(self.query_cgp, "last_output", None)
                if last is not None and getattr(last, "temporal_attention", None) is not None:
                    cgp_attns.append(last.temporal_attention)
                    if getattr(last, "basis_weights", None) is not None:
                        cgp_bases.append(last.basis_weights)

            cgp_handle = self.query_cgp.register_forward_hook(_collect_cgp)

        try:
            out = self.native(**inputs)
        finally:
            if cgp_handle is not None:
                cgp_handle.remove()

        out["src_vid_mask"] = src_vid_mask
        out["src_txt_mask"] = src_txt_mask
        out["pred_exist_logits"] = self.exist_head(out["hs"][-1].amax(dim=1)).squeeze(-1)

        if self.query_cgp is not None and cgp_attns:
            out["query_cgp_temporal_attention"] = (
                torch.cat(cgp_attns, dim=1) if len(cgp_attns) > 1 else cgp_attns[0]
            )
            if cgp_bases:
                out["query_cgp_basis_weights"] = (
                    torch.cat(cgp_bases, dim=1) if len(cgp_bases) > 1 else cgp_bases[0]
                )
            out["query_cgp_video_mask"] = src_vid_mask.bool()

        return out


class AMRLoss(nn.Module):
    """Preserve AMR SetCriterion, VTC, CTC, distillation, hard-negative, existence, and L_bind losses."""

    def __init__(self, native: nn.Module, options=None) -> None:
        super().__init__()
        from amr.loss_fun.CTCLoss import CTC_Loss
        from amr.loss_fun.VTCLoss import VTCLoss

        self.native = native
        temperature = float(getattr(options, "temperature", 0.07)) if options is not None else 0.07
        vtc_coef = float(getattr(options, "VTC_loss_coef", 0.3)) if options is not None else 0.3
        ctc_coef = float(getattr(options, "CTC_loss_coef", 0.5)) if options is not None else 0.5
        bind_coef = 0.2
        if options is not None:
            for key in ("dmma_loss_coef", "si_bind_loss_coef"):
                val = getattr(options, key, None)
                if val is not None:
                    bind_coef = float(val)
                    break

        self.vtc_loss = VTCLoss(temperature=temperature)
        self.ctc_loss = CTC_Loss(temperature=temperature)
        self.weight_dict: dict[str, float] = {
            **native.weight_dict,
            "loss_vtc": vtc_coef,
            "loss_ctc": ctc_coef,
            "loss_exist": 1.0,
            "loss_query_cgp_bind": bind_coef,
            "loss_query_cgp_route": 0.01,
            "loss_dill": float(getattr(options, "dill_loss_coef", 0.5)) if options is not None else 0.5,
            "loss_disc": float(getattr(options, "disc_loss_coef", 0.5)) if options is not None else 0.5,
        }

    def forward(self, outputs: dict, targets: dict, epoch: int = 0) -> tuple[torch.Tensor, dict]:
        logit = outputs["pred_exist_logits"].reshape(-1)
        batch = len(logit)
        positive = torch.where(targets["exist_label"] > 0)[0]
        primary_matches = [
            (torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)) for _ in range(batch)
        ]

        if len(positive) > 0:
            pos_outputs = select({k: v for k, v in outputs.items() if k != "hs"}, positive, batch)
            pos_targets = select(targets, positive, batch)
            losses = self.native(pos_outputs, pos_targets)

            pos_out_no_aux = {k: v for k, v in pos_outputs.items() if k != "aux_outputs"}
            pos_matches = self.native.matcher(pos_out_no_aux, pos_targets)
            for idx, match in zip(positive.tolist(), pos_matches):
                primary_matches[idx] = match

            losses["loss_vtc"] = self.vtc_loss(pos_outputs["src_txt_cls_ed"], pos_outputs["src_vid_cls_ed"])
            losses["loss_ctc"] = self.ctc_loss(
                pos_outputs["src_vid_ed"],
                pos_outputs["src_txt_ed"],
                pos_targets["src_pos_mask"],
                pos_outputs.get("src_vid_mask"),
                pos_outputs.get("src_txt_mask"),
            )
        else:
            zero = logit.sum() * 0.0
            losses = {k: zero for k in self.native.weight_dict}
            losses["loss_vtc"] = zero
            losses["loss_ctc"] = zero

        losses["loss_exist"] = F.binary_cross_entropy_with_logits(logit, targets["exist_label"])

        if "loss_query_cgp_bind" not in losses and "query_cgp_temporal_attention" in outputs:
            losses.update(compute_binding_loss(outputs, targets, indices=primary_matches))

        # AMR Stage-2 self-distillation & hard-negative discrimination losses
        if "pretrain_hs" in outputs and outputs["pretrain_hs"] is not None:
            hs = outputs["hs"]
            pretrain_hs = outputs["pretrain_hs"].detach()
            losses["loss_dill"] = 1.0 - F.cosine_similarity(hs, pretrain_hs, dim=-1).mean()
            if len(positive) > 0 and "src_neg_mask" in targets:
                vid_feat = F.normalize(outputs["src_vid_ed"][positive], dim=-1)
                txt_feat = F.normalize(outputs["src_vid_cls_ed"][positive], dim=-1)
                sim_mat = torch.bmm(vid_feat, txt_feat.unsqueeze(-1)).squeeze(-1)
                pos_mask = targets["src_pos_mask"][positive].float()
                neg_mask = targets["src_neg_mask"][positive].float()
                valid_pair = (pos_mask.sum(-1) > 0) & (neg_mask.sum(-1) > 0)
                if valid_pair.any():
                    pos_sim = (sim_mat * pos_mask).sum(-1) / (pos_mask.sum(-1) + 1e-6)
                    neg_sim = (sim_mat * neg_mask).sum(-1) / (neg_mask.sum(-1) + 1e-6)
                    losses["loss_disc"] = torch.log1p(
                        torch.exp(((neg_sim - pos_sim) / 0.07).clamp(-30.0, 30.0))
                    )[valid_pair].mean()
                else:
                    losses["loss_disc"] = logit.sum() * 0.0
            else:
                losses["loss_disc"] = logit.sum() * 0.0

        total = sum(value * self.weight_dict[key] for key, value in losses.items() if key in self.weight_dict)
        if not torch.isfinite(total):
            raise FloatingPointError(
                "Non-finite AMR loss: "
                + str({k: float(v.detach()) if torch.is_tensor(v) else v for k, v in losses.items()})
            )
        return total, losses


def build_amr(options, hidden_dim: int = 256) -> tuple[AMRAdapter, AMRLoss]:
    """Build AMR adapter and criterion for either ``stage='pretrain'`` or ``stage='distill'``."""
    from amr.model import build_model

    args = Options(dict(options)) if options is not None else Options()
    dim = int(args.get("hidden_dim", hidden_dim))
    defaults = {
        "device": "cpu",
        "stage": "pretrain",
        "dset_name": "soccer_gmr",
        "max_v_l": 128,
        "max_q_l": 32,
        "v_feat_dim": 2818,
        "t_feat_dim": 512,
        "a_feat_dir": None,
        "a_feat_dim": None,
        "hidden_dim": dim,
        "num_queries": 10,
        "enc_layers": 2,
        "dec_layers": 2,
        "dim_feedforward": 1024,
        "dropout": 0.1,
        "input_dropout": 0.5,
        "nheads": 8,
        "pre_norm": False,
        "position_embedding": "sine",
        "n_input_proj": 2,
        "aux_loss": True,
        "contrastive_align_loss": False,
        "contrastive_hdim": 64,
        "span_loss_type": "l1",
        "use_txt_pos": False,
        "clip_length": 2,
        "set_cost_span": 10.0,
        "set_cost_giou": 1.0,
        "set_cost_class": 4.0,
        "set_cost_mask": 5.0,
        "span_loss_coef": 10.0,
        "giou_loss_coef": 1.0,
        "label_loss_coef": 4.0,
        "eos_coef": 0.1,
        "contrastive_align_loss_coef": 0.0,
        "mask_loss_coef": 0.0,
        "iou_scores_loss_coef": 1.0,
        "lw_saliency": 1.0,
        "saliency_margin": 0.2,
        "temperature": 0.07,
        "VTC_loss_coef": 0.3,
        "CTC_loss_coef": 0.5,
    }
    for key, value in defaults.items():
        args.setdefault(key, value)

    built = build_model(args)
    native, criterion = (built[0], built[1]) if len(built) == 3 else built
    model = AMRAdapter(native, dim, args)
    loss = AMRLoss(criterion, args)
    return model, loss
