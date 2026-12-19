"""Register one native DETR backbone family per worker process.

The 9 v16 DETR backbones share upstream top-level package names (e.g., ``models``
and ``utils``). Explicit per-process vendor isolation prevents accidentally
mixing namespaces across families.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import sys
from typing import Any

import torch
from torch import nn

from ..config import Options


@dataclass(frozen=True)
class Spec:
    """Metadata describing a vendored DETR backbone family."""

    name: str
    builder: str
    feature_order: tuple[str, str]
    text_attention_mask: bool = False
    encoder_offset: int = 0
    encoder_passes: int = 1
    extra_encoder_input: str = ""


SPECS: dict[str, Spec] = {
    s.name: s
    for s in (
        Spec("moment_detr", "models.moment_detr_gmr.moment_detr:build_model", ("clip", "slowfast")),
        Spec("eatr", "models.build_model:build_model", ("slowfast", "clip")),
        Spec("qd_detr", "qd_detr.model:build_model", ("slowfast", "clip"), encoder_offset=1),
        Spec("cg_detr", "cg_detr.model:build_model", ("slowfast", "clip"), encoder_offset=1),
        Spec(
            "sim_detr",
            "sim_detr.soccer_gmr_csc.model_builder:build_soccer_gmr_model",
            ("clip", "slowfast"),
            text_attention_mask=True,
            encoder_passes=2,
        ),
        Spec(
            "bm_detr",
            "bm_detr.model:build_model",
            ("slowfast", "clip"),
            extra_encoder_input="neg_src_txt",
        ),
        Spec("bam_detr", "bam_detr.model:build_model", ("slowfast", "clip"), encoder_offset=1, encoder_passes=2),
        Spec("uvcom", "uvcom.model:build_model", ("slowfast", "clip"), encoder_offset=1, encoder_passes=2),
        Spec(
            "amr",
            "unigmr.backbones.amr_adapter:build_amr",
            ("slowfast", "clip"),
            text_attention_mask=True,
            encoder_offset=0,
            encoder_passes=2,
        ),
    )
}

_ACTIVE: str | None = None


def get_spec(name: str) -> Spec:
    """Look up a registered DETR backbone specification."""
    if name not in SPECS:
        raise ValueError(f"Unknown backbone {name!r}; choose from {list(SPECS)}")
    return SPECS[name]


def activate(name: str) -> Spec:
    """Activate a backbone's vendored namespace in the current Python process."""
    global _ACTIVE
    spec = get_spec(name)
    if _ACTIVE is not None and _ACTIVE != name:
        raise RuntimeError(
            f"Cannot activate {name!r} after {_ACTIVE!r} in the same process; "
            "run each backbone family in a fresh subprocess."
        )
    root = Path(__file__).parent / "vendor" / name
    for package in ("models", "utils", name):
        module = sys.modules.get(package)
        if module is not None and getattr(module, "__file__", None):
            if not Path(module.__file__).resolve().is_relative_to(root.resolve()):
                raise RuntimeError(f"Foreign native package already imported: {package}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    _ACTIVE = name
    return spec


def _binding_loss_coef(options: Options) -> float:
    for key in ("dmma_loss_coef", "si_bind_loss_coef"):
        if key in options and options[key] is not None:
            return float(options[key])
    return 0.2


def build(config: dict[str, Any], device: str | torch.device = "cpu") -> tuple[nn.Module, nn.Module]:
    """Instantiate a DETR backbone and its GMR/DMMA loss criterion."""
    spec = activate(config["backbone"])
    module_name, func_name = spec.builder.split(":")
    options = Options(config["architecture"])
    options.device = str(device)
    options.max_v_l = config["data"]["max_video_tokens"]
    if spec.name in ("bm_detr", "bam_detr", "uvcom", "amr"):
        options.max_q_l = config["data"]["max_text_tokens"]
    options.disable_synthetic_negatives = True

    model, criterion = getattr(import_module(module_name), func_name)(options)
    bind_coef = _binding_loss_coef(options)

    if spec.name == "bm_detr":
        from .bm_adapter import BMLoss, BMModel

        model = BMModel(model, options.hidden_dim, options).to(device)
        loss: nn.Module = BMLoss(criterion, binding_loss_coef=bind_coef).to(device)
    elif spec.name == "bam_detr":
        from .bam_adapter import BAMLoss, BAMModel

        model = BAMModel(model, options.hidden_dim * 3, options).to(device)
        loss = BAMLoss(criterion, binding_loss_coef=bind_coef).to(device)
    elif spec.name == "uvcom":
        from .uvcom_adapter import UVLoss, UVModel

        model = UVModel(model, options.hidden_dim, options).to(device)
        loss = UVLoss(criterion, binding_loss_coef=bind_coef).to(device)
    elif spec.name == "amr":
        model, loss = model.to(device), criterion.to(device)
    else:
        if spec.name == "eatr":
            model.exist_head = import_module("models.module").MLP(options.hidden_dim, options.hidden_dim, 1, 2)
        if spec.name == "moment_detr":
            criterion.losses = [x for x in criterion.losses if x != "exist"]
            # Capacity-matched MLP shell checkpoints attach the shell to both model.query_cgp
            # and transformer.decoder.interlayer_adapter.
            from ..modules.dmma import ZeroInitMLPShell

            if isinstance(getattr(model, "query_cgp", None), ZeroInitMLPShell):
                model.transformer.decoder.interlayer_adapter = model.query_cgp
        if spec.name == "qd_detr":
            criterion = criterion.native
        if spec.name == "cg_detr":
            from .loss import stable_cg_criterion

            criterion = stable_cg_criterion(criterion)
        from .loss import GMRLoss

        model = model.to(device)
        loss = GMRLoss(criterion, spec.name, binding_loss_coef=bind_coef).to(device)

    return model, loss


def encoder_root(model: nn.Module, name: str) -> nn.Module:
    """Return the sub-module owning ``input_txt_proj`` and the multimodal encoder."""
    if hasattr(model, "base") and not hasattr(model, "native"):
        model = model.base
    if name in ("bm_detr", "bam_detr", "uvcom", "amr"):
        return model.native
    return model.semantic_model.base_model if name == "sim_detr" else model


def encoder_layers(model: nn.Module, name: str) -> nn.ModuleList:
    """Return the sequence of multimodal encoder layers whose memories GEQ reads."""
    root = encoder_root(model, name)
    if name == "uvcom":
        return root.CIM.GKA_Module.layers
    return root.transformer.encoder.layers


def get_decoder_module(model: nn.Module, name: str) -> nn.Module:
    """Return the DETR decoder module for a given backbone."""
    root = encoder_root(model, name)
    if name == "uvcom":
        return root.CIM.decoder
    return root.transformer.decoder


def get_dmma_adapter(model: nn.Module) -> nn.Module | None:
    """Return the attached DMMA / interlayer adapter module, if any."""
    if hasattr(model, "base"):
        model = model.base
    adapter = getattr(model, "query_cgp", None)
    if adapter is None and hasattr(model, "native"):
        adapter = getattr(model.native, "query_cgp", None)
    return adapter


def forward(
    model: nn.Module,
    name: str,
    inputs: dict[str, Any],
    targets: dict[str, Any] | None = None,
    metas: list[dict[str, Any]] | None = None,
    epoch: int | None = None,
) -> dict[str, Any]:
    """Uniform forward dispatch across all 9 DETR backbones."""
    if name == "cg_detr":
        qids = [m["qid"] for m in metas] if metas is not None else None
        return model(**inputs, vid=None, qid=qids, targets=targets)
    if name == "uvcom":
        return model(**inputs, epoch=epoch)
    return model(**inputs)
