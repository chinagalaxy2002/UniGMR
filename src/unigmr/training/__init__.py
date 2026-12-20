"""Stage-1, Stage-2 Frozen GEQ, Ablation, and AMR Two-Stage trainers."""

from .ablations import (
    CAPACITY_LBIND_VARIANTS,
    attach_native_lbind_hook,
    detach_native_lbind_hook,
    patch_sa_only,
    patch_sa_qd,
    train_capacity_lbind,
    train_dmma_abc,
    train_sa_qd,
)
from .amr_stage2 import (
    build_batch_neg_mask,
    mine_wrong_spans,
    set_active_weights,
    train_amr_abc,
    train_amr_distill,
    train_amr_geq,
    train_amr_joint_ft,
    train_amr_pretrain,
    train_amr_sa_qd,
)
from .stage1 import extract_top1_slots, train, train_stage1
from .stage2_geq import FrozenGEQ, state_digest, train_stage2_geq, validate_geq

__all__ = [
    "CAPACITY_LBIND_VARIANTS",
    "FrozenGEQ",
    "attach_native_lbind_hook",
    "build_batch_neg_mask",
    "detach_native_lbind_hook",
    "extract_top1_slots",
    "mine_wrong_spans",
    "patch_sa_only",
    "patch_sa_qd",
    "set_active_weights",
    "state_digest",
    "train",
    "train_amr_abc",
    "train_amr_distill",
    "train_amr_geq",
    "train_amr_joint_ft",
    "train_amr_pretrain",
    "train_amr_sa_qd",
    "train_capacity_lbind",
    "train_dmma_abc",
    "train_sa_qd",
    "train_stage1",
    "train_stage2_geq",
    "validate_geq",
]
