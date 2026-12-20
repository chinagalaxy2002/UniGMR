"""Non-DETR FlashVTG-GMR Stage-2 Frozen GEQ training and evaluation (Table 3(b)).

Strictly follows the UniGMR Stage-2 existence-decoupling protocol:
  - Stage-1 FlashVTG-GMR baseline checkpoint is strictly frozen (eval mode,
    ``requires_grad=False``, SHA-256 state digest verified every epoch).
  - Stage-2 trains ``GlobalEventQueryHead`` (2.11M trainable params) over
    FlashVTG's projected text tokens (``input_txt_proj``) and 3-layer multimodal
    encoder memories (``transformer.encoder.layers``).
  - Optimizer & schedule: AdamW (lr=3e-5, wd=1e-4), batch_size=8, grad_clip=0.1,
    BCEWithLogitsLoss, seed=2023, max_epochs=200, patience=20, validation-only selection.
  - Local-global fusion: validation-fitted 3-parameter non-negative L2 logistic
    regression (w_base >= 0, w_geq >= 0, C=0.01) combining frozen native
    ``exist_head`` logits and frozen-backbone GEQ logits.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import signal
import sys
import threading
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from unigmr import checkpoint as ck
from unigmr.evaluation import compute_orc_gap
from unigmr.evaluation.official.metrics import (
    _clean_pred_windows,
    _compute_set_iou_score,
    compute_gmr_cls,
    compute_mAP,
    compute_mR_plus,
    compute_temporal_iou_batch_cross,
    get_existence_score,
)
from unigmr.evaluation.operating_points import (
    aligned_predictions,
    auc,
    fit,
    localization_scores,
    logit_feature,
    score,
)
from unigmr.io import dump_json, dump_jsonl, fingerprint, read_json, read_jsonl, sha256, write_csv
from unigmr.modules.fusion import bounded_fit
from unigmr.modules.geq import GlobalEventQueryHead
from unigmr.paths import (
    QUERY_STYLES,
    checkpoint_path,
    ensure_output_dir,
    feature_root,
    get_recorded_dir,
    label_path,
)
from unigmr.selection import Selector

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_UPSTREAM_ROOT = PACKAGE_DIR / "upstream"
DEFAULT_FLASHVTG_CFG = PACKAGE_DIR / "config.py"

SPLITS_MAIN: tuple[str, ...] = ("test_standard", "test_full")
ALL_EVAL_SPLITS: tuple[str, ...] = ("val", *SPLITS_MAIN, *QUERY_STYLES)

# Authoritative Stage-2 protocol hyperparameters
STAGE2_PROTOCOL: dict[str, Any] = {
    "seed": 2023,
    "batch_size": 8,
    "eval_batch_size": 1,  # FlashVTG native eval requires bs=1
    "lr": 3e-5,
    "weight_decay": 1e-4,
    "gradient_clip": 0.1,
    "max_epochs": 200,
    "patience": 20,
    "fusion_c": 0.01,
    "cv_grid_c": (1e-4, 1e-3, 1e-2, 0.1, 1.0, 1e6),
    "max_video_tokens": 128,  # Covers Full-Decodable (max_vlen=104) without truncation
    "max_text_tokens": 40,    # Exact max_q_l used during FlashVTG-GMR training
    "clip_length": 2.0,
    "nms_thd": 0.7,
    "nms_type": "normal",
    "max_before_nms": 50,
    "max_after_nms": 10,
}

# Pinned Soccer-GMR split provenance (queries & SHA-256)
SOCCER_SPLITS_REFERENCE: dict[str, dict[str, Any]] = {
    "stage2_train": {"queries": 4138, "sha256": "2936ba7b39dc3d8a1759f42ef17500207d18d14c18aa695aecfb739d9e284d91"},
    "val": {"queries": 465, "sha256": "218537b2fccd604d795c3237a1b351e7288c2ff909a722f1f23b82d1082240a0"},
    "test_standard": {"queries": 1036, "sha256": "d8c47dee986b3ea87ba3e008ac2f5f34b0ab000337631e324a6ecffd1dea910c"},
    "test_full": {"queries": 2970, "sha256": "271951cd2ae87d93959e0abc9c67f5243a033e36bdab155c5981064891517851"},
    "question": {"queries": 1036, "sha256": "20f1fcf8fa70322f8dae4dc30e42daed12975615c6bbbb1385cbd9b706a74fff"},
    "noun_phrase": {"queries": 1036, "sha256": "e9bc6b46a29abb4c3a68f5b9fb33a7a1916c6d5d01e19c563d06f294c86d0a11"},
    "keyword": {"queries": 1036, "sha256": "5b5a4141e75e9d3f72d6fb0888bb4af062277add9d3559d73b6c5a0b77403221"},
    "verbose": {"queries": 1036, "sha256": "3f8d8d9183cff9c4ff4d06d0d76d0b3fedb1ada17d85f037e436f0b897a8a6f6"},
}

# Provenance metadata for the published FlashVTG Stage-2 AUROC head
PUBLISHED_FLASHVTG_META: dict[str, Any] = {
    "identity": "997bed8fd01f49edd8cd97d9497ac55901ee9fc0f3a77c2e6d24a31492b6f0c7",
    "status": "complete",
    "completed_epoch": 31,
    "stopped_when_both_stale": True,
    "test_used_for_selection": False,
    "baseline_sha256": "3f31d4932be5f4fb5fceacc167646e8bad5a2fe0f026467ed7a1aa5a99bcb184",
    "baseline_state_sha256": "5da9ef7f01fa31e45c5f3a068c18e28598240b01e55038aa14f37f732a639eac",
    "best": {
        "auroc": {
            "epoch": 11,
            "metric": "Val AUROC (%)",
            "value": 76.01680672268907,
            "sha256": "5b8d56be77577e15d9c8524813dad92195ac82ae598619a58c1d719817961350",
        },
    },
}

PUBLISHED_PREDICTION_SHA256: dict[str, str] = {
    "flashvtg/predictions/keyword/baseline.jsonl": "19e4d65cf2bad8c7f3e80cc375c4a3519f232fdd73d90975df098397db1e1d2f",
    "flashvtg/predictions/keyword/frozen_geq.jsonl": "0d7a82e0ede735cb1b45156aabb496ad3d2169162c8ce30abf0370747d912a2a",
    "flashvtg/predictions/noun_phrase/baseline.jsonl": "3d70210cb5bbbd9f9c8ebb0732647a8f97091840f90b55cbc8ee1a8aa0022029",
    "flashvtg/predictions/noun_phrase/frozen_geq.jsonl": "b6a162d43e2641dd9943c1875d6e19dd6fda87a5717b990ebf6679ca90399b6a",
    "flashvtg/predictions/question/baseline.jsonl": "c2488b2aec8f364bbdaab01666a9d29cc3baed5ed7db435ad228dcc6c92d2202",
    "flashvtg/predictions/question/frozen_geq.jsonl": "0729337911abddea03c243ab0742bcee1822ebeb97a0e3c11e7c9f52379c93bc",
    "flashvtg/predictions/test_full/baseline.jsonl": "e926dddb7459d12b0253ca1e8ecd45065a6cbacb4f3ef1d43c865f33f0901d80",
    "flashvtg/predictions/test_full/frozen_geq.jsonl": "fb11617d619d249524fc78d253d8822ebaae24caeccd1033b7df507c06e80b19",
    "flashvtg/predictions/test_standard/baseline.jsonl": "e9017d64ebaeaa09cb59f7f1707be1111edeee4929ef6deea4702a781220ca1a",
    "flashvtg/predictions/test_standard/frozen_geq.jsonl": "c4636c65f1097f019af4678989496a8437e68bbe3e74c2a2a98610bbf165a28a",
    "flashvtg/predictions/val/baseline.jsonl": "f5b2746a21630bf42581875351aad39bab6211e189c6adfcc4ca32aea4227b06",
    "flashvtg/predictions/val/frozen_geq.jsonl": "ec6aed898c402b5feaa0944c3f78aa4188c7aa8204ef33d4508e86a74dda2f14",
    "flashvtg/predictions/verbose/baseline.jsonl": "5f0afce0bbcd35c26b90421b2ff8d15b2b6d59b1638d27a0f3368c3567adfcb2",
    "flashvtg/predictions/verbose/frozen_geq.jsonl": "80b6c6654dc09f25cd379a34c1a221cf5b3e269d52f1628543ef7dac9809d4f6",
}

# Exact Table 3(b) reference metrics (Soccer-GMR Full-Decodable)
PAPER_TABLE3B_REFERENCE: dict[str, dict[str, float]] = {
    "baseline": {"N_Acc": 43.16, "G1": 31.97, "G_AUC": 36.31},
    "unigmr_stage2_fusion": {"N_Acc": 44.43, "G1": 32.29, "G_AUC": 36.64},
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _resolve_upstream_root() -> Path:
    raw = os.environ.get("FLASHVTG_GMR_ROOT")
    return Path(raw).expanduser().resolve() if raw else DEFAULT_UPSTREAM_ROOT


def _ensure_upstream_on_path() -> Path:
    root = _resolve_upstream_root()
    if not (root / "models/flash_vtg_gmr/model.py").is_file():
        raise FileNotFoundError(
            f"FlashVTG upstream source missing at {root}/models/flash_vtg_gmr/model.py"
        )
    existing_models = sys.modules.get("models")
    if existing_models is not None and getattr(existing_models, "__file__", None):
        mod_path = Path(existing_models.__file__).resolve()
        if not mod_path.is_relative_to(root):
            raise RuntimeError(
                f"Foreign 'models' package already imported from {mod_path}; "
                "run FlashVTG-GMR in a fresh Python process."
            )
    s = str(root)
    if s not in sys.path:
        sys.path.insert(0, s)
    return root


def _l2_normalize(array: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return array / (np.linalg.norm(array, axis=-1, keepdims=True) + eps)


def state_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _round2(value: float) -> float:
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _gmiou_triplet(predictions: list[dict], truth: list[dict], rank: int) -> dict[str, float]:
    if rank == 1:
        area, oracle, gap = compute_orc_gap(predictions, truth)
        return {"oracle": oracle, "auc": area, "gap": gap}
    by_qid = {row["qid"]: row for row in predictions}
    accepted, rejected, scores, positives = [], [], [], []
    for item in truth:
        pred = by_qid[item["qid"]]
        sc, _ = get_existence_score(pred)
        windows = _clean_pred_windows(pred.get("pred_relevant_windows", []), max_pred_windows=10)
        accepted.append(_compute_set_iou_score([w[:2] for w in windows[:rank]], item["relevant_windows"]))
        rejected.append(_compute_set_iou_score([], item["relevant_windows"]))
        scores.append(sc)
        positives.append(bool(item["relevant_windows"]))
    thresholds = np.asarray([round(idx * 0.01, 2) for idx in range(101)])
    curve = np.where(
        np.asarray(scores)[:, None] > thresholds[None, :],
        np.asarray(accepted)[:, None],
        np.asarray(rejected)[:, None],
    ).mean(axis=0)
    integrate = getattr(np, "trapezoid", None) or np.trapz
    area = _round2(100.0 * float(integrate(curve, thresholds)))
    oracle = _round2(100.0 * float(np.where(np.asarray(positives), np.asarray(accepted), np.asarray(rejected)).mean()))
    return {"oracle": oracle, "auc": area, "gap": _round2(oracle - area)}


# ---------------------------------------------------------------------------
# Dataset (matches FlashVTG feature order slowfast+clip+tef)
# ---------------------------------------------------------------------------
class FlashVTGSoccerDataset(Dataset):
    """Soccer-GMR dataset aligned with FlashVTG training/evaluation preprocessing."""

    def __init__(
        self,
        label_file: Path,
        feat_root: Path,
        max_video_tokens: int = 128,
        max_text_tokens: int = 40,
        preload: bool = True,
    ) -> None:
        self.path = Path(label_file).resolve()
        self.feature_root = Path(feat_root).resolve()
        self.max_video_tokens = int(max_video_tokens)
        self.max_text_tokens = int(max_text_tokens)
        self.data = read_jsonl(self.path)

        qids = [r["qid"] for r in self.data]
        if len(qids) != len(set(qids)):
            raise ValueError(f"Duplicate qid in {self.path}")

        self._vid_cache: dict[str, torch.Tensor] = {}
        self._items: list[dict] | None = None
        if preload:
            self._items = [self._load_item(row) for row in self.data]

    def feature_paths(self, row: dict) -> list[Path]:
        stem = Path(row["vid"]).stem
        return [
            self.feature_root / "slowfast" / f"{stem}.npz",
            self.feature_root / "clip" / f"{stem}.npz",
            self.feature_root / "clip_text" / f"qid{row['qid']}.npz",
        ]

    def _load_video(self, vid: str) -> torch.Tensor:
        stem = Path(vid).stem
        cached = self._vid_cache.get(stem)
        if cached is not None:
            return cached
        sf_path = self.feature_root / "slowfast" / f"{stem}.npz"
        cl_path = self.feature_root / "clip" / f"{stem}.npz"
        with np.load(sf_path) as archive:
            sf = archive["features"].astype(np.float32)
        with np.load(cl_path) as archive:
            cl = archive["features"].astype(np.float32)
        if sf.ndim != 2 or sf.shape[1] != 2304 or not np.isfinite(sf).all():
            raise ValueError(f"Invalid SlowFast features: {sf_path}")
        if cl.ndim != 2 or cl.shape[1] != 512 or not np.isfinite(cl).all():
            raise ValueError(f"Invalid CLIP features: {cl_path}")
        length = min(len(sf), len(cl))
        if not 0 < length <= self.max_video_tokens:
            raise ValueError(f"Video length {length} exceeds max_video_tokens={self.max_video_tokens}: {vid}")
        vid_feat = np.concatenate([_l2_normalize(sf[:length]), _l2_normalize(cl[:length])], axis=-1)
        tef_st = np.arange(length, dtype=np.float32) / float(length)
        tef = np.stack([tef_st, tef_st + 1.0 / float(length)], axis=-1)
        vid_tensor = torch.from_numpy(np.concatenate([vid_feat, tef], axis=-1))
        self._vid_cache[stem] = vid_tensor
        return vid_tensor

    def _load_item(self, row: dict) -> dict:
        video = self._load_video(row["vid"])
        txt_path = self.feature_root / "clip_text" / f"qid{row['qid']}.npz"
        with np.load(txt_path) as archive:
            query = archive["last_hidden_state"].astype(np.float32)[: self.max_text_tokens]
        if query.ndim != 2 or query.shape[1] != 512 or len(query) == 0 or not np.isfinite(query).all():
            raise ValueError(f"Invalid text features: {txt_path}")
        query_tensor = torch.from_numpy(_l2_normalize(query))
        exist = 1.0 if len(row.get("relevant_windows", [])) > 0 else 0.0
        return {
            "meta": row,
            "video": video,
            "query": query_tensor,
            "exist_label": exist,
        }

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> dict:
        if self._items is not None:
            return self._items[index]
        return self._load_item(self.data[index])


def flashvtg_collate(items: list[dict]):
    metas = [x["meta"] for x in items]
    videos = [x["video"] for x in items]
    queries = [x["query"] for x in items]
    vm = pad_sequence([torch.ones(len(v), dtype=torch.bool) for v in videos], batch_first=True)
    tm = pad_sequence([torch.ones(len(q), dtype=torch.bool) for q in queries], batch_first=True)
    inputs = {
        "src_vid": pad_sequence(videos, batch_first=True),
        "src_vid_mask": vm.float(),
        "src_txt": pad_sequence(queries, batch_first=True),
        "src_txt_mask": tm.float(),
        "vid": [m["vid"] for m in metas],
        "qid": [m["qid"] for m in metas],
    }
    targets = {
        "exist_label": torch.tensor([x["exist_label"] for x in items], dtype=torch.float32),
        "label": metas,
    }
    return metas, inputs, targets


def move_batch(value: Any, device: str) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: move_batch(v, device) for k, v in value.items()}
    return value


# ---------------------------------------------------------------------------
# Frozen FlashVTG + GEQ Wrapper
# ---------------------------------------------------------------------------
class FrozenFlashVTGGEQ(nn.Module):
    """Freezes FlashVTG-GMR completely and attaches ``GlobalEventQueryHead``.

    Hooks ``base.input_txt_proj`` and all 3 ``base.transformer.encoder.layers``
    so Stage-2 GEQ predicts global existence without touching frozen spans.
    """

    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.base.eval()

        enc_layers = list(self.base.transformer.encoder.layers)
        self.depth = len(enc_layers)
        self.geq = GlobalEventQueryHead(self.depth)

        self._context: dict | None = None
        self._handles = [self.base.input_txt_proj.register_forward_hook(self._capture_text)]
        self._handles.extend(layer.register_forward_hook(self._capture_video) for layer in enc_layers)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def _capture_text(self, module, args, output) -> None:
        if self._context is not None and "text" not in self._context:
            self._context["text"] = output.detach().clone()

    def _capture_video(self, module, args, output) -> None:
        if self._context is not None:
            self._context["video"].append(output.detach().clone().transpose(0, 1))

    @torch.no_grad()
    def extract_frozen_evidence(self, inputs: dict) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run FlashVTG's frozen multimodal encoder for arbitrary batch size."""
        base = self.base
        if any(m.training for m in base.modules()):
            raise RuntimeError("Frozen FlashVTG entered training mode")

        src_vid = inputs["src_vid"]
        src_vid_mask = inputs["src_vid_mask"]
        src_txt = inputs["src_txt"]
        src_txt_mask = inputs["src_txt_mask"]

        context: dict[str, Any] = {"video": []}
        self._context = context
        try:
            proj_vid = base.input_vid_proj(src_vid)
            proj_txt = base.input_txt_proj(src_txt)

            proj_vid = proj_vid + base.token_type_embeddings(torch.full_like(src_vid_mask.long(), 1))
            proj_txt = proj_txt + base.token_type_embeddings(torch.zeros_like(src_txt_mask.long()))

            pos_vid = base.position_embed(proj_vid, src_vid_mask)
            pos_txt = base.txt_position_embed(proj_txt) if base.use_txt_pos else torch.zeros_like(proj_txt)

            num_dummies = base.args.num_dummies
            bsz = proj_txt.shape[0]
            txt_dummy = base.dummy_rep_token.reshape(1, num_dummies, base.hidden_dim).repeat(bsz, 1, 1)
            src_txt_dummy = torch.cat([txt_dummy, proj_txt], dim=1)

            mask_dummy = torch.ones((bsz, num_dummies), dtype=src_txt_mask.dtype, device=src_txt_mask.device)
            src_txt_mask_dummy = torch.cat([mask_dummy, src_txt_mask], dim=1)

            pos_dummy = base.dummy_rep_pos.reshape(1, num_dummies, base.hidden_dim).repeat(bsz, 1, 1)
            pos_txt_dummy = torch.cat([pos_dummy, pos_txt], dim=1)

            memory = base.txtproj_encoder(
                src_txt_dummy.permute(1, 0, 2),
                src_key_padding_mask=~(src_txt_mask_dummy.bool()),
                pos=pos_txt_dummy.permute(1, 0, 2),
            )
            dummy_token = memory[:num_dummies].permute(1, 0, 2)
            src_txt_dummy = torch.cat([dummy_token, proj_txt], dim=1)

            src = torch.cat([proj_vid, src_txt_dummy], dim=1)
            mask = torch.cat([src_vid_mask, src_txt_mask_dummy], dim=1).bool()
            pos = torch.cat([pos_vid, pos_txt_dummy], dim=1)
            video_length = proj_vid.shape[1]

            base.transformer(
                src,
                ~mask,
                pos,
                video_length=video_length,
                saliency_proj1=base.saliency_proj1,
                saliency_proj2=base.saliency_proj2,
            )
        finally:
            self._context = None

        if len(context["video"]) != self.depth:
            raise RuntimeError(f"Expected {self.depth} encoder layers, captured {len(context['video'])}")
        return context["text"], context["video"]

    def forward_geq_only(self, inputs: dict) -> torch.Tensor:
        text, video = self.extract_frozen_evidence(inputs)
        return self.geq(text, inputs["src_txt_mask"], video, inputs["src_vid_mask"])

    def forward(self, inputs: dict, targets: dict | None = None) -> dict:
        """Full native eval forward (bs=1) with forward hooks for exact localization parity."""
        if self._context is not None:
            raise RuntimeError("Reentrant GEQ forward")
        context: dict[str, Any] = {"video": []}
        self._context = context
        try:
            with torch.no_grad():
                native = self.base(**inputs, targets=targets or {})
        finally:
            self._context = None
        if len(context["video"]) != self.depth:
            raise RuntimeError(f"Expected {self.depth} encoder layers, captured {len(context['video'])}")
        if any(v.shape[:2] != inputs["src_vid_mask"].shape for v in context["video"]):
            raise RuntimeError("Captured encoder evidence shape mismatch")
        geq_logit = self.geq(context["text"], inputs["src_txt_mask"], context["video"], inputs["src_vid_mask"])
        return {
            "native_output": native,
            "geq_logit": geq_logit,
            "base_exist_logit": native["pred_exist_logits"].reshape(-1),
        }

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "FrozenFlashVTGGEQ":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Model Construction & Window Export
# ---------------------------------------------------------------------------
def build_flashvtg_base(ckpt_path: Path, cfg_path: Path | None = None, device: str = "cuda:0"):
    """Instantiate and load the frozen FlashVTG-GMR baseline checkpoint strictly."""
    _ensure_upstream_on_path()
    import nncore
    from models.flash_vtg_gmr.model import build_model1  # type: ignore[import-not-found]

    config_file = (Path(cfg_path) if cfg_path is not None else DEFAULT_FLASHVTG_CFG).resolve()
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    opt_raw = saved["opt"]
    opt_dict = vars(opt_raw).copy() if not isinstance(opt_raw, dict) else copy.deepcopy(opt_raw)
    opt_dict["config"] = str(config_file)
    opt_dict["cfg"] = nncore.Config.from_file(str(config_file))
    opt_dict["device"] = torch.device(device)
    opt_dict["max_v_l"] = STAGE2_PROTOCOL["max_video_tokens"]
    opt_dict["max_q_l"] = STAGE2_PROTOCOL["max_text_tokens"]
    opt = SimpleNamespace(**opt_dict)

    model, _ = build_model1(opt)
    model.load_state_dict(saved["model"], strict=True)
    model.to(device)
    model.eval()
    return model, opt, saved


def export_flashvtg_windows(native_output: dict, meta: dict) -> list[list[float]]:
    """Export continuous-timestamp NMS=0.7 windows from frozen FlashVTG ``_out['boundary']``."""
    import nncore
    from nncore.ops import temporal_iou

    boundary = native_output["_out"]["boundary"].detach().cpu().clone()
    duration = float(meta["duration"])
    boundary[:, :2] = boundary[:, :2].clamp(min=0.0, max=duration)
    raw_windows = [
        [round(float(row[0]), 4), round(float(row[1]), 4), float(row[2])]
        for row in boundary.tolist()
    ]
    boundary = torch.tensor(raw_windows, dtype=boundary.dtype).reshape(-1, 3)
    for index in range(boundary.size(0)):
        best = boundary[index:, -1].argmax(dim=0)
        boundary = nncore.swap_element(boundary, index, best + index)
        iou = temporal_iou(boundary[index, None, :-1], boundary[index + 1 :, :-1])[0]
        boundary[index + 1 :, -1][iou >= STAGE2_PROTOCOL["nms_thd"]] = 0
    order = boundary[:, -1].sort(descending=True).indices
    return boundary[order[: STAGE2_PROTOCOL["max_after_nms"]]].tolist()


def build_prediction_row(meta: dict, windows: list[list[float]], logit: float) -> dict:
    prob = float(torch.sigmoid(torch.tensor(logit, dtype=torch.float64)).item())
    return {
        "qid": meta["qid"],
        "vid": meta["vid"],
        "pred_relevant_windows": windows,
        "pred_exist_score": prob,
        "pred_exist_logit": float(logit),
    }


def multitarget_scores(predictions: list[dict], truth: list[dict]) -> dict:
    multi = [row for row in truth if len(row["relevant_windows"]) >= 2]
    lookup = {row["qid"]: row for row in predictions}
    hit_count = active_count = 0
    for row in multi:
        active = [p[:2] for p in lookup[row["qid"]]["pred_relevant_windows"] if p[2] > 0.1]
        if active:
            ious, _ = compute_temporal_iou_batch_cross(
                np.asarray(active), np.asarray(row["relevant_windows"])
            )
            active_count += len(active)
            hit_count += int((ious >= 0.5).any(axis=1).sum())
    return {
        "Multi.AP": compute_mAP(predictions, multi, num_workers=1)["mAP"],
        "Pred%": 100.0 * hit_count / active_count if active_count else None,
        "active_predictions": active_count,
        "hit_predictions": hit_count,
        "multi_target_queries": len(multi),
    }


def retrieval_scores(predictions: list[dict], truth: list[dict]) -> dict:
    res: dict[str, Any] = {
        "mAP": compute_mAP(predictions, truth, num_workers=1)["mAP"],
        "AUROC": compute_gmr_cls(predictions, truth)["AUROC"],
        "mR+@5": compute_mR_plus(predictions, truth, k_list=(5,))["mR+@5"],
    }
    for rank in (1, 3):
        for name, value in _gmiou_triplet(predictions, truth, rank).items():
            res[f"G-mIoU@{rank} {name}"] = value
    return res


def _build_runtime_manifest(
    baseline_ckpt: Path,
    flashvtg_cfg: Path,
    splits: Sequence[str],
    check_features: bool = False,
) -> dict[str, Any]:
    datasets: dict[str, dict[str, Any]] = {}
    vid_sets: dict[str, set[str]] = {}
    for split in splits:
        lpath = label_path(split)
        froot = feature_root(split)
        ref = SOCCER_SPLITS_REFERENCE.get(split)
        l_sha = sha256(lpath)
        if ref is not None and l_sha != ref["sha256"]:
            raise ValueError(f"Dataset SHA-256 mismatch for {split}: {lpath}")
        ds = FlashVTGSoccerDataset(
            lpath,
            froot,
            max_video_tokens=STAGE2_PROTOCOL["max_video_tokens"],
            max_text_tokens=STAGE2_PROTOCOL["max_text_tokens"],
            preload=False,
        )
        if check_features:
            missing = [str(p) for row in ds.data for p in ds.feature_paths(row) if not p.is_file()]
            if missing:
                raise FileNotFoundError(f"{split}: {len(missing)} missing features, e.g. {missing[:3]}")
        if ref is not None and len(ds) != int(ref["queries"]):
            raise ValueError(f"{split}: expected {ref['queries']} queries, got {len(ds)}")
        datasets[split] = {
            "path": str(lpath),
            "sha256": l_sha,
            "feature_root": str(froot),
            "queries": len(ds),
            "positives": sum(bool(r["relevant_windows"]) for r in ds.data),
            "negatives": sum(not r["relevant_windows"] for r in ds.data),
        }
        vid_sets[split] = {Path(r["vid"]).stem for r in ds.data}

    for left, rights in (("stage2_train", ("val", *SPLITS_MAIN)), ("val", SPLITS_MAIN)):
        if left not in vid_sets:
            continue
        for right in rights:
            if right not in vid_sets:
                continue
            overlap = vid_sets[left] & vid_sets[right]
            if overlap:
                raise ValueError(f"Video leakage between {left} and {right}: {sorted(overlap)[:3]}")

    return {
        "backbone": "flashvtg_gmr",
        "baseline_checkpoint": {
            "path": str(baseline_ckpt),
            "sha256": sha256(baseline_ckpt),
            "size_bytes": baseline_ckpt.stat().st_size,
        },
        "flashvtg_config": {
            "path": str(flashvtg_cfg),
            "sha256": sha256(flashvtg_cfg),
        },
        "protocol": STAGE2_PROTOCOL,
        "datasets": datasets,
    }


# ---------------------------------------------------------------------------
# Public Pipeline Functions
# ---------------------------------------------------------------------------
def run_flashvtg_prepare(
    output_dir: str | Path | None = None,
    *,
    baseline_ckpt: str | Path | None = None,
    flashvtg_cfg: str | Path | None = None,
    published_head: bool = False,
) -> dict[str, Any]:
    """Verify FlashVTG baseline checkpoint, all 8 Soccer-GMR splits, and zero video leakage."""
    out = ensure_output_dir(output_dir, "flashvtg")
    ckpt = Path(baseline_ckpt).resolve() if baseline_ckpt is not None else checkpoint_path("flashvtg", "flashvtg_baseline", must_exist=True)
    cfg = Path(flashvtg_cfg).resolve() if flashvtg_cfg is not None else DEFAULT_FLASHVTG_CFG.resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"FlashVTG baseline checkpoint not found: {ckpt}")
    if not cfg.is_file():
        raise FileNotFoundError(f"FlashVTG config not found: {cfg}")

    manifest = _build_runtime_manifest(ckpt, cfg, tuple(SOCCER_SPLITS_REFERENCE.keys()), check_features=True)
    if published_head and manifest["baseline_checkpoint"]["sha256"] != PUBLISHED_FLASHVTG_META["baseline_sha256"]:
        raise ValueError("The published Stage-2 head requires the released FlashVTG baseline checkpoint")
    dump_json(out / "inputs.json", manifest)
    print(
        f"PREPARE PASS: verified FlashVTG baseline {manifest['baseline_checkpoint']['sha256'][:12]} "
        f"and {len(manifest['datasets'])} pinned splits (zero train/val/test video overlap).",
        flush=True,
    )
    return manifest


def run_flashvtg_smoke(
    output_dir: str | Path | None = None,
    *,
    baseline_ckpt: str | Path | None = None,
    flashvtg_cfg: str | Path | None = None,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Verify frozen encoder parity, GEQ-only gradient updates, and 7-split localization parity."""
    out = ensure_output_dir(output_dir, "flashvtg")
    inputs_file = out / "inputs.json"
    if inputs_file.is_file():
        manifest = read_json(inputs_file)
    else:
        manifest = run_flashvtg_prepare(out, baseline_ckpt=baseline_ckpt, flashvtg_cfg=flashvtg_cfg)

    ck.seed_all(STAGE2_PROTOCOL["seed"])
    ckpt_path = Path(manifest["baseline_checkpoint"]["path"])
    if sha256(ckpt_path) != manifest["baseline_checkpoint"]["sha256"]:
        raise ValueError("Baseline checkpoint SHA-256 mismatch")

    base, _, _ = build_flashvtg_base(ckpt_path, Path(manifest["flashvtg_config"]["path"]), device)
    model = FrozenFlashVTGGEQ(base).to(device)
    try:
        base_digest = state_digest(model.base)
        geq_digest = state_digest(model.geq)

        ds_train = FlashVTGSoccerDataset(
            Path(manifest["datasets"]["stage2_train"]["path"]),
            Path(manifest["datasets"]["stage2_train"]["feature_root"]),
            preload=False,
        )
        items = [ds_train[i] for i in range(8)]
        _, batch_inputs, batch_targets = flashvtg_collate(items)
        batch_inputs_dev = move_batch(batch_inputs, device)

        model.eval()
        txt_b, vid_b = model.extract_frozen_evidence(batch_inputs_dev)
        max_txt_diff = 0.0
        max_vid_diff = 0.0
        for i, item in enumerate(items):
            _, single_in, single_tg = flashvtg_collate([item])
            single_in_dev = move_batch(single_in, device)
            txt_s, vid_s = model.extract_frozen_evidence(single_in_dev)
            with torch.no_grad():
                ctx: dict[str, Any] = {"video": []}
                model._context = ctx
                try:
                    _ = model.base(**single_in_dev, targets=single_tg)
                finally:
                    model._context = None
            lq = int(batch_inputs["src_txt_mask"][i].sum().item())
            lv = int(batch_inputs["src_vid_mask"][i].sum().item())
            max_txt_diff = max(max_txt_diff, float((txt_b[i, :lq] - ctx["text"][0, :lq]).abs().max().item()))
            for l_idx in range(model.depth):
                diff = float((vid_b[l_idx][i, :lv] - ctx["video"][l_idx][0, :lv]).abs().max().item())
                max_vid_diff = max(max_vid_diff, diff)
            if float((txt_s - ctx["text"]).abs().max().item()) != 0.0:
                raise RuntimeError("Single-sample text capture mismatch")
            for l_idx in range(model.depth):
                if float((vid_s[l_idx] - ctx["video"][l_idx]).abs().max().item()) != 0.0:
                    raise RuntimeError("Single-sample video capture mismatch")
        if max_txt_diff > 1e-4 or max_vid_diff > 1e-4:
            raise RuntimeError(f"Batched vs native encoder mismatch: txt={max_txt_diff}, vid={max_vid_diff}")

        model.train()
        if any(m.training for m in model.base.modules()):
            raise RuntimeError("Frozen FlashVTG entered training mode")
        optimizer = torch.optim.AdamW(
            model.geq.parameters(), lr=STAGE2_PROTOCOL["lr"], weight_decay=STAGE2_PROTOCOL["weight_decay"]
        )
        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_geq_only(batch_inputs_dev)
        loss = F.binary_cross_entropy_with_logits(logits, batch_targets["exist_label"].to(device))
        loss.backward()
        if any(p.grad is not None for p in model.base.parameters()):
            raise RuntimeError("Frozen FlashVTG received gradients")
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.geq.parameters()):
            raise RuntimeError("Missing or nonfinite GEQ gradients")
        torch.nn.utils.clip_grad_norm_(model.geq.parameters(), STAGE2_PROTOCOL["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        if state_digest(model.base) != base_digest or state_digest(model.geq) == geq_digest:
            raise RuntimeError("Expected only GEQ weights to update in smoke test")

        model.eval()
        for split in ALL_EVAL_SPLITS:
            if split not in manifest["datasets"]:
                continue
            ds = FlashVTGSoccerDataset(
                Path(manifest["datasets"][split]["path"]),
                Path(manifest["datasets"][split]["feature_root"]),
                preload=False,
            )
            probe_idx = 0
            if split == "test_full":
                for idx, r in enumerate(ds.data):
                    if float(r["duration"]) > 180.0:
                        probe_idx = idx
                        break
            metas, s_in, s_tg = flashvtg_collate([ds[probe_idx]])
            s_in_dev = move_batch(s_in, device)
            with torch.no_grad():
                native_only = model.base(**s_in_dev, targets=s_tg)
                wrapped = model(s_in_dev, targets=s_tg)
            if not torch.equal(native_only["_out"]["boundary"], wrapped["native_output"]["_out"]["boundary"]):
                raise RuntimeError(f"Boundary tensor mismatch on {split}")
            if export_flashvtg_windows(native_only, metas[0]) != export_flashvtg_windows(wrapped["native_output"], metas[0]):
                raise RuntimeError(f"Exported windows changed on {split}")

        report = {
            "passed": True,
            "depth": model.depth,
            "base_params": sum(p.numel() for p in model.base.parameters()),
            "geq_params": sum(p.numel() for p in model.geq.parameters()),
            "bce": float(loss.item()),
            "max_txt_diff": max_txt_diff,
            "max_vid_diff": max_vid_diff,
        }
        print(
            f"SMOKE PASS flashvtg_gmr (depth={report['depth']}, "
            f"base={report['base_params']/1e6:.2f}M, geq={report['geq_params']/1e6:.2f}M): "
            f"BCE={report['bce']:.6f}, max_enc_diff=({max_txt_diff:.2e}, {max_vid_diff:.2e}).",
            flush=True,
        )
        return report
    finally:
        model.close()


@torch.no_grad()
def _evaluate_val_fast(
    model: FrozenFlashVTGGEQ,
    val_loader: DataLoader,
    val_truth: list[dict],
    val_base_windows: dict,
    device: str,
) -> tuple[list[dict], dict]:
    model.eval()
    logits_list, labels_list, qids_list, vids_list = [], [], [], []
    for metas, inputs, targets in val_loader:
        batch_logits = model.forward_geq_only(move_batch(inputs, device)).reshape(-1)
        logits_list.append(batch_logits.cpu())
        labels_list.append(targets["exist_label"].reshape(-1).cpu())
        qids_list.extend(m["qid"] for m in metas)
        vids_list.extend(m["vid"] for m in metas)

    raw = torch.cat(logits_list).to(torch.float64)
    y = torch.cat(labels_list).to(torch.float64)
    if not torch.isfinite(raw).all() or y.unique().numel() != 2:
        raise ValueError("Validation requires finite GEQ logits and both classes")

    probs = raw.sigmoid().numpy()
    predictions = [
        {
            "qid": qid,
            "vid": vid,
            "pred_relevant_windows": val_base_windows[qid],
            "pred_exist_score": float(prob),
            "pred_exist_logit": float(logit),
        }
        for qid, vid, prob, logit in zip(qids_list, vids_list, probs, raw.numpy(), strict=True)
    ]
    auc_g1, oracle_g1, gap_g1 = compute_orc_gap(predictions, val_truth)
    metrics = {
        "val_bce": float(F.binary_cross_entropy_with_logits(raw, y)),
        "val_auroc_exact": 100.0 * float(roc_auc_score(y.numpy(), raw.numpy())),
        "val_gmiou_1_auc": auc_g1,
        "val_gmiou_1_oracle": oracle_g1,
        "val_orc_gap": gap_g1,
        "val_score_median": float(np.median(probs)),
        "val_score_mean": float(probs.mean()),
        "val_score_le_005_fraction": float((probs <= 0.05).mean()),
    }
    return predictions, metrics


def run_flashvtg_train(
    output_dir: str | Path | None = None,
    *,
    baseline_ckpt: str | Path | None = None,
    flashvtg_cfg: str | Path | None = None,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Train Stage-2 Frozen GEQ on FlashVTG-GMR with validation-only selection."""
    out = ensure_output_dir(output_dir, "flashvtg")
    inputs_file = out / "inputs.json"
    manifest = read_json(inputs_file) if inputs_file.is_file() else run_flashvtg_prepare(
        out, baseline_ckpt=baseline_ckpt, flashvtg_cfg=flashvtg_cfg
    )
    run_dir = out / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(manifest["baseline_checkpoint"]["path"])
    base_sha = manifest["baseline_checkpoint"]["sha256"]
    if sha256(ckpt_path) != base_sha:
        raise ValueError("Baseline checkpoint SHA-256 mismatch")

    p = STAGE2_PROTOCOL
    patience = p["patience"]
    ck.seed_all(p["seed"])

    with ck.run_lock(run_dir):
        ds_train = FlashVTGSoccerDataset(
            Path(manifest["datasets"]["stage2_train"]["path"]),
            Path(manifest["datasets"]["stage2_train"]["feature_root"]),
            max_video_tokens=p["max_video_tokens"],
            max_text_tokens=p["max_text_tokens"],
            preload=True,
        )
        ds_val = FlashVTGSoccerDataset(
            Path(manifest["datasets"]["val"]["path"]),
            Path(manifest["datasets"]["val"]["feature_root"]),
            max_video_tokens=p["max_video_tokens"],
            max_text_tokens=p["max_text_tokens"],
            preload=True,
        )

        base, _, _ = build_flashvtg_base(ckpt_path, Path(manifest["flashvtg_config"]["path"]), device)
        model = FrozenFlashVTGGEQ(base).to(device)
        previous_handlers: dict[int, Any] = {}
        try:
            base_digest = state_digest(model.base)

            identity = fingerprint(
                {
                    "backbone": "flashvtg_gmr",
                    "baseline_sha256": base_sha,
                    "baseline_state_sha256": base_digest,
                    "protocol": p,
                    "train_sha256": manifest["datasets"]["stage2_train"]["sha256"],
                    "val_sha256": manifest["datasets"]["val"]["sha256"],
                    "runner_sha256": sha256(Path(__file__)),
                }
            )

            mode = "frozen_flashvtg_baseline_geq"
            complete_path = run_dir / "complete.json"
            last_path = run_dir / "last.pt"
            best_paths = {"auroc": run_dir / "best_auroc.pt", "bce": run_dir / "best_bce.pt"}

            if complete_path.exists():
                done = read_json(complete_path)
                if done["identity"] == identity and all(
                    sha256(best_paths[k]) == done["best"][k]["sha256"] for k in best_paths
                ):
                    print(
                        f"Training already complete in {run_dir} (AUROC best epoch={done['best']['auroc']['epoch']})",
                        flush=True,
                    )
                    return done
                raise ValueError(f"Existing completed run has a different identity: {run_dir}")

            val_base_windows = {}
            val_base_logits = []
            val_labels = []
            model.eval()
            with torch.no_grad():
                for idx in range(len(ds_val)):
                    metas, s_in, s_tg = flashvtg_collate([ds_val[idx]])
                    out_native = model.base(**move_batch(s_in, device), targets=s_tg)
                    val_base_windows[metas[0]["qid"]] = export_flashvtg_windows(out_native, metas[0])
                    val_base_logits.append(float(out_native["pred_exist_logits"].reshape(-1)[0].item()))
                    val_labels.append(float(s_tg["exist_label"][0].item()))
            base_val_auroc = 100.0 * float(roc_auc_score(val_labels, val_base_logits))
            print(f"Frozen FlashVTG Baseline Val AUROC: {base_val_auroc:.2f}% ({len(ds_val)} queries)", flush=True)

            optimizer = torch.optim.AdamW(model.geq.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
            generator = torch.Generator().manual_seed(p["seed"])
            train_loader = DataLoader(
                ds_train,
                batch_size=p["batch_size"],
                shuffle=True,
                generator=generator,
                collate_fn=flashvtg_collate,
                num_workers=0,
            )
            val_loader = DataLoader(
                ds_val,
                batch_size=p["batch_size"],
                shuffle=False,
                collate_fn=flashvtg_collate,
                num_workers=0,
            )

            selectors = {
                "auroc": Selector("Val AUROC (%)", patience=patience, mode="max"),
                "bce": Selector("Val BCE (logits)", patience=patience, mode="min"),
            }
            history: list[dict] = []
            best_geq: dict[str, Any] = {"auroc": None, "bce": None}

            if last_path.exists():
                prior = ck.load(last_path, identity=identity, stage=mode)
                model.geq.load_state_dict(prior["geq"], strict=True)
                optimizer.load_state_dict(prior["optimizer"])
                selectors = {k: Selector.from_state(v) for k, v in prior["selectors"].items()}
                history = prior["history"]
                best_geq = prior["best_geq"]
                ck.restore_rng(prior["rng"], generator)
                print(f"Resumed training from epoch {len(history)}", flush=True)

            dump_json(
                run_dir / "config.json",
                {
                    "backbone": "flashvtg_gmr",
                    "baseline_checkpoint": manifest["baseline_checkpoint"],
                    "baseline_state_sha256": base_digest,
                    "baseline_val_auroc": base_val_auroc,
                    "protocol": p,
                    "training_queries": len(ds_train),
                    "validation_queries": len(ds_val),
                    "encoder_depth": model.depth,
                    "baseline_parameters": sum(par.numel() for par in model.base.parameters()),
                    "trainable_geq_parameters": sum(par.numel() for par in model.geq.parameters()),
                    "identity": identity,
                },
            )

            stop_requested: list[int] = []
            if threading.current_thread() is threading.main_thread():
                def _request_stop(signum, _frame):
                    stop_requested.append(signum)

                previous_handlers = {
                    sig: signal.signal(sig, _request_stop)
                    for sig in (signal.SIGTERM, signal.SIGINT)
                }

            for epoch in range(len(history) + 1, p["max_epochs"] + 1):
                if all(sel.stale >= patience for sel in selectors.values()):
                    break
                started = time.monotonic()
                model.train()
                if any(m.training for m in model.base.modules()):
                    raise RuntimeError("Frozen FlashVTG entered training mode")

                losses = []
                for batch_idx, (_, inputs, targets) in enumerate(train_loader):
                    if stop_requested:
                        return {"status": "interrupted", "epoch": epoch - 1}
                    optimizer.zero_grad(set_to_none=True)
                    logits = model.forward_geq_only(move_batch(inputs, device))
                    loss = F.binary_cross_entropy_with_logits(logits, targets["exist_label"].to(device))
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite GEQ BCE loss")
                    loss.backward()
                    if batch_idx == 0:
                        if any(par.grad is not None for par in model.base.parameters()):
                            raise RuntimeError("Frozen FlashVTG received gradients")
                        if not all(par.grad is not None for par in model.geq.parameters()):
                            raise RuntimeError("Missing GEQ gradients")
                    torch.nn.utils.clip_grad_norm_(
                        model.geq.parameters(), p["gradient_clip"], error_if_nonfinite=True
                    )
                    optimizer.step()
                    losses.append(loss.detach())

                if state_digest(model.base) != base_digest:
                    raise RuntimeError(f"Frozen FlashVTG parameters/buffers changed at epoch {epoch}")

                _, val_metrics = _evaluate_val_fast(model, val_loader, ds_val.data, val_base_windows, device)
                row = {
                    "epoch": epoch,
                    "loss": float(torch.stack(losses).mean().item()),
                    **val_metrics,
                    "seconds": round(time.monotonic() - started, 2),
                }
                current_weights = {k: v.detach().cpu().clone() for k, v in model.geq.state_dict().items()}
                for key, metric_name in (("auroc", "val_auroc_exact"), ("bce", "val_bce")):
                    decision = selectors[key].update(epoch, row[metric_name])
                    if decision["improved"]:
                        best_geq[key] = current_weights
                    row[f"{key}_improved"] = decision["improved"]
                    row[f"{key}_stale"] = decision["stale"]
                    row[f"{key}_best_epoch"] = decision["best_epoch"]

                history.append(row)
                ck.save(
                    last_path,
                    {
                        "identity": identity,
                        "stage": mode,
                        "epoch": epoch,
                        "geq": model.geq.state_dict(),
                        "best_geq": best_geq,
                        "optimizer": optimizer.state_dict(),
                        "selectors": {k: sel.state_dict() for k, sel in selectors.items()},
                        "history": history,
                        "rng": ck.rng_state(generator),
                        "baseline_sha256": base_sha,
                        "baseline_state_sha256": base_digest,
                    },
                )
                print(json.dumps(row), flush=True)
                if stop_requested:
                    return {"status": "interrupted", "epoch": epoch}

            last = ck.load(last_path, identity=identity, stage=mode)
            best_meta = {}
            for key, sel in selectors.items():
                best_ep = sel.best_epoch
                if best_ep < 1 or last["best_geq"][key] is None:
                    raise RuntimeError(f"No best checkpoint selected for {key}")
                ck.save(
                    best_paths[key],
                    {
                        "identity": identity,
                        "stage": mode,
                        "epoch": best_ep,
                        "selection_metric": sel.metric,
                        "selection_value": sel.best,
                        "geq": last["best_geq"][key],
                        "val": history[best_ep - 1],
                        "baseline_sha256": base_sha,
                        "baseline_state_sha256": base_digest,
                    },
                )
                best_meta[key] = {
                    "epoch": best_ep,
                    "metric": sel.metric,
                    "value": sel.best,
                    "sha256": sha256(best_paths[key]),
                }

            dump_json(run_dir / "history.json", history)
            done = {
                "identity": identity,
                "status": "complete",
                "completed_epoch": len(history),
                "stopped_when_both_stale": all(s.stale >= patience for s in selectors.values()),
                "test_used_for_selection": False,
                "baseline_sha256": base_sha,
                "baseline_state_sha256": base_digest,
                "best": best_meta,
            }
            dump_json(complete_path, done)
            print(
                f"DONE TRAIN flashvtg_gmr: AUROC best epoch={best_meta['auroc']['epoch']} "
                f"({best_meta['auroc']['value']:.2f}%), BCE best epoch={best_meta['bce']['epoch']} "
                f"({best_meta['bce']['value']:.4f}), total epochs={len(history)}",
                flush=True,
            )
            return done
        finally:
            model.close()
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)


def _load_selected_head(
    output: Path,
    criterion: str,
    *,
    published_head: bool,
    geq_ckpt: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if geq_ckpt is not None:
        head_path = Path(geq_ckpt).resolve()
        ckpt = ck.load(head_path, stage="frozen_flashvtg_baseline_geq")
        done = {
            "identity": ckpt.get("identity"),
            "baseline_sha256": ckpt.get("baseline_sha256"),
            "baseline_state_sha256": ckpt.get("baseline_state_sha256"),
            "best": {
                criterion: {
                    "epoch": ckpt.get("epoch"),
                    "metric": ckpt.get("selection_metric", "Val AUROC (%)"),
                    "value": ckpt.get("selection_value", 0.0),
                    "sha256": sha256(head_path),
                }
            },
        }
        return ckpt, done

    if published_head:
        done = PUBLISHED_FLASHVTG_META
        head_path = checkpoint_path("flashvtg", "flashvtg_geq", must_exist=True)
    else:
        done = read_json(output / "run/complete.json")
        head_path = output / "run" / f"best_{criterion}.pt"
    if sha256(head_path) != done["best"][criterion]["sha256"]:
        raise ValueError(f"GEQ checkpoint hash mismatch: {head_path}")
    ckpt = ck.load(head_path, identity=done["identity"], stage="frozen_flashvtg_baseline_geq")
    return ckpt, done


def score_flashvtg_exports(
    output: Path,
    criterion: str,
    baseline_checkpoint: dict[str, Any],
    done: dict[str, Any],
    split_data: dict[str, dict[str, Any]],
    *,
    verify: bool = False,
) -> dict[str, Any]:
    """Fit validation-only non-negative fusion & operating points and score all splits."""
    pred_root = output / f"eval_{criterion}" / "predictions"
    pred_root.mkdir(parents=True, exist_ok=True)

    _, p_val_base, y_val = aligned_predictions(split_data["val"]["baseline"], split_data["val"]["truth"])
    _, p_val_geq, _ = aligned_predictions(split_data["val"]["frozen_geq"], split_data["val"]["truth"])
    x_val = np.column_stack((logit_feature(p_val_base), logit_feature(p_val_geq)))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_rows = []
    for c_val in STAGE2_PROTOCOL["cv_grid_c"]:
        oof = np.zeros(len(y_val), dtype=float)
        r85_tnrs, r90_tnrs = [], []
        for tr_idx, va_idx in skf.split(x_val, y_val):
            w_fold = bounded_fit(x_val[tr_idx], y_val[tr_idx], c=c_val)
            p_tr = expit(x_val[tr_idx] @ w_fold[:2] + w_fold[2])
            p_va = expit(x_val[va_idx] @ w_fold[:2] + w_fold[2])
            oof[va_idx] = p_va
            wp_fold = fit(p_tr, y_val[tr_idx])
            r85_tnrs.append(float((~(p_va >= wp_fold.recall[85]["threshold"])[~y_val[va_idx]]).mean()))
            r90_tnrs.append(float((~(p_va >= wp_fold.recall[90]["threshold"])[~y_val[va_idx]]).mean()))
        cv_rows.append(
            {
                "C": c_val,
                "cv_log_loss": float(log_loss(y_val, oof)),
                "cv_auroc": 100.0 * float(roc_auc_score(y_val, oof)),
                "cv_r85_tnr": 100.0 * float(np.mean(r85_tnrs)),
                "cv_r90_tnr": 100.0 * float(np.mean(r90_tnrs)),
                "cv_r85_90_tnr": 50.0 * (float(np.mean(r85_tnrs)) + float(np.mean(r90_tnrs))),
            }
        )

    c_pub = STAGE2_PROTOCOL["fusion_c"]
    fusion_params = bounded_fit(x_val, y_val, c=c_pub)
    w_base, w_geq, intercept = [float(v) for v in fusion_params]
    p_val_fused = expit(x_val @ fusion_params[:2] + fusion_params[2])

    wp_base = fit(p_val_base, y_val)
    wp_geq = fit(p_val_geq, y_val)
    p_val_geq_platt = wp_geq.platt.predict_proba(logit_feature(p_val_geq))[:, 1]
    wp_geq_platt = fit(p_val_geq_platt, y_val)
    wp_fused = fit(p_val_fused, y_val)

    methods_meta = {
        "baseline": wp_base,
        "geq_replace": wp_geq,
        "geq_replace_platt": wp_geq_platt,
        "unigmr_stage2_fusion": wp_fused,
    }

    eval_rows: list[dict[str, Any]] = []
    rank3_rows: list[dict[str, Any]] = []
    ordered_eval_splits = [s for s in (*SPLITS_MAIN, *QUERY_STYLES) if s in split_data]
    for split in ordered_eval_splits:
        truth = split_data[split]["truth"]
        aligned_base, p_base, y = aligned_predictions(split_data[split]["baseline"], truth)
        _, p_geq, _ = aligned_predictions(split_data[split]["frozen_geq"], truth)
        x_sp = np.column_stack((logit_feature(p_base), logit_feature(p_geq)))
        p_geq_platt = wp_geq.platt.predict_proba(logit_feature(p_geq))[:, 1]
        p_fused = expit(x_sp @ fusion_params[:2] + fusion_params[2])

        fused_rows = [
            {
                **row,
                "pred_exist_score": float(pf),
                "pred_exist_logit": float(lf),
            }
            for row, pf, lf in zip(
                aligned_base,
                p_fused,
                x_sp @ fusion_params[:2] + fusion_params[2],
                strict=True,
            )
        ]
        dump_jsonl(pred_root / split / "unigmr_stage2_fusion.jsonl", fused_rows)

        loc = localization_scores(aligned_base, truth)
        closed, top1, top3 = loc
        map_val = split_data[split]["ret_base"]["mAP"]
        mr5_val = split_data[split]["ret_base"]["mR+@5"]
        mt = split_data[split]["multitarget"]

        prob_map = {
            "baseline": p_base,
            "geq_replace": p_geq,
            "geq_replace_platt": p_geq_platt,
            "unigmr_stage2_fusion": p_fused,
        }
        for mname, probs in prob_map.items():
            working_points = methods_meta[mname]
            op_scores = score(working_points, probs, y, loc)
            calibrated = working_points.platt.predict_proba(logit_feature(probs))[:, 1]
            rank3_rows.append(
                {
                    "split": split,
                    "method": mname,
                    "r85_gmiou3": 100.0 * float(np.where(probs >= working_points.recall[85]["threshold"], top3, closed).mean()),
                    "r90_gmiou3": 100.0 * float(np.where(probs >= working_points.recall[90]["threshold"], top3, closed).mean()),
                    "cal_gmiou3_auc": 100.0 * auc(calibrated, closed, top3),
                }
            )
            eval_rows.append(
                {
                    "backbone": "flashvtg_gmr",
                    "criterion": criterion,
                    "split": split,
                    "method": mname,
                    "mAP": map_val,
                    "Multi.AP": mt["Multi.AP"] if mt else None,
                    "Pred%": mt["Pred%"] if mt else None,
                    "mR+@5": mr5_val,
                    "N_Acc": round(op_scores["r85_tnr"], 2),
                    "G1": round(op_scores["r85_gmiou1"], 2),
                    "G_AUC": round(op_scores["cal_gmiou1_auc"], 2),
                    "auroc": 100.0 * float(roc_auc_score(y, probs)),
                    "bce": float(log_loss(y, np.clip(probs, 1e-6, 1 - 1e-6))),
                    "direct_gmiou1_at05": 100.0 * float(np.where(probs >= 0.5, top1, closed).mean()),
                    **op_scores,
                }
            )

    table3b_rows = [
        {
            "method": "Baseline" if r["method"] == "baseline" else "+ Stage-2",
            "key": r["method"],
            "N_Acc": r["N_Acc"],
            "G1": r["G1"],
            "G_AUC": r["G_AUC"],
        }
        for r in eval_rows
        if r["split"] == "test_full" and r["method"] in ("baseline", "unigmr_stage2_fusion")
    ]

    verification: dict[str, Any] = {"checked": 0, "passed": True, "max_diff": 0.0, "mismatches": []}
    if verify:
        if not table3b_rows:
            verification["passed"] = False
            verification["mismatches"].append({"error": "test_full split required for Table 3(b) verification"})
        else:
            by_key = {r["key"]: r for r in table3b_rows}
            for mkey, ref in PAPER_TABLE3B_REFERENCE.items():
                got = by_key[mkey]
                for metric, ref_val in ref.items():
                    got_val = got[metric]
                    diff = round(abs(got_val - ref_val), 4)
                    verification["checked"] += 1
                    verification["max_diff"] = max(verification["max_diff"], diff)
                    if diff > 0.02:
                        verification["passed"] = False
                        verification["mismatches"].append(
                            {"method": mkey, "metric": metric, "reproduced": got_val, "paper": ref_val, "diff": diff}
                        )

    out_eval = output / f"eval_{criterion}"
    write_csv(out_eval / "cv_sweep.csv", cv_rows)
    write_csv(out_eval / "results.csv", eval_rows)
    write_csv(out_eval / "gmiou3_results.csv", rank3_rows)
    if table3b_rows:
        write_csv(out_eval / "table3b_flashvtg.csv", table3b_rows)

    summary = {
        "table": "Table 3(b) (Non-DETR FlashVTG-GMR Stage-2 Transfer, Soccer-GMR Full-Decodable)",
        "backbone": "flashvtg_gmr",
        "criterion": criterion,
        "best_epoch": done["best"][criterion]["epoch"],
        "best_val_metric": done["best"][criterion],
        "baseline_checkpoint": baseline_checkpoint,
        "geq_checkpoint_sha256": done["best"][criterion]["sha256"],
        "fusion": {
            "C": c_pub,
            "constraint": "w_base >= 0, w_geq >= 0; intercept unrestricted",
            "w_base": w_base,
            "w_geq": w_geq,
            "intercept": intercept,
            "val_auroc_baseline": 100.0 * float(roc_auc_score(y_val, p_val_base)),
            "val_auroc_geq": 100.0 * float(roc_auc_score(y_val, p_val_geq)),
            "val_auroc_fused": 100.0 * float(roc_auc_score(y_val, p_val_fused)),
            "val_bce_baseline": float(log_loss(y_val, np.clip(p_val_base, 1e-6, 1 - 1e-6))),
            "val_bce_geq": float(log_loss(y_val, np.clip(p_val_geq, 1e-6, 1 - 1e-6))),
            "val_bce_fused": float(log_loss(y_val, np.clip(p_val_fused, 1e-6, 1 - 1e-6))),
        },
        "cv_sweep": cv_rows,
        "working_points": {k: wp.record() for k, wp in methods_meta.items()},
        "table3b": table3b_rows,
        "results": eval_rows,
        "verification": verification,
    }
    dump_json(out_eval / "summary.json", summary)

    md_lines = [
        f"# Table 3(b): FlashVTG-GMR + UniGMR Stage-2 (criterion={criterion})",
        "",
        f"- **Validation-fitted Non-Neg Fusion (C={c_pub})**: w_base={w_base:.4f}, w_geq={w_geq:.4f}, b={intercept:.4f}",
        "",
        "| Split | Method | mAP | M.AP | N-Acc | G@1 | G-AUC |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in eval_rows:
        if r["split"] in SPLITS_MAIN:
            md_lines.append(
                f"| {r['split']} | {r['method']} | {r['mAP']:.2f} | {r['Multi.AP']:.2f} | "
                f"{r['N_Acc']:.2f} | {r['G1']:.2f} | {r['G_AUC']:.2f} |"
            )
    (out_eval / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    if verify:
        status = "PASS" if verification["passed"] else "FAIL"
        print(
            f"[Table 3(b) FlashVTG Verify] {status}: checked {verification['checked']} cells, "
            f"max_diff={verification['max_diff']:.4f}",
            flush=True,
        )
        if not verification["passed"]:
            raise RuntimeError(f"FlashVTG Table 3(b) verification failed: {verification['mismatches']}")
    return summary


def run_flashvtg_eval(
    output_dir: str | Path | None = None,
    *,
    baseline_ckpt: str | Path | None = None,
    geq_ckpt: str | Path | None = None,
    flashvtg_cfg: str | Path | None = None,
    published_head: bool = True,
    criterion: str = "auroc",
    device: str = "cuda:0",
    splits: Sequence[str] | None = None,
    skip_existing: bool = False,
    verify: bool = False,
) -> dict[str, Any]:
    """Run live paired inference on FlashVTG-GMR + Stage-2 GEQ and report Table 3(b) metrics."""
    out = ensure_output_dir(output_dir, "flashvtg")
    eval_splits = tuple(splits) if splits is not None else ("val", "test_full")
    if "val" not in eval_splits:
        eval_splits = ("val", *eval_splits)

    ckpt_path = Path(baseline_ckpt).resolve() if baseline_ckpt is not None else checkpoint_path("flashvtg", "flashvtg_baseline", must_exist=True)
    cfg_path = Path(flashvtg_cfg).resolve() if flashvtg_cfg is not None else DEFAULT_FLASHVTG_CFG.resolve()
    inputs_file = out / "inputs.json"
    if inputs_file.is_file():
        manifest = read_json(inputs_file)
    else:
        manifest = _build_runtime_manifest(ckpt_path, cfg_path, eval_splits, check_features=False)
        dump_json(inputs_file, manifest)

    base_sha = sha256(ckpt_path)
    geq_state, done = _load_selected_head(out, criterion, published_head=published_head, geq_ckpt=Path(geq_ckpt) if geq_ckpt else None)

    pred_root = out / f"eval_{criterion}" / "predictions"
    pred_root.mkdir(parents=True, exist_ok=True)

    need_inference = [
        sp for sp in eval_splits
        if not (skip_existing and (pred_root / sp / "baseline.jsonl").is_file() and (pred_root / sp / "frozen_geq.jsonl").is_file())
    ]

    model: FrozenFlashVTGGEQ | None = None
    split_data: dict[str, dict[str, Any]] = {}
    try:
        if need_inference:
            ck.seed_all(STAGE2_PROTOCOL["seed"])
            base, _, _ = build_flashvtg_base(ckpt_path, cfg_path, device)
            model = FrozenFlashVTGGEQ(base).to(device)
            base_digest = state_digest(model.base)
            if geq_state["baseline_sha256"] != base_sha or geq_state["baseline_state_sha256"] != base_digest:
                raise ValueError("GEQ head was trained on a different frozen FlashVTG checkpoint")
            model.geq.load_state_dict(geq_state["geq"], strict=True)
            model.eval()

        for split in eval_splits:
            entry = manifest["datasets"].get(split)
            if entry is None:
                lpath = label_path(split)
                froot = feature_root(split)
                entry = {"path": str(lpath), "sha256": sha256(lpath), "feature_root": str(froot)}
            sdir = pred_root / split
            truth = read_jsonl(entry["path"])
            if split not in need_inference:
                base_rows = read_jsonl(sdir / "baseline.jsonl")
                geq_rows = read_jsonl(sdir / "frozen_geq.jsonl")
            else:
                assert model is not None
                ds = FlashVTGSoccerDataset(
                    Path(entry["path"]),
                    Path(entry["feature_root"]),
                    max_video_tokens=STAGE2_PROTOCOL["max_video_tokens"],
                    max_text_tokens=STAGE2_PROTOCOL["max_text_tokens"],
                    preload=False,
                )
                base_rows, geq_rows = [], []
                with torch.no_grad():
                    for idx in range(len(ds)):
                        metas, s_in, s_tg = flashvtg_collate([ds[idx]])
                        wrapped = model(move_batch(s_in, device), targets=s_tg)
                        windows = export_flashvtg_windows(wrapped["native_output"], metas[0])
                        base_logit = float(wrapped["base_exist_logit"][0].item())
                        geq_logit = float(wrapped["geq_logit"][0].item())
                        base_rows.append(build_prediction_row(metas[0], windows, base_logit))
                        geq_rows.append(build_prediction_row(metas[0], windows, geq_logit))
                dump_jsonl(sdir / "baseline.jsonl", base_rows)
                dump_jsonl(sdir / "frozen_geq.jsonl", geq_rows)

            if [r["qid"] for r in base_rows] != [r["qid"] for r in truth]:
                raise RuntimeError(f"QID alignment mismatch on {split}")
            if any(a["pred_relevant_windows"] != b["pred_relevant_windows"] for a, b in zip(base_rows, geq_rows)):
                raise RuntimeError(f"Localization parity violated on {split}")

            ret_base = retrieval_scores(base_rows, truth)
            ret_geq = retrieval_scores(geq_rows, truth)
            for inv_key in ("mAP", "mR+@5", "G-mIoU@1 oracle", "G-mIoU@3 oracle"):
                if ret_base[inv_key] != ret_geq[inv_key]:
                    raise RuntimeError(f"Localization metric {inv_key} changed on {split}")
            mt = multitarget_scores(base_rows, truth) if split in SPLITS_MAIN else None
            dump_json(
                sdir / "metrics.json",
                {
                    "backbone": "flashvtg_gmr",
                    "split": split,
                    "queries": len(truth),
                    "baseline_sha256": base_sha,
                    "geq_sha256": done["best"][criterion]["sha256"],
                    "labels_sha256": entry["sha256"],
                    "exact_localization_parity": True,
                    "baseline": ret_base,
                    "frozen_geq": ret_geq,
                    "multitarget": mt,
                },
            )
            split_data[split] = {
                "truth": truth,
                "baseline": base_rows,
                "frozen_geq": geq_rows,
                "ret_base": ret_base,
                "multitarget": mt,
            }
            print(
                f"[FlashVTG] {split:14s}: n={len(truth):4d} | mAP={ret_base['mAP']:.2f} | "
                f"AUROC Base={ret_base['AUROC']:.2f} -> GEQ={ret_geq['AUROC']:.2f}",
                flush=True,
            )
    finally:
        if model is not None:
            model.close()

    return score_flashvtg_exports(
        out,
        criterion,
        manifest["baseline_checkpoint"],
        done,
        split_data,
        verify=verify,
    )


def run_flashvtg_replay(
    output_dir: str | Path | None = None,
    *,
    recorded_root: str | Path | None = None,
    splits: Sequence[str] | None = None,
    verify: bool = False,
) -> dict[str, Any]:
    """Replay Table 3(b) and query-style metrics directly from archived FlashVTG predictions (CPU-only)."""
    out = ensure_output_dir(output_dir, "flashvtg_replay")
    rec_root = Path(recorded_root).expanduser().resolve() if recorded_root is not None else get_recorded_dir()
    eval_splits = tuple(splits) if splits is not None else ALL_EVAL_SPLITS
    if "val" not in eval_splits:
        eval_splits = ("val", *eval_splits)

    done = PUBLISHED_FLASHVTG_META
    baseline_checkpoint = {
        "path": "checkpoints/flashvtg/baseline.ckpt",
        "sha256": done["baseline_sha256"],
    }
    split_data: dict[str, dict[str, Any]] = {}
    for split in eval_splits:
        lpath = label_path(split)
        if split in SOCCER_SPLITS_REFERENCE and sha256(lpath) != SOCCER_SPLITS_REFERENCE[split]["sha256"]:
            raise ValueError(f"Label SHA-256 mismatch on {split}")
        truth = read_jsonl(lpath)
        preds: dict[str, list[dict]] = {}
        for name in ("baseline", "frozen_geq"):
            rel = f"flashvtg/predictions/{split}/{name}.jsonl"
            path = rec_root / rel
            if not path.is_file():
                raise FileNotFoundError(f"Archived FlashVTG prediction not found: {path}")
            expected_sha = PUBLISHED_PREDICTION_SHA256.get(rel)
            if expected_sha is not None and sha256(path) != expected_sha:
                raise ValueError(f"Archived prediction SHA-256 mismatch: {path}")
            preds[name], _, _ = aligned_predictions(read_jsonl(path), truth)
        if any(a["pred_relevant_windows"] != b["pred_relevant_windows"] for a, b in zip(preds["baseline"], preds["frozen_geq"], strict=True)):
            raise ValueError(f"Archived FlashVTG proposals differ on {split}")
        split_data[split] = {
            "truth": truth,
            **preds,
            "ret_base": retrieval_scores(preds["baseline"], truth),
            "multitarget": multitarget_scores(preds["baseline"], truth) if split in SPLITS_MAIN else None,
        }
    return score_flashvtg_exports(out, "auroc", baseline_checkpoint, done, split_data, verify=verify)


@torch.no_grad()
def run_flashvtg_benchmark(
    output_dir: str | Path | None = None,
    *,
    baseline_ckpt: str | Path | None = None,
    geq_ckpt: str | Path | None = None,
    flashvtg_cfg: str | Path | None = None,
    published_head: bool = True,
    criterion: str = "auroc",
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Measure single-GPU batch_size=1 inference latency for FlashVTG Baseline vs +Stage-2 GEQ."""
    out = ensure_output_dir(output_dir, "flashvtg")
    ckpt_path = Path(baseline_ckpt).resolve() if baseline_ckpt is not None else checkpoint_path("flashvtg", "flashvtg_baseline", must_exist=True)
    cfg_path = Path(flashvtg_cfg).resolve() if flashvtg_cfg is not None else DEFAULT_FLASHVTG_CFG.resolve()
    base_sha = sha256(ckpt_path)

    base, _, _ = build_flashvtg_base(ckpt_path, cfg_path, device)
    model = FrozenFlashVTGGEQ(base).to(device)
    try:
        geq_state, _ = _load_selected_head(out, criterion, published_head=published_head, geq_ckpt=Path(geq_ckpt) if geq_ckpt else None)
        if geq_state["baseline_sha256"] != base_sha or geq_state["baseline_state_sha256"] != state_digest(base):
            raise ValueError("GEQ head was trained on a different frozen FlashVTG checkpoint")
        model.geq.load_state_dict(geq_state["geq"], strict=True)
        model.eval()

        ds = FlashVTGSoccerDataset(label_path("test_full"), feature_root("test_full"), preload=False)
        indices = np.linspace(0, len(ds) - 1, 120, dtype=int)
        samples = []
        for idx in indices:
            _, s_in, s_tg = flashvtg_collate([ds[int(idx)]])
            samples.append((move_batch(s_in, device), s_tg))

        timings: dict[str, Any] = {}
        for name, fn, mod in (
            ("baseline", lambda x, t: model.base(**x, targets=t), model.base),
            ("frozen_geq", lambda x, t: model(x, targets=t), model),
        ):
            durations = []
            for i, (s_in, s_tg) in enumerate(samples):
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn(s_in, s_tg)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                if i >= 20:
                    durations.append((time.perf_counter() - t0) * 1000.0)
            timings[name] = {
                "parameters": sum(p.numel() for p in mod.parameters()),
                "latency_ms_mean": round(mean(durations), 3),
                "latency_ms_median": round(median(durations), 3),
            }

        result = {
            "backbone": "flashvtg_gmr",
            "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu",
            "batch_size": 1,
            "warmup_queries": 20,
            "timed_queries": 100,
            "split": "test_full",
            **timings,
        }
        dump_json(out / "latency.json", result)
        print(f"BENCHMARK PASS: {json.dumps(result)}", flush=True)
        return result
    finally:
        model.close()


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "smoke", "train", "eval", "test", "replay", "benchmark", "all"))
    parser.add_argument("--baseline-ckpt", type=Path, default=None)
    parser.add_argument("--geq-ckpt", type=Path, default=None)
    parser.add_argument("--flashvtg-cfg", type=Path, default=DEFAULT_FLASHVTG_CFG)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--criterion", choices=("auroc", "bce"), default="auroc")
    parser.add_argument("--published-head", action="store_true", help="Use published checkpoints/flashvtg/best_auroc.pt")
    parser.add_argument("--all-splits", action="store_true", help="Evaluate all 7 splits (val/Standard/Full/4 styles)")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--verify", action="store_true", help="Verify Table 3(b) metrics against reference")
    args = parser.parse_args(argv)

    if args.published_head and (args.criterion != "auroc" or args.action in ("train", "all")):
        parser.error("--published-head requires --criterion auroc and an action other than train/all")
    if args.action == "replay" and args.criterion != "auroc":
        parser.error("Archived FlashVTG predictions use the AUROC-selected head")

    torch.set_num_threads(2)
    splits = ALL_EVAL_SPLITS if args.all_splits else ("val", "test_full")

    if args.action == "prepare":
        run_flashvtg_prepare(
            args.output,
            baseline_ckpt=args.baseline_ckpt,
            flashvtg_cfg=args.flashvtg_cfg,
            published_head=args.published_head,
        )
    elif args.action == "smoke":
        run_flashvtg_smoke(
            args.output,
            baseline_ckpt=args.baseline_ckpt,
            flashvtg_cfg=args.flashvtg_cfg,
            device=args.device,
        )
    elif args.action == "train":
        run_flashvtg_train(
            args.output,
            baseline_ckpt=args.baseline_ckpt,
            flashvtg_cfg=args.flashvtg_cfg,
            device=args.device,
        )
    elif args.action in ("eval", "test"):
        run_flashvtg_eval(
            args.output,
            baseline_ckpt=args.baseline_ckpt,
            geq_ckpt=args.geq_ckpt,
            flashvtg_cfg=args.flashvtg_cfg,
            published_head=args.published_head or args.geq_ckpt is None and not (args.output and (args.output / "run/complete.json").is_file()),
            criterion=args.criterion,
            device=args.device,
            splits=splits,
            skip_existing=args.skip_existing,
            verify=args.verify,
        )
    elif args.action == "replay":
        run_flashvtg_replay(args.output, splits=ALL_EVAL_SPLITS if args.all_splits else ("val", "test_full"), verify=args.verify)
    elif args.action == "benchmark":
        run_flashvtg_benchmark(
            args.output,
            baseline_ckpt=args.baseline_ckpt,
            geq_ckpt=args.geq_ckpt,
            flashvtg_cfg=args.flashvtg_cfg,
            published_head=args.published_head or (args.geq_ckpt is None and not (args.output and (args.output / "run/complete.json").is_file())),
            criterion=args.criterion,
            device=args.device,
        )
    elif args.action == "all":
        run_flashvtg_prepare(args.output, baseline_ckpt=args.baseline_ckpt, flashvtg_cfg=args.flashvtg_cfg)
        run_flashvtg_smoke(args.output, baseline_ckpt=args.baseline_ckpt, flashvtg_cfg=args.flashvtg_cfg, device=args.device)
        run_flashvtg_train(args.output, baseline_ckpt=args.baseline_ckpt, flashvtg_cfg=args.flashvtg_cfg, device=args.device)
        run_flashvtg_eval(
            args.output,
            baseline_ckpt=args.baseline_ckpt,
            flashvtg_cfg=args.flashvtg_cfg,
            published_head=False,
            criterion=args.criterion,
            device=args.device,
            splits=ALL_EVAL_SPLITS,
            verify=args.verify,
        )
        run_flashvtg_benchmark(
            args.output,
            baseline_ckpt=args.baseline_ckpt,
            flashvtg_cfg=args.flashvtg_cfg,
            published_head=False,
            criterion=args.criterion,
            device=args.device,
        )


if __name__ == "__main__":
    main()
