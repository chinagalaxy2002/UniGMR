#!/usr/bin/env python3
"""Isolated Stage-2 Frozen GEQ + Non-Negative Calibrated Fusion for FlashVTG-GMR.

Strictly follows the UniGMR Stage-2 protocol (UniGMR ICME submission):
  - Stage-1 FlashVTG-GMR baseline checkpoint is strictly frozen (eval mode,
    requires_grad=False, SHA256 state-digest verified every epoch).
  - Stage-2 trains the exact GlobalEventQueryHead from `soccergmr.geq` over
    FlashVTG's projected text tokens (`input_txt_proj`) and 3-layer multimodal
    encoder memories (`transformer.encoder.layers`, 2.11M trainable params).
  - Optimizer & schedule: AdamW (lr=3e-5, wd=1e-4), batch_size=8, grad_clip=0.1,
    BCEWithLogitsLoss, seed=2023, max_epochs=200, patience=20, selected strictly
    by validation AUROC (also tracking validation BCE in parallel).
  - Local-global fusion: validation-fitted 3-parameter non-negative L2 logistic
    regression (w_base >= 0, w_geq >= 0, C=0.01) combining frozen native
    `exist_head` logits and frozen-backbone GEQ logits.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Read-only repository imports (no existing files are modified)
# ---------------------------------------------------------------------------
from common import ASSETS, ROOT as REPO_ROOT, RESULTS, feature_root, label, output_dir, rows

GMR_ROOT = Path(os.environ.get("FLASHVTG_GMR_ROOT", REPO_ROOT / "external/generalized-moment-retrieval")).expanduser().resolve()


for path in (
    REPO_ROOT / "src",
    REPO_ROOT / "experiments/geq_operating_points_20261119",
    REPO_ROOT / "reproduction/drive_clean_reproduction_20261114/scripts",
    GMR_ROOT,
):
    s = str(path)
    if s not in sys.path:
        sys.path.insert(0, s)


from soccergmr import checkpoint as ck  # noqa: E402
from soccergmr.evaluation import compute_orc_gap  # noqa: E402
from soccergmr.evaluation.official.metrics import (  # noqa: E402
    compute_gmr_cls,
    compute_mAP,
    compute_mR_plus,
    compute_temporal_iou_batch_cross,
)
from soccergmr.geq import GlobalEventQueryHead  # noqa: E402
from soccergmr.io import dump_json, dump_jsonl, fingerprint, read_json, read_jsonl, sha256  # noqa: E402
from soccergmr.selection import Selector  # noqa: E402
from evaluate_reorganized_tables import triplet  # noqa: E402
from metrics import aligned_predictions, auc, fit, localization_scores, logit_feature, score  # noqa: E402

# ---------------------------------------------------------------------------
# Pinned authoritative inputs (matching the ICME paper inputs.json)
# ---------------------------------------------------------------------------
DEFAULT_BASELINE_CKPT = ASSETS / "checkpoints/flashvtg/baseline.ckpt"
DEFAULT_FLASHVTG_CFG = REPO_ROOT / "configs/flashvtg/model.py"
REFERENCE_INPUTS_CSV = RESULTS / "data_splits.csv"
PUBLISHED_RUN = RESULTS / "flashvtg/complete.json"

SPLITS_MAIN = ("test_standard", "test_full")
STYLES = ("question", "noun_phrase", "keyword", "verbose")
ALL_EVAL_SPLITS = ("val", *SPLITS_MAIN, *STYLES)

# Paper Stage-2 hyperparameters (UniGMR ICME Table VI & run.py)
STAGE2_PROTOCOL = {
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
    "max_video_tokens": 128,  # Covers Full-Decodable (max_vlen=104) without silent truncation
    "max_text_tokens": 40,    # Exact max_q_l used during FlashVTG-GMR training
    "clip_length": 2.0,
    "nms_thd": 0.7,
    "nms_type": "normal",
    "max_before_nms": 50,
    "max_after_nms": 10,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def l2_normalize(array: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    return array / (np.linalg.norm(array, axis=-1, keepdims=True) + eps)


def state_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def bounded_logistic_fit(features: np.ndarray, target: np.ndarray, c: float) -> np.ndarray:
    """Exact non-negative L2-regularized logistic regression (fusion_nonnegative.py)."""
    y = target.astype(float)

    def objective(parameters: np.ndarray):
        weights, intercept = parameters[:2], parameters[2]
        logit = features @ weights + intercept
        residual = expit(logit) - y
        loss = np.sum(np.logaddexp(0.0, logit) - y * logit) + float(weights @ weights) / (2.0 * c)
        gradient = np.r_[features.T @ residual + weights / c, residual.sum()]
        return loss, gradient

    result = minimize(
        objective,
        np.zeros(3),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, None), (0.0, None), (None, None)],
        options={"ftol": 1e-14, "gtol": 1e-9},
    )
    if not result.success or not np.isfinite(result.x).all() or np.any(result.x[:2] < 0):
        raise RuntimeError(f"Non-negative fusion did not converge: {result.message}")
    return result.x


# ---------------------------------------------------------------------------
# Dataset (matches FlashVTG feature order slowfast+clip+tef, preloaded in RAM)
# ---------------------------------------------------------------------------
class FlashVTGSoccerDataset(Dataset):
    """Preloaded Soccer-GMR dataset aligned with FlashVTG training preprocessing."""

    def __init__(
        self,
        label_path: Path,
        feature_root: Path,
        max_video_tokens: int = 128,
        max_text_tokens: int = 40,
        preload: bool = True,
    ):
        self.path = Path(label_path).resolve()
        self.feature_root = Path(feature_root).resolve()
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
        vid_feat = np.concatenate([l2_normalize(sf[:length]), l2_normalize(cl[:length])], axis=-1)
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
        query = torch.from_numpy(l2_normalize(query))
        exist = 1.0 if len(row.get("relevant_windows", [])) > 0 else 0.0
        return {
            "meta": row,
            "video": video,
            "query": query,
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


def move_batch(value, device: str):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: move_batch(v, device) for k, v in value.items()}
    return value


# ---------------------------------------------------------------------------
# Frozen FlashVTG + GEQ Wrapper (exact GlobalEventQueryHead from soccergmr.geq)
# ---------------------------------------------------------------------------
class FrozenFlashVTGGEQ(nn.Module):
    """Freezes FlashVTG-GMR completely and attaches GlobalEventQueryHead.

    Hooks:
      - `base.input_txt_proj` -> projected text tokens (B, L_q, 256)
      - `base.transformer.encoder.layers[0..L_enc-1]` -> multi-layer encoder
        video memories (B, L_vid, 256), depth = 3 (2,108,929 trainable params).

    Supports:
      - `forward_geq_only(inputs)` for batch_size >= 1 training under
        `torch.no_grad()` on the strictly frozen encoder (bit-equivalent to
        bs=1 native hooked forward because FlashVTG has zero BatchNorm and
        stays in eval mode).
      - `forward(inputs, targets)` at batch_size == 1 running the exact
        unmodified native `self.base(**inputs, targets=targets)` forward pass
        with forward hooks for 100% localization parity.
    """

    def __init__(self, base: nn.Module):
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

    def _capture_text(self, module, args, output):
        if self._context is not None and "text" not in self._context:
            self._context["text"] = output.detach().clone()

    def _capture_video(self, module, args, output):
        if self._context is not None:
            # FlashVTG TransformerEncoderLayer outputs (L_vid, B, d).
            # Clone immediately so downstream in-place ops in `self.pyramid`
            # cannot mutate the captured final encoder layer memory.
            self._context["video"].append(output.detach().clone().transpose(0, 1))

    @torch.no_grad()
    def extract_frozen_evidence(self, inputs: dict) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run FlashVTG's exact frozen multimodal encoder for arbitrary batch size."""
        base = self.base
        if any(m.training for m in base.modules()):
            raise RuntimeError("Frozen FlashVTG entered training mode")

        src_vid = inputs["src_vid"]
        src_vid_mask = inputs["src_vid_mask"]
        src_txt = inputs["src_txt"]
        src_txt_mask = inputs["src_txt_mask"]

        context = {"video": []}
        self._context = context
        try:
            proj_vid = base.input_vid_proj(src_vid)
            proj_txt = base.input_txt_proj(src_txt)  # captured by _capture_text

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

            # Triggers _capture_video on each of transformer.encoder.layers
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
        """Full native eval forward (bs=1) with hooks for exact localization parity."""
        if self._context is not None:
            raise RuntimeError("Reentrant GEQ forward")
        context = {"video": []}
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
        for h in self._handles:
            h.remove()
        self._handles.clear()


# ---------------------------------------------------------------------------
# Model Construction & Continuous-Timestamp NMS Export
# ---------------------------------------------------------------------------
def build_flashvtg_base(ckpt_path: Path, cfg_path: Path, device: str):
    import nncore
    from models.flash_vtg_gmr.model import build_model1

    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    opt_raw = saved["opt"]
    opt_dict = vars(opt_raw).copy() if not isinstance(opt_raw, dict) else copy.deepcopy(opt_raw)
    opt_dict["config"] = str(cfg_path.resolve())
    opt_dict["cfg"] = nncore.Config.from_file(str(cfg_path.resolve()))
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
    """Export continuous-timestamp NMS=0.7 windows from frozen FlashVTG `_out['boundary']`.

    Preserves pure localization scores (before existence gating) so Stage-2
    existence verification never alters localization mAP, Multi.AP, or Pred%.
    """
    import nncore
    from nncore.ops import temporal_iou

    boundary = native_output["_out"]["boundary"].detach().cpu().clone()
    duration = float(meta["duration"])
    boundary[:, :2] = boundary[:, :2].clamp(min=0.0, max=duration)
    raw_windows = [
        [round(float(row[0]), 4), round(float(row[1]), 4), float(row[2])]
        for row in boundary.tolist()
    ]
    # Adapted from the MIT-licensed Soccer-GMR FlashVTG inference exporter.
    boundary = torch.tensor(raw_windows, dtype=boundary.dtype).reshape(-1, 3)
    for index in range(boundary.size(0)):
        best = boundary[index:, -1].argmax(dim=0)
        boundary = nncore.swap_element(boundary, index, best + index)
        iou = temporal_iou(boundary[index, None, :-1], boundary[index + 1:, :-1])[0]
        boundary[index + 1:, -1][iou >= STAGE2_PROTOCOL["nms_thd"]] = 0
    order = boundary[:, -1].sort(descending=True).indices
    return boundary[order[:STAGE2_PROTOCOL["max_after_nms"]]].tolist()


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
    res = {
        "mAP": compute_mAP(predictions, truth, num_workers=1)["mAP"],
        "AUROC": compute_gmr_cls(predictions, truth)["AUROC"],
        "mR+@5": compute_mR_plus(predictions, truth, k_list=(5,))["mR+@5"],
    }
    for rank in (1, 3):
        for name, value in triplet(predictions, truth, rank).items():
            res[f"G-mIoU@{rank} {name}"] = value
    return res


# ---------------------------------------------------------------------------
# Subcommand 1: prepare
# ---------------------------------------------------------------------------
def cmd_prepare(args):
    ckpt_path = args.baseline_ckpt.resolve()
    cfg_path = args.flashvtg_cfg.resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Baseline checkpoint not found: {ckpt_path}")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"FlashVTG config not found: {cfg_path}")

    datasets = {}
    vid_sets = {}
    for entry in rows(REFERENCE_INPUTS_CSV):
        split = entry["split"]
        lpath = label(split)
        froot = feature_root(split)
        if sha256(lpath) != entry["sha256"]:
            raise ValueError(f"Dataset SHA-256 mismatch against the split manifest for {split}: {lpath}")
        ds = FlashVTGSoccerDataset(
            lpath,
            froot,
            max_video_tokens=STAGE2_PROTOCOL["max_video_tokens"],
            max_text_tokens=STAGE2_PROTOCOL["max_text_tokens"],
            preload=False,
        )
        missing = [str(p) for row in ds.data for p in ds.feature_paths(row) if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"{split}: {len(missing)} missing features, e.g. {missing[:3]}")
        if len(ds) != int(entry["queries"]):
            raise ValueError(f"{split}: expected {entry['queries']} queries, got {len(ds)}")
        datasets[split] = {
            "path": str(lpath),
            "sha256": entry["sha256"],
            "feature_root": str(froot),
            "queries": len(ds),
            "positives": sum(bool(r["relevant_windows"]) for r in ds.data),
            "negatives": sum(not r["relevant_windows"] for r in ds.data),
        }
        vid_sets[split] = {Path(r["vid"]).stem for r in ds.data}

    for left, rights in (("stage2_train", ("val", *SPLITS_MAIN)), ("val", SPLITS_MAIN)):
        for right in rights:
            overlap = vid_sets[left] & vid_sets[right]
            if overlap:
                raise ValueError(f"Video leakage between {left} and {right}: {sorted(overlap)[:3]}")

    baseline_sha = sha256(ckpt_path)
    if args.published_head and baseline_sha != read_json(PUBLISHED_RUN)["baseline_sha256"]:
        raise ValueError("The published head requires the paper's FlashVTG baseline checkpoint")

    manifest = {
        "backbone": "flashvtg_gmr",
        "baseline_checkpoint": {
            "path": str(ckpt_path),
            "sha256": baseline_sha,
            "size_bytes": ckpt_path.stat().st_size,
        },
        "flashvtg_config": {
            "path": str(cfg_path),
            "sha256": sha256(cfg_path),
        },
        "split_manifest_sha256": sha256(REFERENCE_INPUTS_CSV),
        "protocol": STAGE2_PROTOCOL,
        "datasets": datasets,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    dump_json(args.output / "inputs.json", manifest)
    print(
        f"PREPARE PASS: verified FlashVTG baseline {manifest['baseline_checkpoint']['sha256'][:12]} "
        f"and {len(datasets)} pinned splits (zero train/val/test video overlap).",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Subcommand 2: smoke
# ---------------------------------------------------------------------------
def cmd_smoke(args):
    manifest = read_json(args.output / "inputs.json")
    device = args.device
    ck.seed_all(STAGE2_PROTOCOL["seed"])

    ckpt_path = Path(manifest["baseline_checkpoint"]["path"])
    if sha256(ckpt_path) != manifest["baseline_checkpoint"]["sha256"]:
        raise ValueError("Baseline checkpoint SHA256 mismatch")

    base, _, _ = build_flashvtg_base(ckpt_path, Path(manifest["flashvtg_config"]["path"]), device)
    model = FrozenFlashVTGGEQ(base).to(device)
    base_digest = state_digest(model.base)
    geq_digest = state_digest(model.geq)

    # 1. Verify bs=8 frozen encoder matches bs=1 native hooked forward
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
        # Also verify native forward with hooks
        with torch.no_grad():
            ctx = {"video": []}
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
        assert float((txt_s - ctx["text"]).abs().max().item()) == 0.0
        for l_idx in range(model.depth):
            assert float((vid_s[l_idx] - ctx["video"][l_idx]).abs().max().item()) == 0.0
    if max_txt_diff > 1e-4 or max_vid_diff > 1e-4:
        raise RuntimeError(f"Batched vs native encoder mismatch: txt={max_txt_diff}, vid={max_vid_diff}")

    # 2. Verify one optimizer step updates ONLY GEQ and never touches frozen FlashVTG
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

    # 3. Verify localization parity across all splits (including vlen > 75 on test_full!)
    model.eval()
    for split in ALL_EVAL_SPLITS:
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
        w_base = export_flashvtg_windows(native_only, metas[0])
        w_geq = export_flashvtg_windows(wrapped["native_output"], metas[0])
        if w_base != w_geq:
            raise RuntimeError(f"Exported windows changed on {split}")

    print(
        f"SMOKE PASS flashvtg_gmr (depth={model.depth}, "
        f"base={sum(p.numel() for p in model.base.parameters())/1e6:.2f}M, "
        f"geq={sum(p.numel() for p in model.geq.parameters())/1e6:.2f}M): "
        f"BCE={loss.item():.6f}, max_enc_diff=({max_txt_diff:.2e}, {max_vid_diff:.2e}), "
        f"frozen state, gradients, and 7-split localization parity confirmed.",
        flush=True,
    )
    model.close()


# ---------------------------------------------------------------------------
# Subcommand 3: train (dual tracking: Val AUROC primary + Val BCE secondary)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_val_fast(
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


def cmd_train(args):
    manifest = read_json(args.output / "inputs.json")
    device = args.device
    run_dir = args.output / "run"
    run_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(manifest["baseline_checkpoint"]["path"])
    base_sha = manifest["baseline_checkpoint"]["sha256"]
    if sha256(ckpt_path) != base_sha:
        raise ValueError("Baseline checkpoint SHA256 mismatch")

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
                print(f"Training already complete in {run_dir} (AUROC best epoch={done['best']['auroc']['epoch']})", flush=True)
                model.close()
                return
            raise ValueError(f"Existing completed run has a different identity: {run_dir}")

        # Precompute immutable frozen FlashVTG validation windows once (bs=1 native eval)
        val_base_windows = {}
        val_base_logits = []
        val_labels = []
        model.eval()
        with torch.no_grad():
            for idx in range(len(ds_val)):
                metas, s_in, s_tg = flashvtg_collate([ds_val[idx]])
                out = model.base(**move_batch(s_in, device), targets=s_tg)
                val_base_windows[metas[0]["qid"]] = export_flashvtg_windows(out, metas[0])
                val_base_logits.append(float(out["pred_exist_logits"].reshape(-1)[0].item()))
                val_labels.append(float(s_tg["exist_label"][0].item()))
        base_val_auroc = 100.0 * float(roc_auc_score(val_labels, val_base_logits))
        print(f"Frozen FlashVTG Baseline Val AUROC: {base_val_auroc:.2f}% (465 queries)", flush=True)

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
        history = []
        best_geq = {"auroc": None, "bce": None}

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

        print(
            f"TRAIN flashvtg_gmr Frozen-GEQ (depth={model.depth}, "
            f"trainable={sum(par.numel() for par in model.geq.parameters()):,}, "
            f"train={len(ds_train)}, val={len(ds_val)}, patience={patience})",
            flush=True,
        )

        for epoch in range(len(history) + 1, p["max_epochs"] + 1):
            if all(sel.stale >= patience for sel in selectors.values()):
                break
            started = time.monotonic()
            model.train()
            if any(m.training for m in model.base.modules()):
                raise RuntimeError("Frozen FlashVTG entered training mode")

            losses = []
            for batch_idx, (_, inputs, targets) in enumerate(train_loader):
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

            _, val_metrics = evaluate_val_fast(model, val_loader, ds_val.data, val_base_windows, device)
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
        dump_json(
            complete_path,
            {
                "identity": identity,
                "status": "complete",
                "completed_epoch": len(history),
                "stopped_when_both_stale": all(s.stale >= patience for s in selectors.values()),
                "test_used_for_selection": False,
                "baseline_sha256": base_sha,
                "baseline_state_sha256": base_digest,
                "best": best_meta,
            },
        )
        print(
            f"DONE TRAIN flashvtg_gmr: AUROC best epoch={best_meta['auroc']['epoch']} "
            f"({best_meta['auroc']['value']:.2f}%), BCE best epoch={best_meta['bce']['epoch']} "
            f"({best_meta['bce']['value']:.4f}), total epochs={len(history)}",
            flush=True,
        )
        model.close()


# ---------------------------------------------------------------------------
# Subcommand 4: test + non-negative fusion + operating points + report
# ---------------------------------------------------------------------------
@torch.no_grad()
def selected_head(args, criterion):
    if args.published_head:
        record_path = PUBLISHED_RUN
        head_path = ASSETS / "checkpoints/flashvtg/best_auroc.pt"
    else:
        record_path = args.output / "run/complete.json"
        head_path = args.output / "run" / f"best_{criterion}.pt"
    done = read_json(record_path)
    if sha256(head_path) != done["best"][criterion]["sha256"]:
        raise ValueError(f"GEQ checkpoint hash mismatch: {head_path}")
    checkpoint = ck.load(head_path, identity=done["identity"], stage="frozen_flashvtg_baseline_geq")
    return checkpoint, done


def evaluate_all_splits(args):
    manifest = read_json(args.output / "inputs.json")
    device = args.device
    criterion = args.criterion

    ckpt_path = Path(manifest["baseline_checkpoint"]["path"])
    base_sha = manifest["baseline_checkpoint"]["sha256"]
    if sha256(ckpt_path) != base_sha:
        raise ValueError("Baseline checkpoint SHA256 mismatch")

    ck.seed_all(STAGE2_PROTOCOL["seed"])
    base, _, _ = build_flashvtg_base(ckpt_path, Path(manifest["flashvtg_config"]["path"]), device)
    model = FrozenFlashVTGGEQ(base).to(device)
    base_digest = state_digest(model.base)

    geq_ckpt, done = selected_head(args, args.criterion)
    if geq_ckpt["baseline_sha256"] != base_sha or geq_ckpt["baseline_state_sha256"] != base_digest:
        raise ValueError("GEQ head was trained on a different frozen FlashVTG checkpoint")
    model.geq.load_state_dict(geq_ckpt["geq"], strict=True)
    model.eval()

    pred_root = args.output / f"eval_{criterion}" / "predictions"
    pred_root.mkdir(parents=True, exist_ok=True)

    # 1. Paired native vs Frozen-GEQ inference across all 7 splits (bs=1 exact parity)
    split_data: dict[str, dict] = {}
    for split in ALL_EVAL_SPLITS:
        entry = manifest["datasets"][split]
        if sha256(entry["path"]) != entry["sha256"]:
            raise ValueError(f"Label hash changed for {split}")
        ds = FlashVTGSoccerDataset(
            Path(entry["path"]),
            Path(entry["feature_root"]),
            max_video_tokens=STAGE2_PROTOCOL["max_video_tokens"],
            max_text_tokens=STAGE2_PROTOCOL["max_text_tokens"],
            preload=False,
        )
        base_rows, geq_rows = [], []
        for idx in range(len(ds)):
            metas, s_in, s_tg = flashvtg_collate([ds[idx]])
            s_in_dev = move_batch(s_in, device)
            wrapped = model(s_in_dev, targets=s_tg)
            windows = export_flashvtg_windows(wrapped["native_output"], metas[0])
            base_logit = float(wrapped["base_exist_logit"][0].item())
            geq_logit = float(wrapped["geq_logit"][0].item())
            base_rows.append(build_prediction_row(metas[0], windows, base_logit))
            geq_rows.append(build_prediction_row(metas[0], windows, geq_logit))

        if [r["qid"] for r in base_rows] != [r["qid"] for r in ds.data]:
            raise RuntimeError(f"QID alignment mismatch on {split}")
        if any(a["pred_relevant_windows"] != b["pred_relevant_windows"] for a, b in zip(base_rows, geq_rows)):
            raise RuntimeError(f"Localization parity violated on {split}")

        sdir = pred_root / split
        dump_jsonl(sdir / "baseline.jsonl", base_rows)
        dump_jsonl(sdir / "frozen_geq.jsonl", geq_rows)

        ret_base = retrieval_scores(base_rows, ds.data)
        ret_geq = retrieval_scores(geq_rows, ds.data)
        for inv_key in ("mAP", "mR+@5", "G-mIoU@1 oracle", "G-mIoU@3 oracle"):
            if ret_base[inv_key] != ret_geq[inv_key]:
                raise RuntimeError(f"Localization metric {inv_key} changed on {split}")
        mt = multitarget_scores(base_rows, ds.data) if split in SPLITS_MAIN else None
        dump_json(
            sdir / "metrics.json",
            {
                "backbone": "flashvtg_gmr",
                "split": split,
                "queries": len(ds),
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
            "truth": ds.data,
            "baseline": base_rows,
            "frozen_geq": geq_rows,
            "ret_base": ret_base,
            "multitarget": mt,
        }
        print(
            f"EVAL {split:14s}: n={len(ds):4d} | mAP={ret_base['mAP']:.2f} | "
            f"AUROC Base={ret_base['AUROC']:.2f} -> GEQ={ret_geq['AUROC']:.2f}",
            flush=True,
        )

    model.close()
    score_exports(args.output, criterion, manifest["baseline_checkpoint"], done, split_data)


def score_exports(output, criterion, baseline_checkpoint, done, split_data):
    pred_root = output / f"eval_{criterion}" / "predictions"
    pred_root.mkdir(parents=True, exist_ok=True)
    # Validation-only 5-fold CV sweep over C + non-negative fusion fit (C=0.01)
    _, p_val_base, y_val = aligned_predictions(split_data["val"]["baseline"], split_data["val"]["truth"])
    _, p_val_geq, _ = aligned_predictions(split_data["val"]["frozen_geq"], split_data["val"]["truth"])
    x_val = np.column_stack((logit_feature(p_val_base), logit_feature(p_val_geq)))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_rows = []
    for c_val in STAGE2_PROTOCOL["cv_grid_c"]:
        oof = np.zeros(len(y_val), dtype=float)
        r85_tnrs, r90_tnrs = [], []
        for tr_idx, va_idx in skf.split(x_val, y_val):
            w_fold = bounded_logistic_fit(x_val[tr_idx], y_val[tr_idx], c_val)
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
    fusion_params = bounded_logistic_fit(x_val, y_val, c_pub)
    w_base, w_geq, intercept = [float(v) for v in fusion_params]
    p_val_fused = expit(x_val @ fusion_params[:2] + fusion_params[2])

    # Fit validation operating points for all 4 methods:
    # (1) Baseline, (2) + GEQ (Replace), (3) + GEQ (Replace + Platt), (4) Stage-2 UniGMR (Non-neg Fusion, C=0.01)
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

    eval_rows = []
    rank3_rows = []
    for split in (*SPLITS_MAIN, *STYLES):
        truth = split_data[split]["truth"]
        aligned_base, p_base, y = aligned_predictions(split_data[split]["baseline"], truth)
        _, p_geq, _ = aligned_predictions(split_data[split]["frozen_geq"], truth)
        x_sp = np.column_stack((logit_feature(p_base), logit_feature(p_geq)))
        p_geq_platt = wp_geq.platt.predict_proba(logit_feature(p_geq))[:, 1]
        p_fused = expit(x_sp @ fusion_params[:2] + fusion_params[2])

        # Also save fused predictions JSONL for archival/downstream use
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
        mAP_val = split_data[split]["ret_base"]["mAP"]
        mR5_val = split_data[split]["ret_base"]["mR+@5"]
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
            rank3_rows.append({
                "split": split,
                "method": mname,
                "r85_gmiou3": 100 * np.where(probs >= working_points.recall[85]["threshold"], top3, closed).mean(),
                "r90_gmiou3": 100 * np.where(probs >= working_points.recall[90]["threshold"], top3, closed).mean(),
                "cal_gmiou3_auc": 100 * auc(calibrated, closed, top3),
            })
            eval_rows.append(
                {
                    "backbone": "flashvtg_gmr",
                    "criterion": criterion,
                    "split": split,
                    "method": mname,
                    "mAP": mAP_val,
                    "Multi.AP": mt["Multi.AP"] if mt else None,
                    "Pred%": mt["Pred%"] if mt else None,
                    "mR+@5": mR5_val,
                    "auroc": 100.0 * float(roc_auc_score(y, probs)),
                    "bce": float(log_loss(y, np.clip(probs, 1e-6, 1 - 1e-6))),
                    "direct_gmiou1_at05": 100.0 * float(np.where(probs >= 0.5, top1, closed).mean()),
                    **op_scores,
                }
            )

    out_eval = output / f"eval_{criterion}"
    write_csv(out_eval / "cv_sweep.csv", cv_rows)
    write_csv(out_eval / "results.csv", eval_rows)
    write_csv(out_eval / "gmiou3_results.csv", rank3_rows)
    dump_json(
        out_eval / "summary.json",
        {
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
            "results": eval_rows,
        },
    )

    # Generate concise markdown table
    md_lines = [
        f"# FlashVTG-GMR + UniGMR Stage-2 (Frozen GEQ + Non-Negative Fusion, criterion={criterion})",
        "",
        f"- **Baseline ckpt**: `{baseline_checkpoint['path']}` (`sha256={baseline_checkpoint['sha256'][:12]}`, epoch 71, 10.60M params)",
        f"- **Stage-2 GEQ**: depth=3 encoder memories, 2.11M trainable params, best epoch = **{done['best'][criterion]['epoch']}** (`{done['best'][criterion]['metric']} = {done['best'][criterion]['value']:.4f}`)",
        f"- **Validation-fitted Non-Neg Fusion ($C={c_pub}$)**: $w_{{\\text{{base}}}} = {w_base:.4f}$, $w_{{\\text{{geq}}}} = {w_geq:.4f}$, $b = {intercept:.4f}$",
        "",
        "## Main Splits (Standard & Full-Decodable)",
        "",
        "| Split | Method | mAP | Multi.AP | Pred% | AUROC | R85 G@1 | R85 TNR | R85 TPR | R90 G@1 | Raw ECE ↓ | Cal. G@1 AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in eval_rows:
        if r["split"] in SPLITS_MAIN:
            md_lines.append(
                f"| {r['split']} | {r['method']} | {r['mAP']:.2f} | {r['Multi.AP']:.2f} | {r['Pred%']:.2f} | "
                f"{r['auroc']:.2f} | {r['r85_gmiou1']:.2f} | {r['r85_tnr']:.2f} | {r['r85_tpr']:.2f} | "
                f"{r['r90_gmiou1']:.2f} | {r['raw_ece']:.2f} | {r['cal_gmiou1_auc']:.2f} |"
            )
    md_lines.extend(
        [
            "",
            "## Zero-Shot Query-Style Robustness (Standard)",
            "",
            "| Style | Method | mAP | mR+@5 | AUROC | R85 G@1 | Raw ECE ↓ | Cal. G@1 AUC |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in eval_rows:
        if r["split"] in STYLES:
            md_lines.append(
                f"| {r['split']} | {r['method']} | {r['mAP']:.2f} | {r['mR+@5']:.2f} | "
                f"{r['auroc']:.2f} | {r['r85_gmiou1']:.2f} | {r['raw_ece']:.2f} | {r['cal_gmiou1_auc']:.2f} |"
            )
    (out_eval / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"REPORT written to {out_eval / 'report.md'}", flush=True)


def cmd_replay(args):
    done = read_json(PUBLISHED_RUN)
    archive = read_json(RESULTS / "flashvtg/prediction_sha256.json")
    checkpoint = next(row for row in rows(RESULTS / "checkpoints.csv") if row["method"] == "flashvtg_baseline")
    if checkpoint["sha256"] != done["baseline_sha256"]:
        raise ValueError("FlashVTG baseline provenance differs from the published run")
    baseline_checkpoint = {"path": checkpoint["artifact"], "sha256": checkpoint["sha256"],
                           "size_bytes": int(checkpoint["bytes"])}
    split_hashes = {row["split"]: row["sha256"] for row in rows(REFERENCE_INPUTS_CSV)}
    split_data = {}
    for split in ALL_EVAL_SPLITS:
        if sha256(label(split)) != split_hashes[split]:
            raise ValueError(f"Label SHA-256 mismatch on {split}")
        truth = read_jsonl(label(split))
        predictions = {}
        for name in ("baseline", "frozen_geq"):
            relative = f"recorded/flashvtg/predictions/{split}/{name}.jsonl"
            path = ASSETS / relative
            if sha256(path) != archive[relative]:
                raise ValueError(f"Archived prediction SHA-256 mismatch: {path}")
            predictions[name], _, _ = aligned_predictions(read_jsonl(path), truth)
        baseline = predictions["baseline"]
        geq = predictions["frozen_geq"]
        if any(a["pred_relevant_windows"] != b["pred_relevant_windows"] for a, b in zip(baseline, geq, strict=True)):
            raise ValueError(f"Archived FlashVTG proposals differ on {split}")
        split_data[split] = {
            "truth": truth,
            **predictions,
            "ret_base": retrieval_scores(baseline, truth),
            "multitarget": multitarget_scores(baseline, truth) if split in SPLITS_MAIN else None,
        }
    score_exports(args.output, "auroc", baseline_checkpoint, done, split_data)


# ---------------------------------------------------------------------------
# Subcommand 5: benchmark (RTX 3090 latency, batch_size=1, identical to testing.py)
# ---------------------------------------------------------------------------
@torch.no_grad()
def cmd_benchmark(args):
    manifest = read_json(args.output / "inputs.json")
    device = args.device
    checkpoint = Path(manifest["baseline_checkpoint"]["path"])
    baseline_sha = sha256(checkpoint)
    if baseline_sha != manifest["baseline_checkpoint"]["sha256"]:
        raise ValueError("Baseline checkpoint SHA-256 mismatch")
    base, _, _ = build_flashvtg_base(checkpoint, Path(manifest["flashvtg_config"]["path"]), device)
    model = FrozenFlashVTGGEQ(base).to(device)
    geq_ckpt, _ = selected_head(args, args.criterion)
    if geq_ckpt["baseline_sha256"] != baseline_sha or geq_ckpt["baseline_state_sha256"] != state_digest(base):
        raise ValueError("GEQ head was trained on a different frozen FlashVTG checkpoint")
    model.geq.load_state_dict(geq_ckpt["geq"], strict=True)
    model.eval()

    ds = FlashVTGSoccerDataset(
        Path(manifest["datasets"]["test_full"]["path"]),
        Path(manifest["datasets"]["test_full"]["feature_root"]),
        preload=False,
    )
    indices = np.linspace(0, len(ds) - 1, 120, dtype=int)
    samples = []
    for idx in indices:
        _, s_in, s_tg = flashvtg_collate([ds[int(idx)]])
        samples.append((move_batch(s_in, device), s_tg))

    rows = {}
    for name, fn, mod in (
        ("baseline", lambda x, t: model.base(**x, targets=t), model.base),
        ("frozen_geq", lambda x, t: model(x, targets=t), model),
    ):
        durations = []
        for i, (s_in, s_tg) in enumerate(samples):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn(s_in, s_tg)
            torch.cuda.synchronize()
            if i >= 20:
                durations.append((time.perf_counter() - t0) * 1000.0)
        rows[name] = {
            "parameters": sum(p.numel() for p in mod.parameters()),
            "latency_ms_mean": round(mean(durations), 3),
            "latency_ms_median": round(median(durations), 3),
        }

    out = {
        "backbone": "flashvtg_gmr",
        "gpu": torch.cuda.get_device_name(device),
        "batch_size": 1,
        "warmup_queries": 20,
        "timed_queries": 100,
        "split": "test_full",
        **rows,
    }
    dump_json(args.output / "latency.json", out)
    print(f"BENCHMARK PASS: {json.dumps(out)}", flush=True)
    model.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "smoke", "train", "test", "replay", "benchmark", "all"))
    parser.add_argument("--baseline-ckpt", type=Path, default=DEFAULT_BASELINE_CKPT)
    parser.add_argument("--flashvtg-cfg", type=Path, default=DEFAULT_FLASHVTG_CFG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--criterion", choices=("auroc", "bce"), default="auroc")
    parser.add_argument("--published-head", action="store_true", help="Use the archived validation-AUROC head")
    args = parser.parse_args()
    if args.published_head and (args.criterion != "auroc" or args.action in ("train", "all")):
        parser.error("--published-head requires the AUROC head and an action other than train or all")
    if args.action == "replay" and args.criterion != "auroc":
        parser.error("The archived predictions use the AUROC-selected head")
    if args.action not in ("prepare", "replay") and not (GMR_ROOT / "models/flash_vtg_gmr/model.py").is_file():
        parser.error("Set FLASHVTG_GMR_ROOT to the Soccer-GMR checkout containing models/flash_vtg_gmr")
    args.output = output_dir(args.output, "flashvtg_replay" if args.action == "replay" else "flashvtg")
    torch.set_num_threads(2)

    if args.action == "prepare":
        cmd_prepare(args)
    elif args.action == "smoke":
        cmd_smoke(args)
    elif args.action == "train":
        cmd_train(args)
    elif args.action == "test":
        evaluate_all_splits(args)
    elif args.action == "replay":
        cmd_replay(args)
    elif args.action == "benchmark":
        cmd_benchmark(args)
    elif args.action == "all":
        cmd_prepare(args)
        cmd_smoke(args)
        cmd_train(args)
        evaluate_all_splits(args)
        cmd_benchmark(args)


if __name__ == "__main__":
    main()
