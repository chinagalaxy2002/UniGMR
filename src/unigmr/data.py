"""Common Soccer-GMR dataset, collation, and validation utilities."""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .io import dump_json, read_jsonl, sha256


def normalize(array: np.ndarray) -> np.ndarray:
    """L2-normalize feature vectors along the last axis."""
    return array / (np.linalg.norm(array, axis=-1, keepdims=True) + 1e-5)


class SoccerDataset(Dataset):
    """Soccer-GMR dataset with explicit per-backbone feature ordering."""

    def __init__(self, config: dict[str, Any], split: str, spec: Any) -> None:
        self.config = config
        self.split = split
        self.spec = spec
        splits = config["data"]["splits"]
        if split not in splits:
            raise KeyError(f"Unknown split {split!r}; configured splits={sorted(splits)}")
        self.path = Path(splits[split])
        self.data = read_jsonl(self.path)
        if spec.name == "bm_detr" and split == "train" and len({r["vid"] for r in self.data}) < 2:
            raise ValueError("BM-DETR synthetic pairing requires at least two videos")
        self.feature_root = Path(
            config["data"]["features"]["full" if split == "test_full" else "standard"]
        )
        ids = [r["qid"] for r in self.data]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate qid within split {split!r}")
        for row in self.data:
            if not isinstance(row.get("duration"), (int, float)) or row["duration"] <= 0:
                raise ValueError(f"Invalid duration for qid={row.get('qid')}")
            for window in row["relevant_windows"]:
                if len(window) != 2 or not (0 <= window[0] < window[1] <= row["duration"] + 1e-5):
                    raise ValueError(f"Invalid GT window for qid={row['qid']}: {window}")

    def __len__(self) -> int:
        return len(self.data)

    def feature_paths(self, row: dict[str, Any]) -> list[Path]:
        stem = Path(row["vid"]).stem
        return [self.feature_root / kind / f"{stem}.npz" for kind in self.spec.feature_order] + [
            self.feature_root / "clip_text" / f"qid{row['qid']}.npz"
        ]

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.data[index]
        paths = self.feature_paths(row)
        arrays = []
        for kind, path in zip(self.spec.feature_order, paths):
            with np.load(path) as archive:
                feature = archive["features"].astype(np.float32)
            if self.config.get("_method") == "baseline" and self.spec.name == "sim_detr":
                feature = feature[: self.config["data"]["max_video_tokens"]]
            expected_dim = {"clip": 512, "slowfast": 2304}[kind]
            if feature.ndim != 2 or feature.shape[1] != expected_dim or not np.isfinite(feature).all():
                raise ValueError(f"Invalid video features: {path}")
            arrays.append(feature)

        length = min(len(a) for a in arrays)
        if not 0 < length <= self.config["data"]["max_video_tokens"]:
            raise ValueError(
                f"Video length {length} exceeds configured limit "
                f"{self.config['data']['max_video_tokens']}; no silent truncation: {row['vid']}"
            )
        video = np.concatenate([normalize(a[:length]) for a in arrays], axis=-1)
        tef = np.arange(length, dtype=np.float32) / length
        video = np.concatenate([video, np.stack([tef, tef + 1 / length], axis=-1)], axis=-1)

        with np.load(paths[-1]) as archive:
            query = archive["last_hidden_state"].astype(np.float32)[: self.config["data"]["max_text_tokens"]]
            if self.spec.text_attention_mask:
                query = query[archive["attention_mask"][: len(query)].astype(bool)]
        if query.ndim != 2 or query.shape[1] != 512 or len(query) == 0 or not np.isfinite(query).all():
            raise ValueError(f"Invalid text features: {paths[-1]}")
        query = normalize(query)

        windows = torch.tensor(row["relevant_windows"], dtype=torch.float32).reshape(-1, 2)
        boundaries = windows / float(row["duration"])
        spans = torch.stack(((boundaries[:, 0] + boundaries[:, 1]) / 2, boundaries[:, 1] - boundaries[:, 0]), -1)

        masks = torch.zeros(len(windows), length)
        for i, (start, end) in enumerate(windows.tolist()):
            a = max(0, min(length - 1, math.floor(start / row["duration"] * length)))
            b = max(a + 1, min(length, math.ceil(end / row["duration"] * length)))
            masks[i, a:b] = 1

        saliency = masks.amax(0) if len(masks) else torch.zeros(length)
        pos = torch.where(saliency > 0)[0].tolist()
        neg = torch.where(saliency == 0)[0].tolist()
        # Deterministic GT-derived pair labels do not consume training/eval RNG.
        pi = [pos[0], pos[-1]] if pos else [0, 0]
        ni = [neg[0], neg[-1]] if neg else pi

        item: dict[str, Any] = {
            "meta": row,
            "video": torch.from_numpy(video),
            "query": torch.from_numpy(query),
            "spans": spans,
            "masks": masks,
            "saliency": saliency,
            "pos": pi,
            "neg": ni,
        }
        if self.spec.name == "bm_detr" and self.split == "train":
            # Native BM-DETR samples a query from another video as a synthetic
            # negative for probability modulation (never for existence BCE).
            other = random.choice(self.data)
            while other["vid"] == row["vid"]:
                other = random.choice(self.data)
            with np.load(self.feature_root / "clip_text" / f"qid{other['qid']}.npz") as archive:
                negative = archive["last_hidden_state"].astype(np.float32)[: self.config["data"]["max_text_tokens"]]
            if negative.ndim != 2 or negative.shape[1] != 512 or not len(negative) or not np.isfinite(negative).all():
                raise ValueError("Invalid BM-DETR synthetic negative text features")
            item["negative_query"] = torch.from_numpy(normalize(negative))
        return item


def collate(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Pad variable-length videos and text queries into a collated batch."""
    if not items:
        raise ValueError("Cannot collate an empty batch")
    metas = [x["meta"] for x in items]
    videos = [x["video"] for x in items]
    queries = [x["query"] for x in items]
    vm = pad_sequence([torch.ones(len(v), dtype=torch.bool) for v in videos], batch_first=True)
    tm = pad_sequence([torch.ones(len(q), dtype=torch.bool) for q in queries], batch_first=True)
    max_length = vm.shape[1]
    masks = []
    for item in items:
        padded = torch.zeros(len(item["masks"]), max_length)
        padded[:, : item["masks"].shape[1]] = item["masks"]
        masks.append(padded)
    saliency = pad_sequence([x["saliency"] for x in items], batch_first=True)
    video_ids = {vid: i for i, vid in enumerate(dict.fromkeys(m["vid"] for m in metas))}
    inputs: dict[str, Any] = {
        "src_vid": pad_sequence(videos, batch_first=True),
        "src_vid_mask": vm.float(),
        "src_txt": pad_sequence(queries, batch_first=True),
        "src_txt_mask": tm.float(),
    }
    if "negative_query" in items[0]:
        negatives = [x["negative_query"] for x in items]
        inputs["neg_src_txt"] = pad_sequence(negatives, batch_first=True)
        inputs["neg_src_txt_mask"] = pad_sequence([torch.ones(len(q)) for q in negatives], batch_first=True)
    targets: dict[str, Any] = {
        "span_labels": [{"spans": x["spans"]} for x in items],
        "logit_mask": vm.float(),
        "video_group": torch.tensor([video_ids[m["vid"]] for m in metas]),
        "exist_label": torch.tensor([bool(m["relevant_windows"]) for m in metas], dtype=torch.float32),
        "saliency_all_labels": saliency,
        "relevant_clips": saliency,
        "src_pos_mask": saliency,
        "saliency_pos_labels": torch.tensor([x["pos"] for x in items]),
        "saliency_neg_labels": torch.tensor([x["neg"] for x in items]),
        "saliency_pair_mask": torch.tensor(
            [bool(x["saliency"].any()) and bool((x["saliency"] == 0).any()) for x in items],
            dtype=torch.float32,
        ),
        "mask_labels": masks,
    }
    return metas, inputs, targets


def move(value: Any, device: str | torch.device) -> Any:
    """Recursively move tensors inside dicts/lists to ``device``."""
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: move(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [move(v, device) for v in value]
    return value


def audit_data(
    config: dict[str, Any],
    spec: Any,
    destination: str | Path,
    arrays: bool = True,
) -> dict[str, Any]:
    """Verify split integrity, feature existence/hashes, and zero video leakage."""
    reports: dict[str, Any] = {}
    sets: dict[str, set[str]] = {}
    feature_hashes: dict[str, str] = {}
    for split in ("train", "val", "test_standard", "test_full"):
        dataset = SoccerDataset(config, split, spec)
        sets[split] = {Path(r["vid"]).stem for r in dataset.data}
        for i, row in enumerate(dataset.data):
            for path in dataset.feature_paths(row):
                if not path.is_file():
                    raise FileNotFoundError(path)
                if str(path) not in feature_hashes:
                    feature_hashes[str(path)] = sha256(path)
            if arrays:
                _ = dataset[i]
        reports[split] = {
            "path": str(dataset.path),
            "sha256": sha256(dataset.path),
            "rows": len(dataset),
            "positive": sum(bool(r["relevant_windows"]) for r in dataset.data),
            "negative": sum(not r["relevant_windows"] for r in dataset.data),
            "feature_root": str(dataset.feature_root),
        }
    for left, right in (
        ("train", "val"),
        ("train", "test_standard"),
        ("train", "test_full"),
        ("val", "test_standard"),
        ("val", "test_full"),
    ):
        overlap = sets[left] & sets[right]
        if overlap:
            raise ValueError(f"Video leakage between {left}/{right}: {sorted(overlap)[:3]}")
    result = {
        "passed": True,
        "dataset": "Soccer-GMR",
        "train_split": "Standard",
        "splits": reports,
        "full_label": config["data"]["full_label"],
        "feature_sha256": feature_hashes,
        "full_array_validation": arrays,
    }
    dump_json(destination, result)
    return result
