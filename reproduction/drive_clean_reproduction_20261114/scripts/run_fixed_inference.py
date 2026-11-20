#!/usr/bin/env python3
"""Run release and native inference from the new hash-pinned checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from soccergmr.backbones.registry import build, forward, get_spec  # noqa: E402
from soccergmr.data import SoccerDataset, collate, move  # noqa: E402
from soccergmr.geq import GEQFull  # noqa: E402
from soccergmr.io import dump_json, dump_jsonl  # noqa: E402
from soccergmr.predict import predict  # noqa: E402


BACKBONES = (
    "moment_detr", "qd_detr", "cg_detr", "sim_detr",
    "eatr", "bm_detr", "bam_detr", "uvcom",
)
RELEASE_METHODS = ("baseline", "e9", "e9_geq")
NATIVE_METHODS = ("baseline", "dmma")
SPLITS = ("test_standard", "test_full")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(backbone: str, method: str, data_root: Path) -> dict:
    variant = "e9" if method == "dmma" else method
    config = json.loads((ROOT / "configs" / backbone / f"{variant}.json").read_text())
    config["_method"] = variant
    config["protocol"]["workers"] = 0
    config["architecture"]["use_query_cgp"] = False
    config["data"]["splits"]["test_standard"] = str(data_root / "labels/Standard/test.jsonl")
    config["data"]["splits"]["test_full"] = str(data_root / "labels/Full/test.jsonl")
    config["data"]["features"]["standard"] = str(data_root / "features/Standard")
    config["data"]["features"]["full"] = str(data_root / "features/Full")
    return config


def load_model(backbone: str, method: str, config: dict, checkpoint: Path, device: str):
    model, _ = build(config, device)
    if method == "e9_geq":
        model = GEQFull(model, get_spec(backbone)).to(device)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    return model


def run_release(
    backbone: str, method: str, split: str, config: dict,
    checkpoint: Path, output: Path, device: str,
) -> None:
    model = load_model(backbone, method, config, checkpoint, device)
    dataset = SoccerDataset(config, split, get_spec(backbone))
    started = time.time()
    predictions = predict(model, dataset, config, device)
    if len(predictions) != len(dataset):
        raise ValueError(f"prediction count mismatch: {backbone}/{method}/{split}")
    destination = output / "release" / split / backbone / {
        "baseline": "baseline", "e9": "dmma", "e9_geq": "unigmr"
    }[method]
    destination.mkdir(parents=True, exist_ok=True)
    prediction_path = destination / "predictions.jsonl"
    dump_jsonl(prediction_path, predictions)
    dump_json(destination / "provenance.json", {
        "scope": "release", "backbone": backbone, "method": method, "split": split,
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "prediction_sha256": sha256(prediction_path), "queries": len(predictions),
        "strict_load": True, "seconds": time.time() - started,
    })
    del model


def run_native(
    backbone: str, method: str, split: str, config: dict,
    checkpoint: Path, output: Path, device: str,
) -> None:
    model = load_model(backbone, method, config, checkpoint, device)
    dataset = SoccerDataset(config, split, get_spec(backbone))
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate)
    predictions, native_spans, native_scores, native_qids = [], [], [], []
    started = time.time()
    with torch.no_grad():
        for metas, inputs, _ in loader:
            outputs = forward(model, backbone, move(inputs, device), metas=metas)
            spans = outputs["pred_spans"]
            boundaries = torch.stack(
                (spans[..., 0] - spans[..., 1] / 2, spans[..., 0] + spans[..., 1] / 2), -1
            ).clamp(0, 1)
            durations = torch.tensor([meta["duration"] for meta in metas], device=boundaries.device)
            boundaries = boundaries * durations[:, None, None]
            scores = outputs["pred_logits"].softmax(-1)[..., 0]
            if "pred_quality" in outputs:
                scores = outputs["pred_quality"].squeeze(-1)
            if "iou_scores" in outputs:
                scores = scores * outputs["iou_scores"].squeeze(-1).sigmoid()
            boundaries_np, scores_np = boundaries.cpu().numpy(), scores.cpu().numpy()
            native_spans.append(boundaries_np)
            native_scores.append(scores_np)
            native_qids.extend(str(meta["qid"]) for meta in metas)
            for meta, sample_boundaries, sample_scores in zip(metas, boundaries_np, scores_np):
                order = np.argsort(-sample_scores, kind="stable")[:10]
                predictions.append({
                    "qid": meta["qid"],
                    "pred_relevant_windows": [
                        [float(sample_boundaries[i, 0]), float(sample_boundaries[i, 1]),
                         float(sample_scores[i])] for i in order
                    ],
                })
    destination = output / "native" / split / backbone / method
    destination.mkdir(parents=True, exist_ok=True)
    prediction_path = destination / "predictions.jsonl"
    dump_jsonl(prediction_path, predictions)
    np.savez_compressed(
        destination / "native.npz", qids=np.asarray(native_qids),
        spans=np.concatenate(native_spans), scores=np.concatenate(native_scores),
    )
    dump_json(destination / "provenance.json", {
        "scope": "native", "backbone": backbone, "method": method, "split": split,
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "prediction_sha256": sha256(prediction_path), "queries": len(predictions),
        "strict_load": True, "seconds": time.time() - started,
    })
    del model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolved-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--backbone", choices=("all", *BACKBONES), default="all")
    parser.add_argument("--scope", choices=("all", "release", "native"), default="all")
    parser.add_argument("--release-method", choices=("all", *RELEASE_METHODS), default="all")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.backbone == "all" and not args.child:
        for backbone in BACKBONES:
            subprocess.run([
                sys.executable, __file__, "--resolved-inputs", str(args.resolved_inputs),
                "--output", str(args.output), "--device", args.device,
                "--backbone", backbone, "--scope", args.scope,
                "--release-method", args.release_method, "--child",
            ], check=True)
        return

    resolved = json.loads(args.resolved_inputs.read_text())
    data_root = Path(resolved["data_root"])
    lookup = {
        (row["scope"], row["backbone"], row["method"]): Path(row["path"])
        for row in resolved["checkpoints"]
    }
    backbone = args.backbone
    if args.scope in ("all", "release"):
        methods = RELEASE_METHODS if args.release_method == "all" else (args.release_method,)
        for method in methods:
            checkpoint = lookup[("release", backbone, method)]
            config = load_config(backbone, method, data_root)
            for split in SPLITS:
                print(f"release {backbone} {method} {split} <- {checkpoint}", flush=True)
                run_release(backbone, method, split, config, checkpoint, args.output, args.device)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    if args.scope in ("all", "native"):
        for method in NATIVE_METHODS:
            release_method = "baseline" if method == "baseline" else "e9"
            checkpoint = lookup[("release", backbone, release_method)]
            config = load_config(backbone, method, data_root)
            for split in SPLITS:
                print(f"native {backbone} {method} {split} <- {checkpoint}", flush=True)
                run_native(backbone, method, split, config, checkpoint, args.output, args.device)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
