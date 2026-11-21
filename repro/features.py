"""Prepare, extract, and verify Soccer-GMR Lighthouse CLIP and SlowFast BN45 features."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from types import MethodType

from common import ROOT, RESULTS, output_dir, read, read_lines, sha

PROTOCOL = RESULTS / "feature_extraction/full_decodable.json"
SOURCE = ROOT / "code/feature_extraction"
ENCODERS = ROOT / ".runtime/encoders"
MEDIA = {".mp4", ".mkv", ".webm", ".avi", ".mov"}


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    staging.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(path)


def relative(path):
    path = path.resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def source_hashes():
    paths = sorted(p for p in SOURCE.rglob("*") if p.suffix in {".py", ".gz"})
    return {relative(path): sha(path) for path in paths}


def encoder_info(args):
    expected = read(PROTOCOL)["encoders"]
    paths = {"clip": args.clip_weights}
    if not args.text_only:
        paths["slowfast"] = args.slowfast_weights
    record = {}
    for kind, path in paths.items():
        digest = sha(path)
        if digest != expected[kind]["sha256"]:
            raise ValueError(f"Wrong paper {kind} checkpoint SHA-256: {path}")
        record[kind] = {"path": relative(path), "sha256": digest}
    return record


def video_paths(root, identifiers):
    found = {}
    for path in root.rglob("*"):
        if path.stem in identifiers and path.suffix.lower() in MEDIA and path.is_file():
            if path.stem in found:
                raise ValueError(f"Ambiguous video ID {path.stem}: {found[path.stem]} and {path}")
            found[path.stem] = path
    missing = identifiers - found.keys()
    if missing:
        raise FileNotFoundError(f"{len(missing)} included videos missing from {root}: {sorted(missing)[:5]}")
    return found


def prepare(args, output):
    if args.labels_dir is None or (args.video_root is None and not args.text_only):
        raise ValueError("prepare requires --labels-dir and, for visual features, --video-root")
    protocol = read(PROTOCOL)
    exclusions = set() if args.keep_all_videos else set(protocol["excluded_video_ids"])
    original = {split: read_lines(args.labels_dir / f"{split}.jsonl") for split in args.split}
    included = {Path(row["vid"]).stem for rows in original.values() for row in rows} - exclusions
    if args.limit_videos:
        included = set(sorted(included)[:args.limit_videos])
    paths = {} if args.text_only else video_paths(args.video_root, included)
    videos = [{"id": vid, "path": relative(path), "sha256": sha(path)} for vid, path in sorted(paths.items())]
    queries, labels, label_text = [], {}, {}
    for split, rows in original.items():
        retained = [row for row in rows if Path(row["vid"]).stem in included]
        if not retained:
            raise ValueError(f"No retained queries in {split}")
        text = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in retained)
        label_text[split] = text
        source = args.labels_dir / f"{split}.jsonl"
        labels[split] = {
            "source": relative(source), "source_sha256": sha(source),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "queries": len(retained), "positive": sum(bool(row["relevant_windows"]) for row in retained),
        }
        queries.extend({"qid": row["qid"], "query": row["query"]} for row in retained)
    if any(not isinstance(row["qid"], int) for row in queries) or len({r["qid"] for r in queries}) != len(queries):
        raise ValueError("Retained rows must have unique integer qids")
    manifest = {
        "protocol": protocol["protocol"], "text_only": args.text_only, "shards": args.shards,
        "parameters": protocol["parameters"], "encoders": encoder_info(args),
        "extractor_sha256": sha(Path(__file__)), "source_sha256": source_hashes(),
        "excluded_video_ids": sorted(exclusions), "labels": labels, "videos": videos, "queries": queries,
    }
    metadata = output / ".extraction/MANIFEST.json"
    lock = output / ".prepare.lock"
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if metadata.is_file() and read(metadata) != manifest:
            raise ValueError(f"Existing extraction manifest differs. Use a fresh output directory: {output}")
        if not metadata.is_file():
            if any(output.glob("*/*.npz")):
                raise ValueError(f"Output already contains features without a manifest: {output}")
            for split, text in label_text.items():
                path = output / "labels" / f"{split}.jsonl"
                path.parent.mkdir(exist_ok=True)
                temp = path.with_suffix(".jsonl.tmp")
                temp.write_text(text, encoding="utf-8")
                temp.replace(path)
            atomic_json(metadata, manifest)
    print(f"Prepared {len(videos)} video jobs and {len(queries)} text jobs for {args.shards} shard(s).")


def load_manifest(output):
    path = output / ".extraction/MANIFEST.json"
    manifest = read(path)
    return manifest, sha(path)


def jobs(manifest):
    videos = [("video", row["id"], row) for row in manifest["videos"]]
    texts = [("text", f"qid{row['qid']}", row) for row in manifest["queries"]]
    return videos, texts


def feature_paths(kind, key):
    streams = ("clip", "slowfast") if kind == "video" else ("clip_text",)
    return [f"{stream}/{key}.npz" for stream in streams]


def valid_item(output, digest, kind, key):
    metadata = output / ".extraction/items" / kind / f"{key}.json"
    if not metadata.is_file():
        return False
    record = read(metadata)
    expected = set(feature_paths(kind, key))
    return record["manifest_sha256"] == digest and record["files"].keys() == expected and all(
        (output / name).is_file() and sha(output / name) == wanted for name, wanted in record["files"].items()
    )


def save_item(output, digest, kind, key, arrays, metadata):
    import numpy as np

    hashes = {}
    for name, values in zip(feature_paths(kind, key), arrays, strict=True):
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        with temp.open("wb") as stream:
            np.savez(stream, **values)
        temp.replace(path)
        hashes[name] = sha(path)
    atomic_json(output / ".extraction/items" / kind / f"{key}.json",
                {"manifest_sha256": digest, "files": hashes, **metadata})


def initialize_encoders(manifest, device):
    import torch
    import torch.nn.functional as functional

    sys.path[:0] = [str(SOURCE / "clip_source"), str(SOURCE / "lighthouse_source")]
    import clip
    from lighthouse.feature_extractor.text_encoders.clip_t import CLIPText
    from lighthouse.feature_extractor.vision_encoders.clip_v import CLIPVision

    clip_weights = str(ROOT / manifest["encoders"]["clip"]["path"])
    vision = CLIPVision(device, clip_weights)
    text = CLIPText.__new__(CLIPText)
    text._model_path, text._device = clip_weights, device
    text._clip_extractor, text._tokenizer = vision._clip_extractor, clip.tokenize
    models = [vision._clip_extractor]
    if manifest["text_only"]:
        models[0].eval().requires_grad_(False)
        return text, None, models

    from lighthouse.feature_extractor.vision_encoders.slowfast import SlowFast
    from lighthouse.frame_loaders.base_loader import BaseLoader, convert_to_float
    from lighthouse.frame_loaders.clip_loader import CLIPLoader
    from lighthouse.frame_loaders.slowfast_loader import SlowFastLoader
    import ffmpeg

    if any(shutil.which(tool) is None for tool in ("ffmpeg", "ffprobe")):
        raise FileNotFoundError("Visual feature extraction requires ffmpeg and ffprobe on PATH")
    slowfast = SlowFast(device, str(ROOT / manifest["encoders"]["slowfast"]["path"]))
    models.append(slowfast._slowfast_extractor)
    for model in models:
        model.eval().requires_grad_(False)

    def batch_forward(module, value):
        return functional.batch_norm(value, None, None, module.weight, module.bias, True, 0., module.eps)

    batch_norms = [module for module in models[1].modules() if isinstance(module, torch.nn.BatchNorm3d)]
    if len(batch_norms) != 110:
        raise ValueError(f"Expected 110 SlowFast BatchNorm3d layers, found {len(batch_norms)}")
    for module in batch_norms:
        module.forward = MethodType(batch_forward, module)

    def video_info(self, path):
        info = BaseLoader._video_info(self, path)
        if info is not None:
            return info
        probe = ffmpeg.probe(path)
        stream = next(item for item in probe["streams"] if item["codec_type"] == "video")
        fps = convert_to_float(stream.get("avg_frame_rate") or stream["r_frame_rate"])
        duration = float(stream.get("duration") or probe["format"]["duration"])
        if fps <= 0 or duration <= 0:
            raise ValueError(f"Invalid video metadata: {path}")
        return {"duration": duration, "frames_length": round(duration * fps), "fps": math.floor(fps),
                "width": int(stream["width"]), "height": int(stream["height"])}

    class ClipFrames(CLIPLoader):
        _video_info = video_info

    class SlowFastFrames(SlowFastLoader):
        _video_info = video_info

    clip_frames = ClipFrames(2, 0.5, 224, "cpu")
    slowfast_frames = SlowFastFrames(2, 30, 224, "cpu")

    def visual(path):
        clip_features = vision(clip_frames(str(path))).float().cpu().numpy()
        slowfast_features = slowfast(slowfast_frames(str(path)), bsz=45).float().cpu().numpy()
        n = min(len(clip_features), len(slowfast_features))
        arrays = [{"features": clip_features[:n]}, {"features": slowfast_features[:n]}]
        return arrays, {"raw_lengths": [len(clip_features), len(slowfast_features)], "length": n}

    return text, visual, models


def state_digest(models):
    digest = hashlib.sha256()
    for model in models:
        for name, tensor in model.state_dict().items():
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def validate_arrays(kind, arrays):
    import numpy as np

    if kind == "video":
        clip, slowfast = (item["features"] for item in arrays)
        good = clip.shape == (len(clip), 512) and slowfast.shape == (len(clip), 2304) and len(clip) > 0
        values = (clip, slowfast)
    else:
        features, mask = arrays[0]["last_hidden_state"], arrays[0]["attention_mask"]
        good = features.shape == (77, 512) and mask.shape == (77,) and mask.sum() > 0
        values = (features, mask)
    if not good or not all(np.isfinite(value).all() for value in values):
        raise ValueError(f"Invalid {kind} feature shape or values")


def worker(args, output):
    import torch

    manifest, digest = load_manifest(output)
    if not 0 <= args.shard < manifest["shards"]:
        raise ValueError(f"Expected --shard in [0, {manifest['shards'] - 1}]")
    if manifest["extractor_sha256"] != sha(Path(__file__)) or manifest["source_sha256"] != source_hashes():
        raise ValueError("Extraction source changed after prepare")
    for info in manifest["encoders"].values():
        if sha(ROOT / info["path"]) != info["sha256"]:
            raise ValueError(f"Encoder SHA-256 mismatch: {info['path']}")
    with (output / ".extraction" / f"worker_{args.shard}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        videos, texts = jobs(manifest)
        pending = videos[args.shard::manifest["shards"]] + texts[args.shard::manifest["shards"]]
        torch.set_num_threads(2)
        torch.manual_seed(2026)
        if args.device.startswith("cuda"):
            torch.cuda.set_device(torch.device(args.device))
        text, visual, models = initialize_encoders(manifest, args.device)
        frozen = state_digest(models)
        failures, extracted = [], 0
        for index, (kind, key, row) in enumerate(pending, 1):
            if valid_item(output, digest, kind, key):
                continue
            for attempt in range(1, 4):
                try:
                    with torch.inference_mode():
                        if kind == "video":
                            path = ROOT / row["path"]
                            if sha(path) != row["sha256"]:
                                raise ValueError(f"Source video SHA-256 changed: {path}")
                            arrays, metadata = visual(path)
                            metadata["source_sha256"] = row["sha256"]
                        else:
                            value, mask = text(row["query"])
                            arrays = [{"last_hidden_state": value[0].float().cpu().numpy(),
                                       "attention_mask": mask[0].float().cpu().numpy()}]
                            metadata = {"query_sha256": hashlib.sha256(row["query"].encode()).hexdigest()}
                        validate_arrays(kind, arrays)
                        save_item(output, digest, kind, key, arrays, metadata)
                    extracted += 1
                    break
                except Exception as error:
                    print(f"{kind}/{key} attempt {attempt}: {error}", flush=True)
                    if attempt == 3:
                        failures.append({"kind": kind, "key": key, "reason": str(error)})
            if index % 50 == 0:
                print(f"Shard {args.shard}: processed {index}/{len(pending)} assigned items", flush=True)
        unchanged = state_digest(models) == frozen
        atomic_json(output / ".extraction" / f"worker_{args.shard}.json", {
            "manifest_sha256": digest, "encoder_state_unchanged": unchanged, "encoder_state_sha256": frozen,
            "assigned": len(pending), "extracted": extracted, "failures": failures,
        })
        if failures or not unchanged:
            raise RuntimeError(f"Shard {args.shard} failed: {len(failures)} items, frozen encoder state intact: {unchanged}")
        print(f"Shard {args.shard}: {extracted} newly extracted items, {len(pending)} assigned.")


def verify(output):
    import numpy as np

    manifest, digest = load_manifest(output)
    for split, info in manifest["labels"].items():
        if sha(output / "labels" / f"{split}.jsonl") != info["sha256"]:
            raise ValueError(f"Filtered label SHA-256 mismatch: {split}")
    for shard in range(manifest["shards"]):
        record = read(output / ".extraction" / f"worker_{shard}.json")
        if record["manifest_sha256"] != digest or record["failures"] or not record["encoder_state_unchanged"]:
            raise ValueError(f"Shard {shard} has not completed successfully")
    videos, texts = jobs(manifest)
    for kind, key, _ in videos + texts:
        if not valid_item(output, digest, kind, key):
            raise ValueError(f"Missing or corrupt {kind} features: {key}")
        arrays = []
        for name in feature_paths(kind, key):
            with np.load(output / name) as archive:
                arrays.append(dict(archive))
        validate_arrays(kind, arrays)
    atomic_json(output / ".extraction/VERIFIED.json", {"passed": True, "manifest_sha256": digest,
                "labels": manifest["labels"], "videos": len(manifest["videos"]), "queries": len(manifest["queries"])})
    print(f"Verified {len(manifest['videos'])} video pairs and {len(manifest['queries'])} text features.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "worker", "verify"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--labels-dir", type=Path)
    parser.add_argument("--video-root", type=Path)
    parser.add_argument("--split", nargs="+", choices=("train", "val", "test"), default=("train", "val", "test"))
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--keep-all-videos", action="store_true", help="Use all label rows for a different input corpus")
    parser.add_argument("--limit-videos", type=int, help="Prepare a small pilot over the first IDs in sorted order")
    parser.add_argument("--clip-weights", type=Path, default=ENCODERS / "ViT-B-32.pt")
    parser.add_argument("--slowfast-weights", type=Path, default=ENCODERS / "SLOWFAST_8x8_R50.pkl")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if args.shards < 1 or (args.limit_videos is not None and args.limit_videos < 1):
        parser.error("--shards and --limit-videos must be positive")
    output = output_dir(args.output, "features_full")
    if args.action == "prepare":
        prepare(args, output)
    elif args.action == "worker":
        worker(args, output)
    else:
        verify(output)


if __name__ == "__main__":
    main()
