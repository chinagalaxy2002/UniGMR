"""Link the released QVHighlights visual features and extract QV-M²-GMR CLIP text."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "repro")]
from repro.common import read, sha
from repro.features import atomic_json, initialize_encoders, source_hashes, state_digest, validate_arrays
from repro.qvm2.prepare_data import SPLITS, read_jsonl

CLIP_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
MANIFEST = ".extraction/MANIFEST.json"
VERIFIED = ".extraction/VERIFIED.json"
VISUAL = {"clip": ("vid_clip", 512), "slowfast": ("vid_slowfast", 2304)}


def safe_key(value):
    text = str(value)
    if not text or Path(text).name != text or text in (".", ".."):
        raise ValueError(f"Invalid feature key: {value!r}")
    return text


def ensure_link(path, target):
    if path.is_symlink() or path.exists():
        if path.resolve() != target.resolve():
            raise ValueError(f"{path} already points elsewhere")
    else:
        path.symlink_to(target)


def prepare(args, output):
    if args.qv_features is None:
        raise ValueError("prepare requires --qv-features")
    annotations = args.labels or [args.work_root / f"data/annotations/{split}.jsonl" for split in SPLITS]
    weight_path = args.clip_weights.expanduser().resolve()
    if sha(weight_path) != CLIP_SHA256:
        raise ValueError(f"Wrong CLIP ViT-B/32 checkpoint SHA-256: {weight_path}")
    queries, labels, video_ids = {}, {}, set()
    for path in annotations:
        path = path.expanduser().resolve()
        labels[str(path)] = sha(path)
        for row in read_jsonl(path):
            qid = safe_key(row["qid"])
            text = row["query"]
            if qid in queries and queries[qid] != text:
                raise ValueError(f"Conflicting text for qid {qid}")
            queries[qid] = text
            video_ids.add(safe_key(row["vid"]))
    if not queries:
        raise ValueError("No queries found in input labels")
    visual = {name: (args.qv_features / source).expanduser().resolve()
              for name, (source, _) in VISUAL.items()}
    for name, source in visual.items():
        missing = [vid for vid in sorted(video_ids) if not (source / f"{vid}.npz").is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} missing {name} arrays in {source}: {missing[:5]}")
    manifest = {
        "protocol": "qvm2_qvhighlights_2s_visual_lighthouse_clip_text_v1",
        "text_only": True,
        "encoders": {"clip": {"path": str(weight_path), "sha256": CLIP_SHA256}},
        "source_sha256": source_hashes(),
        "labels": labels,
        "queries": [{"qid": qid, "query": text} for qid, text in sorted(queries.items())],
        "video_ids": sorted(video_ids),
        "visual_sources": {name: str(source) for name, source in visual.items()},
        "reuse_text": str(args.reuse_text.expanduser().resolve()) if args.reuse_text else None,
    }
    metadata = output / MANIFEST
    if metadata.is_file() and read(metadata) != manifest:
        raise ValueError(f"Extraction inputs differ. Use a fresh --output: {output}")
    if not metadata.is_file() and any((output / "clip_text").glob("*.npz")):
        raise ValueError(f"Text arrays already exist without provenance: {output}")
    for name, source in visual.items():
        ensure_link(output / name, source)
    (output / "clip_text").mkdir(exist_ok=True)
    if not metadata.is_file():
        atomic_json(metadata, manifest)
    print(f"Prepared {len(queries)} text queries and {len(video_ids)} visual IDs in {output}")


def reusable_queries(root):
    if root is None:
        return {}
    # Accept verified bundles made by this release and the original QV extractor.
    root = Path(root)
    metadata = root / MANIFEST
    verification = root / VERIFIED
    digest_key = "manifest_sha256"
    if not metadata.is_file():
        metadata = root / ".extraction/TEXT_MANIFEST.json"
        verification = root / ".extraction/TEXT_VERIFIED.json"
        digest_key = "text_manifest_sha256"
    manifest = read(metadata)
    checks = read(verification)
    if not checks.get("passed") or checks.get(digest_key) != sha(metadata):
        raise ValueError(f"Text reuse requires a verified feature bank: {root}")
    if manifest["encoders"]["clip"]["sha256"] != CLIP_SHA256:
        raise ValueError(f"Text reuse requires the same CLIP weights: {root}")
    return {row["query"]: root / "clip_text" / f"qid{safe_key(row['qid'])}.npz"
            for row in manifest["queries"]}


def verify_inputs(manifest):
    for path, digest in manifest["labels"].items():
        if sha(Path(path)) != digest:
            raise ValueError(f"Annotation changed since prepare: {path}")
    if manifest["source_sha256"] != source_hashes():
        raise ValueError("Vendored extractor code changed since prepare")


def worker(args, output):
    import torch

    manifest = read(output / MANIFEST)
    verify_inputs(manifest)
    reusable = reusable_queries(manifest["reuse_text"])
    if not 0 <= args.shard < args.shards:
        raise ValueError("Shard index must be between 0 and shards - 1")
    assigned = manifest["queries"][args.shard::args.shards]
    pending = []
    for row in assigned:
        target = output / "clip_text" / f"qid{row['qid']}.npz"
        source = reusable.get(row["query"])
        if target.exists():
            continue
        if source is not None:
            if not source.is_file():
                raise FileNotFoundError(f"Verified reusable text feature missing: {source}")
            ensure_link(target, source)
        else:
            pending.append((target, row["query"]))
    if not pending:
        print(f"All {len(assigned)} text queries for shard {args.shard} already available")
        return
    if sha(Path(manifest["encoders"]["clip"]["path"])) != CLIP_SHA256:
        raise ValueError("CLIP weights changed since prepare")
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    text, _, models = initialize_encoders(manifest, args.device)
    before = state_digest(models)
    with torch.inference_mode():
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            features, masks = text([query for _, query in batch])
            for index, (path, _) in enumerate(batch):
                arrays = {"last_hidden_state": features[index].float().cpu().numpy(),
                          "attention_mask": masks[index].float().cpu().numpy()}
                validate_arrays("text", [arrays])
                temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
                with temp.open("wb") as stream:
                    np.savez(stream, **arrays)
                temp.replace(path)
    if state_digest(models) != before:
        raise RuntimeError("CLIP encoder state changed during extraction")
    print(f"Extracted {len(pending)} text queries on {args.device}, shard {args.shard}")


def verify(output):
    manifest_path = output / MANIFEST
    manifest = read(manifest_path)
    verify_inputs(manifest)
    lengths = []
    dtypes = set()
    mismatched_lengths = 0
    for vid in manifest["video_ids"]:
        steps = []
        for name, (_, dims) in VISUAL.items():
            with np.load(output / name / f"{vid}.npz", allow_pickle=False) as archive:
                features = archive["features"]
                if (features.ndim != 2 or not features.shape[0] > 0
                        or features.shape[1] != dims or features.dtype not in (np.float16, np.float32)
                        or not np.isfinite(features).all()):
                    raise ValueError(f"Invalid {name} feature for {vid}: {features.shape}, {features.dtype}")
                steps.append(len(features))
                dtypes.add(str(features.dtype))
        # QVHighlights releases some clips with different CLIP and SlowFast lengths.
        # The training loader trims both to the shorter sequence.
        mismatched_lengths += steps[0] != steps[1]
        aligned = min(steps)
        if aligned > 128:
            raise ValueError(f"Aligned feature sequence exceeds the model limit for {vid}")
        lengths.append(aligned)
    for row in manifest["queries"]:
        path = output / "clip_text" / f"qid{row['qid']}.npz"
        with np.load(path, allow_pickle=False) as archive:
            arrays = dict(archive)
        validate_arrays("text", [arrays])
        if (arrays["last_hidden_state"].dtype != np.float32 or arrays["attention_mask"].dtype != np.float32
                or not np.isin(arrays["attention_mask"], [0, 1]).all()):
            raise ValueError(f"Invalid text feature dtype or mask: {path}")
    atomic_json(output / VERIFIED, {
        "passed": True,
        "manifest_sha256": sha(manifest_path),
        "queries_verified": len(manifest["queries"]),
        "videos_verified": len(lengths),
        "video_len_range": [min(lengths), max(lengths)],
        "video_dtypes": sorted(dtypes),
        "videos_with_unequal_feature_lengths": mismatched_lengths,
    })
    print(f"Verified {len(manifest['queries'])} text arrays and {len(lengths)} visual feature pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "worker", "verify"))
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--labels", type=Path, nargs="+")
    parser.add_argument("--qv-features", type=Path)
    parser.add_argument("--clip-weights", type=Path, default=ROOT / ".runtime/encoders/ViT-B-32.pt")
    parser.add_argument("--reuse-text", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if args.batch_size < 1 or not 0 <= args.shard < args.shards:
        parser.error("--batch-size and --shards must be positive; --shard starts at 0")
    output = (args.output or args.work_root / "data/features").expanduser().resolve()
    if args.action == "prepare":
        output.mkdir(parents=True, exist_ok=True)
        prepare(args, output)
    elif args.action == "worker":
        worker(args, output)
    else:
        verify(output)


if __name__ == "__main__":
    main()
