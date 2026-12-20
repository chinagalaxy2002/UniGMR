"""Link QVHighlights 2s visual features and extract CLIP ViT-B/32 text features for QV-M^2-GMR."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from unigmr.features.extract import (
    DEFAULT_ENCODERS_DIR,
    atomic_json,
    initialize_encoders,
    read_json,
    sha256_file,
    source_hashes,
    state_digest,
    validate_arrays,
)
from unigmr.qvm2.prepare_data import SPLITS, read_jsonl

CLIP_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
MANIFEST_REL = ".extraction/MANIFEST.json"
VERIFIED_REL = ".extraction/VERIFIED.json"
VISUAL_STREAMS = {"clip": ("vid_clip", 512), "slowfast": ("vid_slowfast", 2304)}


def safe_key(value: object) -> str:
    text = str(value)
    if not text or Path(text).name != text or text in (".", ".."):
        raise ValueError(f"Invalid feature key: {value!r}")
    return text


def ensure_link(path: Path, target: Path) -> None:
    if path.is_symlink() or path.exists():
        if path.resolve() != target.resolve():
            raise ValueError(f"{path} already points elsewhere")
    else:
        path.symlink_to(target)


def prepare_qvm2_features(
    work_root: Path,
    qv_features: Path,
    output: Path | None = None,
    labels: list[Path] | None = None,
    clip_weights: Path = DEFAULT_ENCODERS_DIR / "ViT-B-32.pt",
    reuse_text: Path | None = None,
) -> dict:
    """Prepare symlinked visual streams and text-extraction manifest for QV-M^2-GMR."""
    work_root = Path(work_root).expanduser().resolve()
    out_dir = (Path(output) if output is not None else work_root / "data/features").expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    annotations = labels or [work_root / f"data/annotations/{split}.jsonl" for split in SPLITS]
    weight_path = Path(clip_weights).expanduser().resolve()
    if not weight_path.is_file():
        raise FileNotFoundError(
            f"CLIP ViT-B/32 checkpoint not found: {weight_path}. Pass --clip-weights <path/to/ViT-B-32.pt>."
        )
    if sha256_file(weight_path) != CLIP_SHA256:
        raise ValueError(f"Wrong CLIP ViT-B/32 checkpoint SHA-256: {weight_path}")

    queries: dict[str, str] = {}
    label_digests: dict[str, str] = {}
    video_ids: set[str] = set()
    for path in annotations:
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"QV-M^2-GMR annotation file not found: {resolved}")
        label_digests[str(resolved)] = sha256_file(resolved)
        for row in read_jsonl(resolved):
            qid = safe_key(row["qid"])
            text = row["query"]
            if qid in queries and queries[qid] != text:
                raise ValueError(f"Conflicting text for qid {qid}")
            queries[qid] = text
            video_ids.add(safe_key(row["vid"]))
    if not queries:
        raise ValueError("No queries found in input labels")

    visual = {
        name: (Path(qv_features) / source).expanduser().resolve()
        for name, (source, _) in VISUAL_STREAMS.items()
    }
    for name, source in visual.items():
        missing = [vid for vid in sorted(video_ids) if not (source / f"{vid}.npz").is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} missing {name} arrays in {source}: {missing[:5]}")

    manifest = {
        "protocol": "qvm2_qvhighlights_2s_visual_lighthouse_clip_text_v1",
        "text_only": True,
        "encoders": {"clip": {"path": str(weight_path), "sha256": CLIP_SHA256}},
        "source_sha256": source_hashes(),
        "labels": label_digests,
        "queries": [{"qid": qid, "query": text} for qid, text in sorted(queries.items())],
        "video_ids": sorted(video_ids),
        "visual_sources": {name: str(source) for name, source in visual.items()},
        "reuse_text": str(Path(reuse_text).expanduser().resolve()) if reuse_text else None,
    }
    metadata = out_dir / MANIFEST_REL
    if metadata.is_file() and read_json(metadata) != manifest:
        raise ValueError(f"Extraction inputs differ. Use a fresh output directory: {out_dir}")
    if not metadata.is_file() and any((out_dir / "clip_text").glob("*.npz")):
        raise ValueError(f"Text arrays already exist without provenance: {out_dir}")
    for name, source in visual.items():
        ensure_link(out_dir / name, source)
    (out_dir / "clip_text").mkdir(exist_ok=True)
    if not metadata.is_file():
        atomic_json(metadata, manifest)
    print(f"Prepared {len(queries)} text queries and {len(video_ids)} visual IDs in {out_dir}")
    return manifest


def _reusable_queries(root: str | Path | None) -> dict[str, Path]:
    if root is None:
        return {}
    bank = Path(root)
    metadata = bank / MANIFEST_REL
    verification = bank / VERIFIED_REL
    digest_key = "manifest_sha256"
    if not metadata.is_file():
        metadata = bank / ".extraction/TEXT_MANIFEST.json"
        verification = bank / ".extraction/TEXT_VERIFIED.json"
        digest_key = "text_manifest_sha256"
    manifest = read_json(metadata)
    checks = read_json(verification)
    if not checks.get("passed") or checks.get(digest_key) != sha256_file(metadata):
        raise ValueError(f"Text reuse requires a verified feature bank: {bank}")
    if manifest["encoders"]["clip"]["sha256"] != CLIP_SHA256:
        raise ValueError(f"Text reuse requires the same CLIP weights: {bank}")
    return {
        row["query"]: bank / "clip_text" / f"qid{safe_key(row['qid'])}.npz"
        for row in manifest["queries"]
    }


def _verify_manifest_inputs(manifest: dict) -> None:
    for path, digest in manifest["labels"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError(f"Annotation changed since prepare: {path}")
    if manifest["source_sha256"] != source_hashes():
        raise ValueError("Vendored extractor code changed since prepare")


def extract_qvm2_text_worker(
    output: Path,
    device: str = "cuda:0",
    shards: int = 1,
    shard: int = 0,
    batch_size: int = 1,
) -> int:
    """Extract missing QV-M^2-GMR CLIP text features for one shard."""
    import torch

    out_dir = Path(output).expanduser().resolve()
    manifest_path = out_dir / MANIFEST_REL
    if not manifest_path.is_file():
        raise FileNotFoundError(f"QV-M^2 feature extraction manifest not found: {manifest_path}. Run `prepare` first.")
    manifest = read_json(manifest_path)
    _verify_manifest_inputs(manifest)
    reusable = _reusable_queries(manifest["reuse_text"])
    if not 0 <= shard < shards:
        raise ValueError("Shard index must be between 0 and shards - 1")

    assigned = manifest["queries"][shard::shards]
    pending: list[tuple[Path, str]] = []
    for row in assigned:
        target = out_dir / "clip_text" / f"qid{row['qid']}.npz"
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
        print(f"All {len(assigned)} text queries for shard {shard} already available")
        return 0

    if sha256_file(Path(manifest["encoders"]["clip"]["path"])) != CLIP_SHA256:
        raise ValueError("CLIP weights changed since prepare")
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    text, _, models = initialize_encoders(manifest, device)
    before = state_digest(models)
    with torch.inference_mode():
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            features, masks = text([query for _, query in batch])
            for index, (path, _) in enumerate(batch):
                arrays = {
                    "last_hidden_state": features[index].float().cpu().numpy(),
                    "attention_mask": masks[index].float().cpu().numpy(),
                }
                validate_arrays("text", [arrays])
                temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
                with temp.open("wb") as stream:
                    np.savez(stream, **arrays)
                temp.replace(path)
    if state_digest(models) != before:
        raise RuntimeError("CLIP encoder state changed during extraction")
    print(f"Extracted {len(pending)} text queries on {device}, shard {shard}")
    return len(pending)


def verify_qvm2_features(output: Path) -> dict:
    """Verify visual and text `.npz` feature shapes, dtypes, and finiteness for QV-M^2-GMR."""
    out_dir = Path(output).expanduser().resolve()
    manifest_path = out_dir / MANIFEST_REL
    if not manifest_path.is_file():
        raise FileNotFoundError(f"QV-M^2 feature extraction manifest not found: {manifest_path}. Run `prepare` first.")
    manifest = read_json(manifest_path)
    _verify_manifest_inputs(manifest)

    lengths: list[int] = []
    dtypes: set[str] = set()
    mismatched_lengths = 0
    for vid in manifest["video_ids"]:
        steps = []
        for name, (_, dims) in VISUAL_STREAMS.items():
            with np.load(out_dir / name / f"{vid}.npz", allow_pickle=False) as archive:
                features = archive["features"]
                if (
                    features.ndim != 2
                    or features.shape[0] <= 0
                    or features.shape[1] != dims
                    or features.dtype not in (np.float16, np.float32)
                    or not np.isfinite(features).all()
                ):
                    raise ValueError(f"Invalid {name} feature for {vid}: {features.shape}, {features.dtype}")
                steps.append(len(features))
                dtypes.add(str(features.dtype))
        mismatched_lengths += int(steps[0] != steps[1])
        aligned = min(steps)
        if aligned > 128:
            raise ValueError(f"Aligned feature sequence exceeds model limit (128) for {vid}")
        lengths.append(aligned)

    for row in manifest["queries"]:
        path = out_dir / "clip_text" / f"qid{row['qid']}.npz"
        with np.load(path, allow_pickle=False) as archive:
            arrays = dict(archive)
        validate_arrays("text", [arrays])
        if (
            arrays["last_hidden_state"].dtype != np.float32
            or arrays["attention_mask"].dtype != np.float32
            or not np.isin(arrays["attention_mask"], [0, 1]).all()
        ):
            raise ValueError(f"Invalid text feature dtype or mask: {path}")

    summary = {
        "passed": True,
        "manifest_sha256": sha256_file(manifest_path),
        "queries_verified": len(manifest["queries"]),
        "videos_verified": len(lengths),
        "video_len_range": [min(lengths), max(lengths)],
        "video_dtypes": sorted(dtypes),
        "videos_with_unequal_feature_lengths": mismatched_lengths,
    }
    atomic_json(out_dir / VERIFIED_REL, summary)
    print(f"Verified {len(manifest['queries'])} text arrays and {len(lengths)} visual feature pairs")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "worker", "verify"))
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--labels", type=Path, nargs="+", default=None)
    parser.add_argument("--qv-features", type=Path, default=None)
    parser.add_argument("--clip-weights", type=Path, default=DEFAULT_ENCODERS_DIR / "ViT-B-32.pt")
    parser.add_argument("--reuse-text", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("--batch-size and --shards must be positive; --shard starts at 0")

    output = (args.output or args.work_root / "data/features").expanduser().resolve()
    if args.action == "prepare":
        if args.qv_features is None:
            parser.error("prepare requires --qv-features")
        prepare_qvm2_features(
            work_root=args.work_root,
            qv_features=args.qv_features,
            output=output,
            labels=args.labels,
            clip_weights=args.clip_weights,
            reuse_text=args.reuse_text,
        )
    elif args.action == "worker":
        extract_qvm2_text_worker(
            output=output,
            device=args.device,
            shards=args.shards,
            shard=args.shard,
            batch_size=args.batch_size,
        )
    else:
        verify_qvm2_features(output=output)


if __name__ == "__main__":
    main()
