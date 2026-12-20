"""Optional CLIP (ViT-B/32) + SlowFast (R50 8x8 BN45) feature extraction for Soccer-GMR.

Clean standalone port of the Lighthouse-compatible extraction pipeline with
per-item SHA-256 verification, frozen encoder integrity checks, and atomic writes.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path
from types import MethodType

from unigmr.paths import REPO_ROOT

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_ENCODERS_DIR = REPO_ROOT / ".runtime/encoders"
MEDIA_EXTENSIONS = {".mp4", ".mkv", ".webm", ".avi", ".mov"}
CLIP_BPE_VOCAB_REL = Path("clip_source/clip/bpe_simple_vocab_16e6.txt.gz")

FULL_DECODABLE_PROTOCOL: dict = {
    "protocol": "soccer_full_lighthouse_standard_bn45_v1",
    "encoders": {
        "clip": {
            "filename": "ViT-B-32.pt",
            "sha256": "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af",
        },
        "slowfast": {
            "filename": "SLOWFAST_8x8_R50.pkl",
            "sha256": "8988deb84b65226669eba1a5da6d14fd170dba374891b21439079c90dd80c026",
        },
    },
    "parameters": {
        "clip_length": 2,
        "clip_fps": 0.5,
        "slowfast_fps": 30,
        "size": 224,
        "slowfast_batch_size": 45,
        "bn_statistics": "current_batch_without_running_buffer_updates",
        "bn_batch_scope": "within one video, chronological chunks of 45",
        "model_mode": "all modules eval; only BatchNorm3d forward uses current batch statistics",
        "autograd": "inference_mode",
        "alignment": "trim both video streams to minimum length",
        "exact_standard_reproduction": False,
    },
    "excluded_video_ids": [
        "AC_Ajaccio_Lens_QsKULW3B_1_1820s_1970s",
        "AC_Ajaccio_Lens_QsKULW3B_1_1960s_2110s",
        "AC_Ajaccio_Lens_QsKULW3B_1_2100s_2250s",
        "AC_Ajaccio_Lens_QsKULW3B_1_2380s_2530s",
        "AC_Ajaccio_Lens_QsKULW3B_1_2660s_2810s",
        "AC_Ajaccio_Lens_QsKULW3B_1_560s_710s",
        "AC_Ajaccio_Lens_QsKULW3B_1_700s_850s",
        "AC_Ajaccio_Lens_QsKULW3B_1_840s_990s",
        "AC_Ajaccio_Lens_QsKULW3B_1_980s_1130s",
        "AC_Milan_Atalanta_0IsFxdGh_2_5500s_5650s",
        "AC_Milan_Atalanta_fsUWMpBf_1_2800s_2950s",
        "AC_Milan_Atalanta_fsUWMpBf_2_5500s_5650s",
        "WC2022_3857254_1_0s_150s",
        "WC2022_3869254_2_5220s_5370s",
        "WC2022_3869684_1_1400s_1550s",
        "WC2022_3869685_1_2240s_2390s",
    ],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def atomic_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    staging.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(path)


def _relative_to_repo(path: Path) -> str:
    resolved = Path(path).expanduser().resolve()
    return str(resolved.relative_to(REPO_ROOT)) if resolved.is_relative_to(REPO_ROOT) else str(resolved)


def _resolve_recorded_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (REPO_ROOT / path)


def source_hashes() -> dict[str, str]:
    """Hash all vendored CLIP and Lighthouse source files for reproducibility checks."""
    files: list[Path] = []
    for subdir in ("clip_source", "lighthouse_source"):
        root = PACKAGE_DIR / subdir
        if root.is_dir():
            files.extend(p for p in root.rglob("*") if p.suffix in {".py", ".gz"})
    return {str(p.relative_to(PACKAGE_DIR)): sha256_file(p) for p in sorted(files)}


def _encoder_info(clip_weights: Path, slowfast_weights: Path, text_only: bool, protocol: dict) -> dict:
    expected = protocol["encoders"]
    paths = {"clip": Path(clip_weights)}
    if not text_only:
        paths["slowfast"] = Path(slowfast_weights)
    record: dict[str, dict] = {}
    for kind, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {kind} encoder checkpoint: {path}. Pass --{kind}-weights <path>."
            )
        digest = sha256_file(path)
        if digest != expected[kind]["sha256"]:
            raise ValueError(f"Unexpected {kind} encoder checkpoint SHA-256: {path}")
        record[kind] = {"path": _relative_to_repo(path), "sha256": digest}
    return record


def _discover_videos(root: Path, identifiers: set[str]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for path in Path(root).rglob("*"):
        if path.stem in identifiers and path.suffix.lower() in MEDIA_EXTENSIONS and path.is_file():
            if path.stem in found:
                raise ValueError(f"Ambiguous video ID {path.stem}: {found[path.stem]} and {path}")
            found[path.stem] = path
    missing = identifiers - found.keys()
    if missing:
        raise FileNotFoundError(f"{len(missing)} included videos missing from {root}: {sorted(missing)[:5]}")
    return found


def prepare_extraction(
    output: Path,
    labels_dir: Path,
    video_root: Path | None = None,
    splits: tuple[str, ...] = ("train", "val", "test"),
    text_only: bool = False,
    keep_all_videos: bool = False,
    limit_videos: int | None = None,
    clip_weights: Path = DEFAULT_ENCODERS_DIR / "ViT-B-32.pt",
    slowfast_weights: Path = DEFAULT_ENCODERS_DIR / "SLOWFAST_8x8_R50.pkl",
    shards: int = 1,
    protocol: dict | None = None,
) -> dict:
    """Build a deterministic feature-extraction manifest and filtered label splits."""
    if labels_dir is None or (video_root is None and not text_only):
        raise ValueError("prepare_extraction requires labels_dir and, for visual features, video_root")
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    proto = protocol if protocol is not None else FULL_DECODABLE_PROTOCOL

    exclusions = set() if keep_all_videos else set(proto["excluded_video_ids"])
    original = {split: read_jsonl(Path(labels_dir) / f"{split}.jsonl") for split in splits}
    included = {Path(row["vid"]).stem for rows in original.values() for row in rows} - exclusions
    if limit_videos is not None:
        included = set(sorted(included)[:limit_videos])

    paths = {} if text_only else _discover_videos(Path(video_root), included)
    videos = [{"id": vid, "path": _relative_to_repo(path), "sha256": sha256_file(path)} for vid, path in sorted(paths.items())]

    queries: list[dict] = []
    labels: dict[str, dict] = {}
    label_text: dict[str, str] = {}
    for split, rows in original.items():
        retained = [row for row in rows if Path(row["vid"]).stem in included]
        if not retained:
            raise ValueError(f"No retained queries in {split}")
        text = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in retained)
        label_text[split] = text
        source = Path(labels_dir) / f"{split}.jsonl"
        labels[split] = {
            "source": _relative_to_repo(source),
            "source_sha256": sha256_file(source),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "queries": len(retained),
            "positive": sum(bool(row["relevant_windows"]) for row in retained),
        }
        queries.extend({"qid": row["qid"], "query": row["query"]} for row in retained)

    if any(not isinstance(row["qid"], int) for row in queries) or len({r["qid"] for r in queries}) != len(queries):
        raise ValueError("Retained rows must have unique integer qids")

    manifest = {
        "protocol": proto["protocol"],
        "text_only": text_only,
        "shards": shards,
        "parameters": proto["parameters"],
        "encoders": _encoder_info(clip_weights, slowfast_weights, text_only, proto),
        "extractor_sha256": sha256_file(Path(__file__)),
        "source_sha256": source_hashes(),
        "excluded_video_ids": sorted(exclusions),
        "labels": labels,
        "videos": videos,
        "queries": queries,
    }
    metadata = output / ".extraction/MANIFEST.json"
    lock = output / ".prepare.lock"
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if metadata.is_file() and read_json(metadata) != manifest:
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
    print(f"Prepared {len(videos)} video jobs and {len(queries)} text jobs for {shards} shard(s).")
    return manifest


def load_manifest(output: Path) -> tuple[dict, str]:
    path = Path(output) / ".extraction/MANIFEST.json"
    if not path.is_file():
        raise FileNotFoundError(f"Feature extraction manifest not found: {path}. Run `prepare` first.")
    return read_json(path), sha256_file(path)


def _jobs(manifest: dict) -> tuple[list[tuple[str, str, dict]], list[tuple[str, str, dict]]]:
    videos = [("video", row["id"], row) for row in manifest["videos"]]
    texts = [("text", f"qid{row['qid']}", row) for row in manifest["queries"]]
    return videos, texts


def _feature_paths(kind: str, key: str) -> list[str]:
    streams = ("clip", "slowfast") if kind == "video" else ("clip_text",)
    return [f"{stream}/{key}.npz" for stream in streams]


def _valid_item(output: Path, digest: str, kind: str, key: str) -> bool:
    metadata = output / ".extraction/items" / kind / f"{key}.json"
    if not metadata.is_file():
        return False
    record = read_json(metadata)
    expected = set(_feature_paths(kind, key))
    return (
        record["manifest_sha256"] == digest
        and record["files"].keys() == expected
        and all((output / name).is_file() and sha256_file(output / name) == wanted for name, wanted in record["files"].items())
    )


def _save_item(output: Path, digest: str, kind: str, key: str, arrays: list[dict], metadata: dict) -> None:
    import numpy as np

    hashes = {}
    for name, values in zip(_feature_paths(kind, key), arrays, strict=True):
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        with temp.open("wb") as stream:
            np.savez(stream, **values)
        temp.replace(path)
        hashes[name] = sha256_file(path)
    atomic_json(
        output / ".extraction/items" / kind / f"{key}.json",
        {"manifest_sha256": digest, "files": hashes, **metadata},
    )


def verify_vendored_assets() -> dict[str, Path]:
    """Verify vendored CLIP, Lighthouse, and BPE vocabulary assets exist in the package."""
    clip_root = PACKAGE_DIR / "clip_source"
    lh_root = PACKAGE_DIR / "lighthouse_source"
    bpe_vocab = PACKAGE_DIR / CLIP_BPE_VOCAB_REL
    required = {
        "clip_init": clip_root / "clip" / "__init__.py",
        "bpe_vocab": bpe_vocab,
        "lighthouse_init": lh_root / "lighthouse" / "__init__.py",
    }
    missing = [f"{name}: {path}" for name, path in required.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Vendored feature extraction assets are missing from the installed package: "
            + "; ".join(missing)
        )
    return {
        "clip_source": clip_root,
        "lighthouse_source": lh_root,
        "bpe_vocab": bpe_vocab,
    }


@contextmanager
def _vendored_feature_sys_path():
    """Temporarily expose vendored ``clip_source`` and ``lighthouse_source`` without ``sys.path`` pollution."""
    assets = verify_vendored_assets()
    for pkg_name, root_key in (("clip", "clip_source"), ("lighthouse", "lighthouse_source")):
        existing = sys.modules.get(pkg_name)
        if existing is not None and getattr(existing, "__file__", None):
            mod_path = Path(existing.__file__).resolve()
            if not mod_path.is_relative_to(assets[root_key].resolve()):
                raise RuntimeError(
                    f"Foreign {pkg_name!r} package already imported from {mod_path}; "
                    f"expected vendored package under {assets[root_key]}."
                )
    added: list[str] = []
    for key in ("clip_source", "lighthouse_source"):
        src = str(assets[key])
        if src not in sys.path:
            sys.path.insert(0, src)
            added.append(src)
    try:
        yield assets
    finally:
        for src in added:
            try:
                sys.path.remove(src)
            except ValueError:
                pass


def initialize_encoders(manifest: dict, device: str):
    """Load frozen CLIP (and optionally SlowFast BN45) encoders using vendored sources."""
    import torch
    import torch.nn.functional as functional

    with _vendored_feature_sys_path():
        import clip  # type: ignore[import-not-found]
        from lighthouse.feature_extractor.text_encoders.clip_t import CLIPText  # type: ignore[import-not-found]
        from lighthouse.feature_extractor.vision_encoders.clip_v import CLIPVision  # type: ignore[import-not-found]

        if not manifest["text_only"]:
            import ffmpeg  # type: ignore[import-not-found]
            from lighthouse.feature_extractor.vision_encoders.slowfast import SlowFast  # type: ignore[import-not-found]
            from lighthouse.frame_loaders.base_loader import BaseLoader, convert_to_float  # type: ignore[import-not-found]
            from lighthouse.frame_loaders.clip_loader import CLIPLoader  # type: ignore[import-not-found]
            from lighthouse.frame_loaders.slowfast_loader import SlowFastLoader  # type: ignore[import-not-found]

    clip_weights = str(_resolve_recorded_path(manifest["encoders"]["clip"]["path"]))
    vision = CLIPVision(device, clip_weights)
    text = CLIPText.__new__(CLIPText)
    text._model_path, text._device = clip_weights, device
    text._clip_extractor, text._tokenizer = vision._clip_extractor, clip.tokenize
    models = [vision._clip_extractor]
    if manifest["text_only"]:
        models[0].eval().requires_grad_(False)
        return text, None, models

    if any(shutil.which(tool) is None for tool in ("ffmpeg", "ffprobe")):
        raise FileNotFoundError("Visual feature extraction requires ffmpeg and ffprobe on PATH")
    slowfast = SlowFast(device, str(_resolve_recorded_path(manifest["encoders"]["slowfast"]["path"])))
    models.append(slowfast._slowfast_extractor)
    for model in models:
        model.eval().requires_grad_(False)

    def batch_forward(module, value):
        return functional.batch_norm(value, None, None, module.weight, module.bias, True, 0.0, module.eps)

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
        return {
            "duration": duration,
            "frames_length": round(duration * fps),
            "fps": math.floor(fps),
            "width": int(stream["width"]),
            "height": int(stream["height"]),
        }

    class ClipFrames(CLIPLoader):
        _video_info = video_info

    class SlowFastFrames(SlowFastLoader):
        _video_info = video_info

    clip_frames = ClipFrames(2, 0.5, 224, "cpu")
    slowfast_frames = SlowFastFrames(2, 30, 224, "cpu")

    def visual(path: Path):
        clip_features = vision(clip_frames(str(path))).float().cpu().numpy()
        slowfast_features = slowfast(slowfast_frames(str(path)), bsz=45).float().cpu().numpy()
        n = min(len(clip_features), len(slowfast_features))
        arrays = [{"features": clip_features[:n]}, {"features": slowfast_features[:n]}]
        return arrays, {"raw_lengths": [len(clip_features), len(slowfast_features)], "length": n}

    return text, visual, models


def state_digest(models: list) -> str:
    digest = hashlib.sha256()
    for model in models:
        for name, tensor in model.state_dict().items():
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def validate_arrays(kind: str, arrays: list[dict]) -> None:
    import numpy as np

    if kind == "video":
        clip_arr, slowfast_arr = (item["features"] for item in arrays)
        good = clip_arr.shape == (len(clip_arr), 512) and slowfast_arr.shape == (len(clip_arr), 2304) and len(clip_arr) > 0
        values = (clip_arr, slowfast_arr)
    else:
        features, mask = arrays[0]["last_hidden_state"], arrays[0]["attention_mask"]
        good = features.shape == (77, 512) and mask.shape == (77,) and mask.sum() > 0
        values = (features, mask)
    if not good or not all(np.isfinite(value).all() for value in values):
        raise ValueError(f"Invalid {kind} feature shape or values")


def run_worker(output: Path, shard: int = 0, device: str = "cuda:0") -> dict:
    """Run one sharded feature-extraction worker."""
    import torch

    output = Path(output).expanduser().resolve()
    manifest, digest = load_manifest(output)
    if not 0 <= shard < manifest["shards"]:
        raise ValueError(f"Expected shard in [0, {manifest['shards'] - 1}]")
    if manifest["extractor_sha256"] != sha256_file(Path(__file__)) or manifest["source_sha256"] != source_hashes():
        raise ValueError("Extraction source changed after prepare")
    for info in manifest["encoders"].values():
        if sha256_file(_resolve_recorded_path(info["path"])) != info["sha256"]:
            raise ValueError(f"Encoder SHA-256 mismatch: {info['path']}")

    with (output / ".extraction" / f"worker_{shard}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        videos, texts = _jobs(manifest)
        pending = videos[shard :: manifest["shards"]] + texts[shard :: manifest["shards"]]
        torch.set_num_threads(2)
        torch.manual_seed(2026)
        if device.startswith("cuda"):
            torch.cuda.set_device(torch.device(device))
        text, visual, models = initialize_encoders(manifest, device)
        frozen = state_digest(models)
        failures, extracted = [], 0
        for index, (kind, key, row) in enumerate(pending, 1):
            if _valid_item(output, digest, kind, key):
                continue
            for attempt in range(1, 4):
                try:
                    with torch.inference_mode():
                        if kind == "video":
                            path = _resolve_recorded_path(row["path"])
                            if sha256_file(path) != row["sha256"]:
                                raise ValueError(f"Source video SHA-256 changed: {path}")
                            arrays, metadata = visual(path)
                            metadata["source_sha256"] = row["sha256"]
                        else:
                            value, mask = text(row["query"])
                            arrays = [
                                {
                                    "last_hidden_state": value[0].float().cpu().numpy(),
                                    "attention_mask": mask[0].float().cpu().numpy(),
                                }
                            ]
                            metadata = {"query_sha256": hashlib.sha256(row["query"].encode()).hexdigest()}
                        validate_arrays(kind, arrays)
                        _save_item(output, digest, kind, key, arrays, metadata)
                    extracted += 1
                    break
                except Exception as error:
                    print(f"{kind}/{key} attempt {attempt}: {error}", flush=True)
                    if attempt == 3:
                        failures.append({"kind": kind, "key": key, "reason": str(error)})
            if index % 50 == 0:
                print(f"Shard {shard}: processed {index}/{len(pending)} assigned items", flush=True)
        unchanged = state_digest(models) == frozen
        record = {
            "manifest_sha256": digest,
            "encoder_state_unchanged": unchanged,
            "encoder_state_sha256": frozen,
            "assigned": len(pending),
            "extracted": extracted,
            "failures": failures,
        }
        atomic_json(output / ".extraction" / f"worker_{shard}.json", record)
        if failures or not unchanged:
            raise RuntimeError(f"Shard {shard} failed: {len(failures)} items, frozen encoder intact: {unchanged}")
        print(f"Shard {shard}: {extracted} newly extracted items, {len(pending)} assigned.")
        return record


def verify_extraction(output: Path) -> dict:
    """Verify every extracted `.npz` file, filtered label split, and worker status."""
    import numpy as np

    output = Path(output).expanduser().resolve()
    manifest, digest = load_manifest(output)
    for split, info in manifest["labels"].items():
        if sha256_file(output / "labels" / f"{split}.jsonl") != info["sha256"]:
            raise ValueError(f"Filtered label SHA-256 mismatch: {split}")
    for shard in range(manifest["shards"]):
        record = read_json(output / ".extraction" / f"worker_{shard}.json")
        if record["manifest_sha256"] != digest or record["failures"] or not record["encoder_state_unchanged"]:
            raise ValueError(f"Shard {shard} has not completed successfully")
    videos, texts = _jobs(manifest)
    for kind, key, _ in videos + texts:
        if not _valid_item(output, digest, kind, key):
            raise ValueError(f"Missing or corrupt {kind} features: {key}")
        arrays = []
        for name in _feature_paths(kind, key):
            with np.load(output / name) as archive:
                arrays.append(dict(archive))
        validate_arrays(kind, arrays)
    summary = {
        "passed": True,
        "manifest_sha256": digest,
        "labels": manifest["labels"],
        "videos": len(manifest["videos"]),
        "queries": len(manifest["queries"]),
    }
    atomic_json(output / ".extraction/VERIFIED.json", summary)
    print(f"Verified {len(manifest['videos'])} video pairs and {len(manifest['queries'])} text features.")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "worker", "verify"))
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "runs/features_full")
    parser.add_argument("--labels-dir", type=Path)
    parser.add_argument("--video-root", type=Path)
    parser.add_argument("--split", nargs="+", choices=("train", "val", "test"), default=("train", "val", "test"))
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--keep-all-videos", action="store_true", help="Use all label rows without default exclusions")
    parser.add_argument("--limit-videos", type=int, help="Prepare a small pilot over the first IDs in sorted order")
    parser.add_argument("--clip-weights", type=Path, default=DEFAULT_ENCODERS_DIR / "ViT-B-32.pt")
    parser.add_argument("--slowfast-weights", type=Path, default=DEFAULT_ENCODERS_DIR / "SLOWFAST_8x8_R50.pkl")
    parser.add_argument("--protocol-json", type=Path, default=None, help="Optional protocol JSON override")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args(argv)
    if args.shards < 1 or (args.limit_videos is not None and args.limit_videos < 1):
        parser.error("--shards and --limit-videos must be positive")
    output = args.output.expanduser().resolve()
    if args.action == "prepare":
        proto = read_json(args.protocol_json) if args.protocol_json else None
        prepare_extraction(
            output=output,
            labels_dir=args.labels_dir,
            video_root=args.video_root,
            splits=tuple(args.split),
            text_only=args.text_only,
            keep_all_videos=args.keep_all_videos,
            limit_videos=args.limit_videos,
            clip_weights=args.clip_weights,
            slowfast_weights=args.slowfast_weights,
            shards=args.shards,
            protocol=proto,
        )
    elif args.action == "worker":
        run_worker(output=output, shard=args.shard, device=args.device)
    else:
        verify_extraction(output=output)


if __name__ == "__main__":
    main()
