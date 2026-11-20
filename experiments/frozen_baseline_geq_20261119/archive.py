#!/usr/bin/env python3
"""Collect the release checkpoints and package selected frozen-GEQ models."""

import argparse
import csv
import errno
import os
from pathlib import Path
import shutil
import sys

import torch

HERE = Path(__file__).resolve().parent
DMMA = HERE.parent / "frozen_dmma_geq_20261119"
sys.path.insert(0, str(DMMA))
from stage2 import BACKBONES, REPRO, ROOT, ck, get_config
from soccergmr.io import dump_json, read_json, sha256

ARCHIVE = ROOT / "checkpoints/geq_ablation_20261119"
BRANCH = "experiments/drive-clean-reproduction-20261114"
RELEASE_METHODS = {
    "baseline": "baseline",
    "e9": "baseline_dmma",
    "e9_geq": "baseline_dmma_geq/joint_release",
}
FROZEN_METHODS = {
    "baseline": ("baseline_geq", HERE / "outputs", "baseline"),
    "e9": ("baseline_dmma_geq/frozen", DMMA / "outputs", "dmma"),
}


def update_manifest(record):
    path = ARCHIVE / "manifest.json"
    manifest = read_json(path) if path.exists() else {"release_branch": BRANCH, "checkpoints": {}}
    manifest["checkpoints"][record["path"]] = record
    manifest["counts"] = {
        method: sum(row["method"] == method for row in manifest["checkpoints"].values())
        for method in (*RELEASE_METHODS.values(), *(dirs[0] for dirs in FROZEN_METHODS.values()))
    }
    dump_json(path, manifest)


def source_path(row, resolved):
    backbone, method, name = row["backbone"], row["method"], row["filename"]
    candidates = [
        ROOT / "checkpoints" / backbone / method / name,
        ROOT / "reproduction/paper_tables/native_checkpoints" / backbone / ("dmma" if method == "e9" else method) / name,
    ]
    if (backbone, method) in resolved:
        candidates.append(resolved[backbone, method])
    for path in dict.fromkeys(candidates):
        if path.is_file() and path.stat().st_size == int(row["size_bytes"]) and sha256(path) == row["sha256"]:
            return path
    raise FileNotFoundError(f"No release-manifest match for {backbone}/{method}/{name}: {candidates}")


def archive_release():
    manifest = REPRO / "manifests/required_checkpoints.tsv"
    with manifest.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    resolves = ROOT / "experiments/query_style_sensitivity_20261115/work/resolved_inputs.json"
    known = {(r["backbone"], r["method"]): Path(r["path"]) for r in read_json(resolves)["checkpoints"]}
    with ck.run_lock(ARCHIVE):
        for method in (*RELEASE_METHODS.values(), *(dirs[0] for dirs in FROZEN_METHODS.values())):
            for backbone in BACKBONES:
                (ARCHIVE / method / backbone).mkdir(parents=True, exist_ok=True)
        for row in rows:
            backbone, method = row["backbone"], row["method"]
            archive_method = RELEASE_METHODS[method]
            destination = ARCHIVE / archive_method / backbone / row["filename"]
            if not destination.exists():
                source = source_path(row, known)
                try:
                    os.link(source, destination)
                except OSError as error:
                    if error.errno != errno.EXDEV:
                        raise
                    temporary = destination.with_suffix(destination.suffix + ".tmp")
                    shutil.copyfile(source, temporary)
                    os.replace(temporary, destination)
            if sha256(destination) != row["sha256"]:
                raise ValueError(f"Release hash mismatch in archive: {destination}")
            update_manifest({
                **row, "release_variant": method, "method": archive_method,
                "path": destination.relative_to(ARCHIVE).as_posix(),
            })
    print(f"Verified original 24 checkpoints in {ARCHIVE}", flush=True)


def package(variant, backbone):
    method, experiment, base_key = FROZEN_METHODS[variant]
    inputs = read_json(experiment / "inputs.json")
    source = inputs["checkpoints"][backbone]
    run = experiment / "runs" / backbone
    done = read_json(run / "complete.json")
    head_file = run / "best.pt"
    if sha256(head_file) != done["best_sha256"]:
        raise ValueError(f"GEQ head checkpoint hash mismatch: {head_file}")
    head = ck.load(head_file, identity=done["identity"], stage=f"frozen_{base_key}_geq")
    base_file = ARCHIVE / RELEASE_METHODS[variant] / backbone / source["filename"]
    if source["method"] != variant or sha256(base_file) != source["sha256"] or head[f"{base_key}_sha256"] != source["sha256"]:
        raise ValueError(f"Stage 1 checkpoint hash mismatch: {base_file}")
    destination = ARCHIVE / method / backbone / "best.pt"
    config = get_config(backbone, Path(inputs["data_root"]), variant)
    # Store a self-contained model state and a portable configuration.
    portable_config = {**config, "data": {**config["data"],
        "splits": {
            "train": "${SOCCERGMR_DATA}/labels/Standard/train.jsonl",
            "val": "${SOCCERGMR_DATA}/labels/Standard/val.jsonl",
            "test_standard": "${SOCCERGMR_DATA}/labels/Standard/test.jsonl",
            "test_full": "${SOCCERGMR_DATA}/labels/Full/test.jsonl",
        },
        "features": {"standard": "${SOCCERGMR_DATA}/features/Standard", "full": "${SOCCERGMR_DATA}/features/Full"},
    }}
    with ck.run_lock(ARCHIVE):
        checkpoint_path = destination.relative_to(ARCHIVE).as_posix()
        records = read_json(ARCHIVE / "manifest.json")["checkpoints"]
        record = records.get(checkpoint_path)
        if record and record["head_sha256"] == done["best_sha256"] and destination.is_file() and sha256(destination) == record["sha256"]:
            print(f"Verified previously packaged {method}/{backbone}", flush=True)
            return
        base = torch.load(base_file, map_location="cpu", weights_only=False)["model"]
        weights = {f"base.{k}": v for k, v in base.items()}
        weights.update({f"geq.{k}": v for k, v in head["geq"].items()})
        ck.save(destination, {
            "model": weights, "config": portable_config, "backbone": backbone,
            "method": method, "native_variant": variant, "epoch": head["epoch"],
            "localization_checkpoint_sha256": source["sha256"], "head_checkpoint_sha256": done["best_sha256"],
            "localization_state_sha256": head[f"{base_key}_state_sha256"], "validation_metrics": head["val"],
        })
        dump_json(destination.with_name("config.json"), portable_config)
        update_manifest({
            "path": checkpoint_path, "backbone": backbone, "method": method, "sha256": sha256(destination),
            "size_bytes": destination.stat().st_size, "native_variant": variant, "best_epoch": head["epoch"],
            "base_path": base_file.relative_to(ARCHIVE).as_posix(),
            "base_sha256": source["sha256"], "head_sha256": done["best_sha256"],
        })
    print(f"Packaged {method}/{backbone}: {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("release")
    frozen = sub.add_parser("package")
    frozen.add_argument("variant", choices=FROZEN_METHODS)
    frozen.add_argument("backbone", choices=BACKBONES)
    args = parser.parse_args()
    if args.action == "release":
        archive_release()
    else:
        package(args.variant, args.backbone)
