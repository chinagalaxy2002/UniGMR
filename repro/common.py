"""Paths and identifiers shared by the reproduction commands."""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT
RESULTS = ROOT / "results"
ASSETS = Path(os.environ.get("UNIGMR_ASSETS", ROOT)).expanduser().resolve()
EXPERIMENTS = RELEASE / "experiments"
RECORDED = ASSETS / "recorded"
DELIVERY = ASSETS / "evidence/delivery"
DATA = ASSETS / "data"
FEATURES = DATA / "SoccerGMR_release_data_20261113/features"
STANDARD_FEATURES = Path(os.environ.get("UNIGMR_STANDARD_FEATURES", FEATURES / "Standard")).expanduser().resolve()
FULL_FEATURES = Path(os.environ.get("UNIGMR_FULL_FEATURES", FEATURES / "Full")).expanduser().resolve()
STYLES = ("question", "noun_phrase", "keyword", "verbose")
TESTS = ("test_standard", "test_full", *STYLES)
BACKBONES = ("moment_detr", "qd_detr", "cg_detr", "sim_detr", "eatr", "bm_detr", "bam_detr", "uvcom")
METHODS = {
    "baseline": "Baseline",
    "baseline-original": "Baseline (original)",
    "baseline-geq": "+ GEQ (AUROC)",
    "dmma": "+ DMMA (main)",
    "dmma-geq": "+ DMMA + GEQ (Replace)",
    "joint-ft": "UniGMR (Joint FT)",
    "unigmr": "UniGMR",
}
MASKS = ("none", "A", "B", "C", "BC", "AC", "AB", "ABC")


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def asset(path):
    location = ASSETS / path
    if not location.is_file():
        raise FileNotFoundError(f"Required asset: {location}. Set UNIGMR_ASSETS to the root of your local input bundle.")
    return location


def label(split):
    return DATA / "labels" / f"{split}.jsonl"


def feature_root(split):
    if split in STYLES:
        return DATA / "query_style_text_features" / split
    return FULL_FEATURES if split == "test_full" else STANDARD_FEATURES


def output_dir(requested, default):
    path = (requested or (ROOT / "runs" / default)).resolve()
    if path == ROOT or ROOT.is_relative_to(path):
        raise ValueError(f"Use a separate output directory: {path}")
    if path.is_relative_to(ROOT) and not path.is_relative_to(ROOT / "runs"):
        raise ValueError(f"Outputs inside the bundle must be in runs/: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def table_entry(method, backbone):
    manuscript_method = METHODS.get(method, method)
    for row in rows(RESULTS / "table_methods.csv"):
        if row["backbone"] == backbone and row["method"] == manuscript_method:
            return row
    raise ValueError(f"No published weight for {method}/{backbone}")


def setup_sources(base=None):
    if base and "/dmma_abc/" in base:
        source = RELEASE / "ablations/e9_abc/src"
    elif base and "/baseline_continued_main/" in base:
        source = ROOT / "code/baseline_continuation/src"
    else:
        source = RELEASE / "src"
    sys.path[:0] = [
        str(source),
        str(EXPERIMENTS / "geq_operating_points_20261119"),
        str(EXPERIMENTS / "frozen_dmma_geq_20261119"),
        str(RELEASE / "reproduction/drive_clean_reproduction_20261114/scripts"),
    ]


def model_config(entry, split):
    base = Path(entry["base"])
    group = base.parent.parent.relative_to("checkpoints")
    backbone = entry["backbone"]
    config = ROOT / "configs" / group / f"{backbone}.json"
    if not config.is_file() and group == Path("dmma_abc/ABC"):
        config = ROOT / "configs/dmma_main" / f"{backbone}.json"
    result = read(config)
    result["_method"] = "baseline" if str(group).startswith("baseline") else "e9"
    result["architecture"]["use_query_cgp"] = False
    result["protocol"]["workers"] = 0
    return configure_data(result, split)


def configure_data(result, split):
    result["data"]["splits"] = {
        name: str(label(name)) for name in ("stage2_train", "val", *TESTS)
    }
    result["data"]["splits"]["train"] = str(label("stage2_train"))
    result["data"]["features"] = {
        "standard": str(feature_root(split if split != "test_full" else "test_standard")),
        "full": str(feature_root("test_full")),
    }
    return result


def trained_model_config(path, backbone, method):
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = dict(saved.get("config", {}))
    family = "baseline" if method.startswith("baseline") else "e9"
    saved_method = config.get("_method")
    if saved_method is None:
        config["_method"] = family
        saved_method = family
    if saved.get("stage") != "gmr" or config.get("backbone") != backbone or saved_method != family:
        raise ValueError(f"Expected a trained {backbone}/{family} Stage-1 checkpoint: {path}")
    config["architecture"]["use_query_cgp"] = False
    config["protocol"]["workers"] = 0
    return configure_data(config, "val")
