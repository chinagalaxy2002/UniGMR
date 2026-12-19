"""Hierarchical, validated experiment and backbone configuration loader."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
from typing import Any

from .io import fingerprint, read_json
from .paths import BACKBONES, CONFIGS_DIR, feature_root, label_path

DEFAULT_PROTOCOL: dict[str, Any] = {
    "seed": 2023,
    "batch_size": 8,
    "eval_batch_size": 8,
    "accumulation": 1,
    "workers": 2,
    "max_epochs": 200,
    "patience": 50,
    "validation_every": 1,
    "learning_rate": 3e-5,
    "weight_decay": 1e-4,
    "gradient_clip": 0.1,
    "geq_max_epochs": 200,
    "geq_patience": 20,
    "geq_lr_native": 1e-5,
    "geq_lr_head": 3e-5,
    "thresholds": [0.4, 0.5, 0.6],
    "amp": False,
}

DEFAULT_DATA_META: dict[str, Any] = {
    "max_video_tokens": 128,
    "max_text_tokens": 32,
    "clip_seconds": 2.0,
    "full_label": "Full Test",
}

_SANITIZE_ARCH_KEYS: tuple[str, ...] = (
    "train_path",
    "eval_path",
    "test_path",
    "v_feat_dirs",
    "t_feat_dir",
    "results_dir",
    "results_root",
    "resume",
    "ckpt_filepath",
)


class Options(dict):
    """Dictionary supporting both dot access and membership tests for native builders."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a deep copy of ``base``."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _sanitize_architecture(architecture: dict[str, Any]) -> dict[str, Any]:
    arch = deepcopy(architecture)
    for key in _SANITIZE_ARCH_KEYS:
        if key in arch:
            arch[key] = None
    return arch


def _validate_protocol(protocol: dict[str, Any]) -> dict[str, Any]:
    unknown = set(protocol) - set(DEFAULT_PROTOCOL)
    if unknown:
        raise ValueError(f"Unknown protocol keys: {sorted(unknown)}")
    merged = dict(DEFAULT_PROTOCOL, **protocol)
    if list(merged["thresholds"]) != [0.4, 0.5, 0.6]:
        raise ValueError("GEQ selection thresholds must be [0.4, 0.5, 0.6]")
    if merged["geq_patience"] < 1:
        raise ValueError("geq_patience must be positive")
    for name in (
        "batch_size",
        "eval_batch_size",
        "accumulation",
        "max_epochs",
        "geq_max_epochs",
        "patience",
        "validation_every",
    ):
        if merged[name] < 1:
            raise ValueError(f"{name} must be positive")
    if merged["validation_every"] != 1:
        raise ValueError("Epoch patience requires a complete Val evaluation every epoch")
    if merged["amp"]:
        raise ValueError("AMP is disabled in the validated primary protocol")
    return merged


def configure_data(
    config: dict[str, Any],
    split: str = "val",
    data_root: str | Path | None = None,
) -> dict[str, Any]:
    """Populate ``config['data']['splits']`` and ``config['data']['features']`` cleanly."""
    data = dict(DEFAULT_DATA_META, **config.get("data", {}))
    if data_root is not None:
        root = Path(data_root).expanduser().resolve()
        labels_dir = root / "labels"
        data["splits"] = {
            "train": str(labels_dir / "stage2_train.jsonl"),
            "val": str(labels_dir / "val.jsonl"),
            "test_standard": str(labels_dir / "test_standard.jsonl"),
            "test_full": str(labels_dir / "test_full.jsonl"),
        }
        feat_base = root / "SoccerGMR_release_data_20261113/features"
        std_feat = (
            root / "query_style_text_features" / split
            if split in ("question", "noun_phrase", "keyword", "verbose")
            else feat_base / "Standard"
        )
        data["features"] = {
            "standard": str(std_feat),
            "full": str(feat_base / "Full"),
        }
    else:
        data["splits"] = {
            "train": str(label_path("train")),
            "val": str(label_path("val")),
            "test_standard": str(label_path("test_standard")),
            "test_full": str(label_path("test_full")),
            "question": str(label_path("question")),
            "noun_phrase": str(label_path("noun_phrase")),
            "keyword": str(label_path("keyword")),
            "verbose": str(label_path("verbose")),
        }
        std_split = split if split != "test_full" else "test_standard"
        data["features"] = {
            "standard": str(feature_root(std_split)),
            "full": str(feature_root("test_full")),
        }
    config["data"] = data
    return config


def _resolve_experiment_path(experiment: str) -> Path:
    exp = experiment.strip()
    if exp.startswith("abc-"):
        mask = exp[4:]
        mask = "none" if mask.lower() == "none" else mask.upper()
        exp = f"abc/{mask}"
    elif exp.startswith("abc_"):
        mask = exp[4:]
        mask = "none" if mask.lower() == "none" else mask.upper()
        exp = f"abc/{mask}"
    candidate = CONFIGS_DIR / "experiments" / f"{exp}.json"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"Unknown experiment config {experiment!r} (looked for {candidate})")


def compose_config(
    backbone: str,
    experiment: str = "dmma",
    split: str = "val",
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compose a complete validated config from ``configs/backbones/<backbone>.json``
    and ``configs/experiments/<experiment>.json``.

    Per-backbone schedule exceptions (e.g., EaTR Baseline ``bs=32`` or Sim-DETR
    unified 200-ep Table 2(a) ablation) are handled automatically via optional
    ``protocol_overrides`` blocks inside the backbone/experiment JSONs.
    """
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}; choose from {BACKBONES}")

    base_path = CONFIGS_DIR / "backbones" / f"{backbone}.json"
    base_raw = read_json(base_path)
    exp_path = _resolve_experiment_path(experiment)
    exp_raw = read_json(exp_path)

    # Start with backbone defaults
    protocol = dict(DEFAULT_PROTOCOL, **base_raw.get("protocol", {}))
    architecture = _sanitize_architecture(base_raw.get("architecture", {}))
    data_meta = dict(DEFAULT_DATA_META, **base_raw.get("data", {}))

    # Apply backbone-specific per-experiment protocol overrides (e.g. EaTR baseline bs=32)
    exp_key = exp_raw.get("experiment", experiment).replace("-", "_")
    exp_family = exp_key.split("/")[0]
    bb_overrides = base_raw.get("experiment_overrides", {})
    for key in (exp_family, exp_key):
        if key in bb_overrides:
            ov = bb_overrides[key]
            if "protocol" in ov:
                protocol.update(ov["protocol"])
            if "architecture" in ov:
                architecture = deep_merge(architecture, ov["architecture"])

    # Apply experiment-level protocol & architecture overrides
    if "protocol" in exp_raw:
        protocol.update(exp_raw["protocol"])
    if "architecture" in exp_raw:
        architecture = deep_merge(architecture, exp_raw["architecture"])
    if "data" in exp_raw:
        data_meta = deep_merge(data_meta, exp_raw["data"])

    # Apply experiment-level per-backbone overrides (e.g. unified 200-ep for Sim-DETR in abc/)
    per_bb = exp_raw.get("backbone_overrides", {}).get(backbone, {})
    if "protocol" in per_bb:
        protocol.update(per_bb["protocol"])
    if "architecture" in per_bb:
        architecture = deep_merge(architecture, per_bb["architecture"])

    # Normalize method tag (used by data.py for Sim-DETR baseline truncation compatibility)
    method_tag = exp_raw.get("_method")
    if method_tag is None:
        method_tag = "baseline" if exp_family in ("baseline", "sa_qd") else "dmma"

    # Build final config
    config: dict[str, Any] = {
        "backbone": backbone,
        "experiment": exp_key,
        "_method": method_tag,
        "protocol": _validate_protocol(protocol),
        "architecture": _sanitize_architecture(architecture),
        "data": data_meta,
    }
    if "extra" in exp_raw:
        config["extra"] = deepcopy(exp_raw["extra"])

    if overrides:
        config = deep_merge(config, overrides)
        config["protocol"] = _validate_protocol(config["protocol"])
        config["architecture"] = _sanitize_architecture(config["architecture"])

    configure_data(config, split=split)
    config["identity"] = fingerprint(
        {
            "backbone": config["backbone"],
            "experiment": config["experiment"],
            "protocol": config["protocol"],
            "architecture": config["architecture"],
            "data": {k: config["data"][k] for k in ("max_video_tokens", "max_text_tokens", "clip_seconds")},
        }
    )
    return config


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a standalone JSON config or an override JSON specifying ``backbone``/``extends``."""
    cfg_path = Path(path).resolve()
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))

    # Hierarchical override config referencing a base backbone + experiment
    if "extends" in raw:
        ext = raw["extends"]
        backbone = raw.get("backbone") or ext.get("backbone")
        experiment = raw.get("experiment") or ext.get("experiment", "dmma")
        rest = {k: v for k, v in raw.items() if k not in ("extends", "backbone", "experiment", "description")}
        merged_overrides = deep_merge(rest, overrides or {})
        return compose_config(backbone, experiment=experiment, overrides=merged_overrides)

    backbone = raw["backbone"]
    if backbone not in BACKBONES:
        raise ValueError(f"Unknown backbone {backbone!r}; choose from {BACKBONES}")

    protocol = _validate_protocol(raw.get("protocol", {}))

    def _resolve_path(value: Any) -> str:
        expanded = os.path.expandvars(str(value))
        if "$" in expanded:
            raise ValueError(f"Unset environment variable in {value}")
        p = Path(expanded).expanduser()
        return str((cfg_path.parent / p).resolve()) if not p.is_absolute() else str(p.resolve())

    architecture_spec = raw.get("architecture")
    if architecture_spec is None:
        architecture = read_json(CONFIGS_DIR / "backbones" / f"{backbone}.json")["architecture"]
    elif isinstance(architecture_spec, dict):
        architecture = dict(architecture_spec)
    else:
        architecture = read_json(_resolve_path(architecture_spec))
    architecture = _sanitize_architecture(architecture)

    data_raw = raw.get("data")
    config: dict[str, Any] = {
        "backbone": backbone,
        "experiment": raw.get("experiment", "custom"),
        "_method": raw.get("_method", "baseline" if not architecture.get("interlayer_adapter_type") else "dmma"),
        "protocol": protocol,
        "architecture": architecture,
        "data": dict(DEFAULT_DATA_META),
    }

    if isinstance(data_raw, dict) and "splits" in data_raw and "features" in data_raw:
        data = dict(DEFAULT_DATA_META, **data_raw)
        data["splits"] = {k: _resolve_path(v) for k, v in data_raw["splits"].items()}
        data["features"] = {k: _resolve_path(v) for k, v in data_raw["features"].items()}
        config["data"] = data
    else:
        if isinstance(data_raw, dict):
            config["data"].update(data_raw)
        configure_data(config)

    if overrides:
        config = deep_merge(config, overrides)
        config["protocol"] = _validate_protocol(config["protocol"])

    config["identity"] = fingerprint(
        {
            "backbone": config["backbone"],
            "protocol": config["protocol"],
            "architecture": config["architecture"],
            "data": {k: config["data"][k] for k in ("max_video_tokens", "max_text_tokens", "clip_seconds")},
        }
    )
    return config


def config_from_checkpoint(
    ckpt_path: str | Path,
    backbone: str | None = None,
    experiment: str | None = None,
    split: str = "val",
) -> dict[str, Any]:
    """Reconstruct a live, runnable config from a saved checkpoint.

    Handles both UniGMR ``format==1`` checkpoints (with embedded ``config``) and
    upstream ``.ckpt`` baseline checkpoints (falling back to ``compose_config``).
    """
    import torch

    saved = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    embedded = saved.get("config") if isinstance(saved, dict) else None

    if isinstance(embedded, dict) and "backbone" in embedded and "architecture" in embedded:
        bb = backbone or embedded["backbone"]
        cfg = deepcopy(embedded)
        cfg["backbone"] = bb
        cfg["architecture"] = _sanitize_architecture(cfg["architecture"])
        cfg["architecture"]["use_query_cgp"] = False
        # Preserve canonical AMR stage ("pretrain" or "distill") if saved at checkpoint top-level
        if saved.get("amr_stage"):
            raw_stage = str(saved["amr_stage"]).lower()
            cfg["architecture"]["stage"] = "distill" if raw_stage.startswith("distill") else "pretrain"
        if saved.get("abc_active_modules"):
            cfg["architecture"]["abc_active_modules"] = saved["abc_active_modules"]
        # Normalize protocol safely (clamp workers=0 for deterministic inference)
        proto = dict(DEFAULT_PROTOCOL)
        proto.update({k: v for k, v in cfg.get("protocol", {}).items() if k in DEFAULT_PROTOCOL})
        cfg["protocol"] = proto
        if "_method" not in cfg:
            has_adapter = bool(cfg["architecture"].get("interlayer_adapter_type"))
            cfg["_method"] = "dmma" if has_adapter else "baseline"
        configure_data(cfg, split=split)
        return cfg

    if backbone is None:
        raise ValueError(f"Checkpoint {ckpt_path} has no embedded config; pass `backbone` explicitly.")

    inferred_exp = experiment
    if inferred_exp is None:
        if isinstance(saved, dict) and saved.get("abc_active_modules"):
            inferred_exp = f"abc/{saved['abc_active_modules']}"
        else:
            inferred_exp = "baseline"
    cfg = compose_config(backbone, experiment=inferred_exp, split=split)
    if isinstance(saved, dict) and saved.get("amr_stage"):
        raw_stage = str(saved["amr_stage"]).lower()
        cfg["architecture"]["stage"] = "distill" if raw_stage.startswith("distill") else "pretrain"
    return cfg
