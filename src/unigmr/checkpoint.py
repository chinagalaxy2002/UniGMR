"""Atomic checkpoints, deterministic seeding, and backwards-compatible weight loading.

Supports 100% of released UniGMR ``format=1`` checkpoints (Stage-1 Baseline,
+DMMA, 2^3 ABC ablations, capacity/L_bind controls, -SA+QD, Stage-2 Frozen GEQ,
Joint FT, AMR two-stage pretrain/distill, QV-M²-GMR) as well as upstream
``.ckpt`` baseline files (``moment_detr/best.ckpt``, ``eatr/best.ckpt``,
``sim_detr/model_best.ckpt``, ``flashvtg/baseline.ckpt``).
"""
from __future__ import annotations

import contextlib
import fcntl
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch import nn

from .io import fingerprint, sha256

FORMAT: int = 1


@contextlib.contextmanager
def run_lock(directory: str | Path):
    """Exclusive non-blocking lock on a training run directory."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    with (target / ".run.lock").open("w", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another worker owns run directory: {target}") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def seed_all(seed: int) -> None:
    """Seed Python, NumPy, PyTorch CPU/CUDA with deterministic flags."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def rng_state(generator: torch.Generator) -> dict[str, Any]:
    """Capture full RNG state for exact epoch-boundary resume."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loader": generator.get_state(),
    }


def restore_rng(state: dict[str, Any], generator: torch.Generator) -> None:
    """Restore full RNG state captured by ``rng_state``."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda"):
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Resume requires the same number of visible CUDA devices")
        torch.cuda.set_rng_state_all(state["cuda"])
    generator.set_state(state["loader"])


def save(path: str | Path, payload: dict[str, Any]) -> None:
    """Atomically write a ``format=1`` checkpoint with fsync."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with temp.open("wb") as handle:
            torch.save({"format": FORMAT, **payload}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, target)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def load(
    path: str | Path,
    identity: str | None = None,
    stage: str | None = None,
    allow_legacy: bool = False,
) -> dict[str, Any]:
    """Load a checkpoint dict from disk.

    Set ``allow_legacy=True`` when loading upstream ``.ckpt`` baselines that
    predate the ``format=1`` envelope.
    """
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected dict checkpoint at {ckpt_path}, got {type(checkpoint).__name__}")
    fmt = checkpoint.get("format")
    if fmt != FORMAT:
        if not allow_legacy:
            raise ValueError(
                f"Unsupported checkpoint format={fmt!r} at {ckpt_path}; pass allow_legacy=True for .ckpt files"
            )
    if identity is not None and checkpoint.get("identity") != identity:
        raise ValueError(
            f"Checkpoint identity mismatch at {ckpt_path}: "
            f"expected {identity!r}, got {checkpoint.get('identity')!r}"
        )
    if stage is not None and checkpoint.get("stage") != stage:
        raise ValueError(
            f"Wrong checkpoint stage at {ckpt_path}: expected {stage!r}, got {checkpoint.get('stage')!r}"
        )
    return checkpoint


def extract_state_dict(
    checkpoint: dict[str, Any],
    preferred_keys: tuple[str, ...] = ("model", "geq", "state_dict", "model_state_dict"),
) -> dict[str, torch.Tensor]:
    """Extract tensor state_dict from a loaded checkpoint dictionary."""
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected dict checkpoint, got {type(checkpoint).__name__}")
    for key in preferred_keys:
        candidate = checkpoint.get(key)
        if isinstance(candidate, dict) and candidate and all(torch.is_tensor(v) for v in candidate.values()):
            return candidate
    if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
        return checkpoint
    raise KeyError(f"No state_dict found under {preferred_keys}; top-level keys={sorted(checkpoint.keys())}")


def load_model_weights(
    model: nn.Module,
    checkpoint_or_path: str | Path | dict[str, Any],
    strict: bool = True,
    state_dict_key: str | None = None,
) -> tuple[list[str], list[str]]:
    """Load state dict into ``model`` with optional strictness and return ``(missing, unexpected)``."""
    if isinstance(checkpoint_or_path, (str, Path)):
        ckpt_path = Path(checkpoint_or_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    else:
        ckpt = checkpoint_or_path
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected dict checkpoint, got {type(ckpt).__name__}")
    if state_dict_key is not None:
        if state_dict_key not in ckpt:
            raise KeyError(
                f"State dict key {state_dict_key!r} not found in checkpoint; available keys={sorted(ckpt.keys())}"
            )
        state_dict = ckpt[state_dict_key]
    else:
        state_dict = extract_state_dict(ckpt)
    incompatible = model.load_state_dict(state_dict, strict=strict)
    return list(incompatible.missing_keys), list(incompatible.unexpected_keys)


def _infer_adapter_from_state_dict(state_dict: dict[str, torch.Tensor], config: dict[str, Any]) -> None:
    """Ensure ``config['architecture']`` matches adapter weights present in ``state_dict``."""
    keys = state_dict.keys()
    has_mlp_shell = any(
        k.endswith("query_cgp.fc1.weight") or k.endswith("interlayer_adapter.fc1.weight") for k in keys
    )
    has_dmma = any(
        k.endswith("query_cgp.residual_fc.weight") or k.endswith("interlayer_adapter.residual_fc.weight")
        for k in keys
    )
    arch = config["architecture"]
    if has_mlp_shell:
        arch["interlayer_adapter_type"] = "mlp_shell"
    elif has_dmma and not arch.get("interlayer_adapter_type"):
        arch["interlayer_adapter_type"] = "dmma"
    elif not has_mlp_shell and not has_dmma:
        arch["interlayer_adapter_type"] = None
    if config.get("backbone") == "amr":
        arch["stage"] = "distill" if any("new_query_embed" in k for k in keys) else "pretrain"


def load_trained_model(
    backbone: str,
    checkpoint_path: str | Path,
    geq_checkpoint_path: str | Path | None = None,
    experiment: str | None = None,
    device: str | torch.device = "cpu",
    verify_hash: bool = True,
    is_joint_ft: bool = False,
    split: str = "val",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load any trained UniGMR / Baseline / Ablation / GEQ / AMR model strictly.

    Returns ``(model.eval(), config)``.
    """
    from .backbones.registry import build, get_spec
    from .config import config_from_checkpoint
    from .modules.geq import GEQFull

    ckpt_file = Path(checkpoint_path)
    saved = load(ckpt_file, allow_legacy=True)
    config = config_from_checkpoint(ckpt_file, backbone=backbone, experiment=experiment, split=split)
    if experiment is not None and (experiment.startswith("abc-") or experiment.startswith("abc/")):
        mask = experiment.replace("abc-", "").replace("abc/", "")
        config["architecture"]["abc_active_modules"] = "none" if mask.lower() == "none" else mask.upper()

    state_dict = extract_state_dict(saved, preferred_keys=("model", "state_dict", "model_state_dict"))
    joint_ft = is_joint_ft or saved.get("stage") == "gmr_geq" or any(k.startswith("geq.") for k in state_dict)

    _infer_adapter_from_state_dict(state_dict, config)
    base, _ = build(config, device=device)

    if joint_ft:
        wrapped = GEQFull(base, get_spec(backbone), freeze_base=False).to(device)
        wrapped.load_state_dict(state_dict, strict=True)
        return wrapped.eval(), config

    base.load_state_dict(state_dict, strict=True)

    if geq_checkpoint_path is not None:
        head_file = Path(geq_checkpoint_path)
        head = load(head_file, allow_legacy=False)
        if "geq" not in head or not isinstance(head["geq"], dict):
            raise KeyError(
                f"GEQ checkpoint {head_file} is missing 'geq' state_dict; keys={sorted(head.keys())}"
            )
        if verify_hash:
            base_sha = sha256(ckpt_file)
            expected_sha = head.get("dmma_sha256") or head.get("baseline_sha256") or head.get("s1_best_sha256")
            if expected_sha is not None and expected_sha != base_sha:
                raise ValueError(
                    f"GEQ head {head_file} expects Stage-1 sha256={expected_sha}, "
                    f"but {ckpt_file} has sha256={base_sha}"
                )
        wrapped = GEQFull(base, get_spec(backbone), freeze_base=True).to(device)
        wrapped.geq.load_state_dict(head["geq"], strict=True)
        return wrapped.eval(), config

    return base.eval(), config


def source_identity() -> str:
    """SHA-256 fingerprint of all Python files in ``unigmr``."""
    root = Path(__file__).parent
    return fingerprint({str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*.py"))})


def asset_identity(datasets) -> str:
    """SHA-256 fingerprint of all label and feature files referenced by ``datasets``."""
    paths = set()
    for dataset in datasets:
        paths.add(dataset.path)
        for row in dataset.data:
            paths.update(dataset.feature_paths(row))
    return fingerprint({str(p): sha256(p) for p in sorted(paths)})
