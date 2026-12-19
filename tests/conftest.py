"""Shared pytest configuration for the UniGMR test suite.

Markers
-------
- ``assets``: requires the external Soccer-GMR data / checkpoints / recorded assets
  (local symlinks created by ``scripts/setup_symlinks.sh`` or ``$UNIGMR_ASSETS``).
- ``gpu``:    requires at least one CUDA device.
- ``live``:   long-running live end-to-end evaluation (skipped with ``UNIGMR_SKIP_LIVE=1``).

Environment
-----------
- ``UNIGMR_TEST_DEVICES``         (default ``cuda:0,cuda:1`` if 2 GPUs else ``cuda:0``)
- ``UNIGMR_TEST_JOBS_PER_DEVICE`` (default ``4``)
- ``UNIGMR_SKIP_LIVE=1``          skip all ``live`` tests.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
# Ensure subprocesses spawned by tests can import ``unigmr`` without installation.
os.environ["PYTHONPATH"] = os.pathsep.join(
    [str(SRC_DIR), *[p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and p != str(SRC_DIR)]]
)
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")


def _assets_available() -> bool:
    from unigmr.paths import get_checkpoints_dir, label_path

    return get_checkpoints_dir().is_dir() and label_path("val").is_file()


def _cuda_count() -> int:
    try:
        import torch

        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:  # pragma: no cover - defensive
        return 0


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "assets: requires external datasets/checkpoints")
    config.addinivalue_line("markers", "gpu: requires a CUDA device")
    config.addinivalue_line("markers", "live: long-running live end-to-end evaluation")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    has_assets = _assets_available()
    n_gpu = _cuda_count()
    skip_live = os.environ.get("UNIGMR_SKIP_LIVE", "0") == "1"
    for item in items:
        if "assets" in item.keywords and not has_assets:
            item.add_marker(pytest.mark.skip(reason="UniGMR assets (data/checkpoints) not available"))
        if "gpu" in item.keywords and n_gpu == 0:
            item.add_marker(pytest.mark.skip(reason="No CUDA device available"))
        if "live" in item.keywords and skip_live:
            item.add_marker(pytest.mark.skip(reason="UNIGMR_SKIP_LIVE=1"))


@pytest.fixture(scope="session")
def test_devices() -> list[str]:
    raw = os.environ.get("UNIGMR_TEST_DEVICES")
    if raw:
        return [d.strip() for d in raw.replace(" ", ",").split(",") if d.strip()]
    return ["cuda:0", "cuda:1"] if _cuda_count() >= 2 else ["cuda:0"]


@pytest.fixture(scope="session")
def jobs_per_device() -> int:
    return int(os.environ.get("UNIGMR_TEST_JOBS_PER_DEVICE", "4"))
