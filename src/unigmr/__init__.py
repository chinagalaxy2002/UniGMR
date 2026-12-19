"""UniGMR: Unified Multi-Moment Modeling and Existence Decoupling for Generalized Moment Retrieval."""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")

from .paths import BACKBONES, BACKBONE_DISPLAY_NAMES

__version__ = "1.0.0"

__all__ = ["__version__", "BACKBONES", "BACKBONE_DISPLAY_NAMES"]
