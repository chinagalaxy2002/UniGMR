"""Strict validation-only checkpoint selector; ties count as non-improvements."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


@dataclass
class Selector:
    """Validation-only early-stopping tracker."""

    metric: str
    patience: int
    mode: str = "max"  # "max" for mAP / AUROC, "min" for Orc-gap
    best: float = float("-inf")
    best_epoch: int = 0
    stale: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("min", "max"):
            raise ValueError(f"Unsupported mode: {self.mode!r}; expected 'min' or 'max'")
        if self.patience < 1:
            raise ValueError(f"patience must be >= 1, got {self.patience}")
        if self.best == float("inf") and self.mode == "max":
            self.best = float("-inf")
        elif self.best == float("-inf") and self.mode == "min":
            self.best = float("inf")

    def update(self, epoch: int, value: float) -> dict[str, Any]:
        if not math.isfinite(value):
            raise ValueError(f"Non-finite validation selection score: {value}")
        improved = value < self.best if self.mode == "min" else value > self.best
        if improved:
            self.best = float(value)
            self.best_epoch = int(epoch)
            self.stale = 0
        else:
            self.stale += 1
        return {
            "epoch": int(epoch),
            "score": float(value),
            "best": self.best,
            "best_epoch": self.best_epoch,
            "improved": improved,
            "stale": self.stale,
            "stop": self.stale >= self.patience,
            "metric": self.metric,
            "patience": self.patience,
            "mode": self.mode,
        }

    def state_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "Selector":
        return cls(**state)


def score(stage: str, metrics: dict[str, Any]) -> float:
    """Extract scalar validation selection metric for a given training stage."""
    if stage == "gmr":
        return float(metrics["brief"]["mAP"])
    if stage == "gmr_geq":
        return float(metrics["orc_gap"]["gap_pct"])
    if stage in ("frozen_geq", "frozen_dmma_geq", "frozen_baseline_geq"):
        if "auroc" in metrics:
            return float(metrics["auroc"])
        return float(metrics["brief"]["auroc"])
    raise ValueError(f"Unknown selection stage: {stage!r}")
