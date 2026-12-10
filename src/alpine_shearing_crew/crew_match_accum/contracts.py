"""Contracts for micro-batch crew-assignment ranking gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from alpine_shearing_crew.valley_shard_sum.contracts import (
    ValleyReductionSummary,
    ValleyShardPartial,
)

DEFAULT_DISPATCH_WEIGHTS: tuple[float, float, float, float] = (0.45, -0.35, -0.25, -0.30)


class EpochFenceViolationError(RuntimeError):
    """Raised when a micro-batch targets a stale dispatch epoch or fence generation."""


@dataclass(frozen=True)
class DispatchWeights:
    """Versioned 4-D ranking parameter vector fenced by epoch and generation."""

    weights: tuple[float, float, float, float] = DEFAULT_DISPATCH_WEIGHTS
    epoch_id: int = 0
    fence_generation: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": list(self.weights),
            "epoch_id": self.epoch_id,
            "fence_generation": self.fence_generation,
        }


@dataclass(frozen=True)
class AccumConfig:
    """Hyperparameters governing learning rate decay, norm cap, and regularization."""

    base_lr: float = 0.08
    season_decay: float = 0.92
    min_lr: float = 0.005
    max_grad_norm: float = 1.5
    l2_reg: float = 0.01


@dataclass(frozen=True)
class MicroBatchGradientReport:
    """Summary returned after accumulating one micro-batch or valley shard."""

    shard_id: str
    epoch_id: int
    fence_generation: int
    active_items: int
    partial_state: ValleyShardPartial


@dataclass(frozen=True)
class AccumCommitStep:
    """Result of applying clipped accumulated gradients for one dispatch epoch."""

    epoch_id: int
    next_epoch_id: int
    fence_generation: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    applied_gradients: tuple[float, float, float, float]
    updated_weights: tuple[float, float, float, float]
    reduction_summary: ValleyReductionSummary

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "next_epoch_id": self.next_epoch_id,
            "fence_generation": self.fence_generation,
            "effective_lr": round(self.effective_lr, 8),
            "raw_grad_norm": round(self.raw_grad_norm, 10),
            "clipped_grad_norm": round(self.clipped_grad_norm, 10),
            "was_clipped": self.was_clipped,
            "applied_gradients": [round(g, 10) for g in self.applied_gradients],
            "updated_weights": [round(w, 10) for w in self.updated_weights],
            "total_active": self.reduction_summary.total_active,
            "mean_score": round(self.reduction_summary.mean_score, 10),
            "reduction_digest": self.reduction_summary.reduction_digest,
        }
