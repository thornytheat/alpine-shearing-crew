"""Contracts for the SQLite WAL pasture epoch checkpoint and retraction ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class ConcurrencyConflictError(RuntimeError):
    """Raised on optimistic concurrency version or fence generation mismatch."""


class IdempotencyConflictError(RuntimeError):
    """Raised when an existing batch_key is replayed with a different payload digest."""


@dataclass(frozen=True)
class EpochSnapshot:
    """Persisted checkpoint row for one committed dispatch-ranking epoch."""

    epoch_id: int
    fence_generation: int
    weights: tuple[float, float, float, float]
    mean_score: float
    total_active: int
    reduction_digest: str
    status: str
    created_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "fence_generation": self.fence_generation,
            "weights": [round(w, 10) for w in self.weights],
            "mean_score": round(self.mean_score, 10),
            "total_active": self.total_active,
            "reduction_digest": self.reduction_digest,
            "status": self.status,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class CommitLedgerReceipt:
    """Receipt returned after committing or idempotently replaying a batch."""

    batch_key: str
    committed_epoch: int
    fence_generation: int
    weights: tuple[float, float, float, float]
    idempotent_replay: bool
    storm_holds_recorded: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key,
            "committed_epoch": self.committed_epoch,
            "fence_generation": self.fence_generation,
            "weights": [round(w, 10) for w in self.weights],
            "idempotent_replay": self.idempotent_replay,
            "storm_holds_recorded": self.storm_holds_recorded,
        }


@dataclass(frozen=True)
class RollbackReceipt:
    """Receipt returned after rolling back the ledger to an earlier epoch."""

    target_epoch: int
    previous_epoch: int
    new_fence_generation: int
    restored_weights: tuple[float, float, float, float]
    invalidated_epochs: tuple[int, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_epoch": self.target_epoch,
            "previous_epoch": self.previous_epoch,
            "new_fence_generation": self.new_fence_generation,
            "restored_weights": [round(w, 10) for w in self.restored_weights],
            "invalidated_epochs": list(self.invalidated_epochs),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RetractionReceipt:
    """Receipt returned after retracting a late-flagged camp commit."""

    batch_key: str
    camp_id: str
    retracted_epoch: int
    restored_epoch: int
    new_fence_generation: int
    restored_weights: tuple[float, float, float, float]
    already_retracted: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key,
            "camp_id": self.camp_id,
            "retracted_epoch": self.retracted_epoch,
            "restored_epoch": self.restored_epoch,
            "new_fence_generation": self.new_fence_generation,
            "restored_weights": [round(w, 10) for w in self.restored_weights],
            "already_retracted": self.already_retracted,
        }


@dataclass(frozen=True)
class StormHoldRecord:
    """Audit row for a quarantined, attenuated, or retracted pasture camp."""

    hold_id: int
    batch_key: str
    epoch_id: int
    camp_id: str
    valley_id: str
    status: str
    attenuation_weight: float
    reason: str
