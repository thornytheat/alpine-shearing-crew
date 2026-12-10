"""Contracts for the SQLite WAL pasture epoch checkpoint and retraction ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class ConcurrencyConflictError(RuntimeError):
    """Raised on optimistic concurrency version or fence generation mismatch."""


class IdempotencyConflictError(RuntimeError):
    """Raised when an existing batch_key is replayed with a different payload digest."""


class VoidedBatchReplayError(ConcurrencyConflictError, IdempotencyConflictError):
    """Raised when a batch voided by rollback or retraction is replayed.

    A voided batch is no longer part of the live checkpoint lineage, so reporting an
    ``idempotent_replay`` success for it would silently resurrect stale work.  The
    error inherits from both conflict types so callers that treat voided replays as
    either a fence conflict or an idempotency conflict keep working.
    """


@dataclass(frozen=True)
class EpochSnapshot:
    """Persisted checkpoint revision for one committed dispatch-ranking epoch.

    Epochs are append-only: rollbacks never overwrite a previously published
    revision, so every released shift remains traceable by its original
    ``(epoch_id, fence_generation)`` version.
    """

    epoch_id: int
    fence_generation: int
    weights: tuple[float, float, float, float]
    mean_score: float
    total_active: int
    reduction_digest: str
    status: str
    created_at: float
    revision_id: int = 0
    batch_key: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision_id": self.revision_id,
            "epoch_id": self.epoch_id,
            "fence_generation": self.fence_generation,
            "batch_key": self.batch_key,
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
    total_parts: int = 1
    voided: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_key": self.batch_key,
            "committed_epoch": self.committed_epoch,
            "fence_generation": self.fence_generation,
            "weights": [round(w, 10) for w in self.weights],
            "idempotent_replay": self.idempotent_replay,
            "storm_holds_recorded": self.storm_holds_recorded,
            "total_parts": self.total_parts,
            "voided": self.voided,
        }


@dataclass(frozen=True)
class StagedBatchReceipt:
    """Receipt returned after persisting one ordered part of a resumable batch."""

    batch_key: str
    part_index: int
    total_parts: int
    parts_recorded: int
    expected_epoch: int
    expected_generation: int
    idempotent_replay: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "staged": True,
            "batch_key": self.batch_key,
            "part_index": self.part_index,
            "total_parts": self.total_parts,
            "parts_recorded": self.parts_recorded,
            "expected_epoch": self.expected_epoch,
            "expected_generation": self.expected_generation,
            "idempotent_replay": self.idempotent_replay,
        }


@dataclass(frozen=True)
class StagedBatchPart:
    """Persisted payload of one part of a resumable batch awaiting finalization."""

    batch_key: str
    part_index: int
    total_parts: int
    part_digest: str
    records_json: str
    cutoff_week: int
    micro_batch_size: int
    expected_epoch: int
    expected_generation: int
    created_at: float


@dataclass(frozen=True)
class HoldReleaseReceipt:
    """Receipt returned after confirming that a camp's storm isolation is released."""

    camp_id: str
    valley_id: str | None
    released_count: int
    released_holds: tuple[dict[str, Any], ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "valley_id": self.valley_id,
            "released_count": self.released_count,
            "released_holds": list(self.released_holds),
            "reason": self.reason,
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
    """Audit row for a quarantined, attenuated, retracted, or released pasture camp."""

    hold_id: int
    batch_key: str
    epoch_id: int
    camp_id: str
    valley_id: str
    status: str
    attenuation_weight: float
    reason: str
    revision_id: int = 0
    fence_generation: int = 0
    released_at: float | None = None
    voided: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "hold_id": self.hold_id,
            "batch_key": self.batch_key,
            "epoch_id": self.epoch_id,
            "revision_id": self.revision_id,
            "fence_generation": self.fence_generation,
            "camp_id": self.camp_id,
            "valley_id": self.valley_id,
            "status": self.status,
            "attenuation_weight": round(self.attenuation_weight, 8),
            "reason": self.reason,
            "released_at": self.released_at,
            "voided": self.voided,
        }
