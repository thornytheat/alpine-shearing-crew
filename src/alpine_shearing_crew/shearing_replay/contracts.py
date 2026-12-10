"""Contracts for multi-topology ranking parity, fault replay, and memory probing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TopologyRunSnapshot:
    """Numerical output captured under one batching, sharding, or ordering topology."""

    topology_name: str
    total_active: int
    mean_score: float
    mean_gradients: tuple[float, float, float, float]
    updated_weights: tuple[float, float, float, float]
    ranked_order: tuple[str, ...]
    reduction_digest: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "topology_name": self.topology_name,
            "total_active": self.total_active,
            "mean_score": round(self.mean_score, 12),
            "mean_gradients": [round(g, 12) for g in self.mean_gradients],
            "updated_weights": [round(w, 12) for w in self.updated_weights],
            "ranked_order": list(self.ranked_order),
            "reduction_digest": self.reduction_digest,
        }


@dataclass(frozen=True)
class ParityVerificationReport:
    """Equivalence report across single, micro, full, shuffled, sharded, and padded runs."""

    passed: bool
    tolerance: float
    max_score_diff: float
    max_grad_diff: float
    max_weight_diff: float
    rank_order_identical: bool
    quarantined_camps: tuple[str, ...]
    topologies: dict[str, TopologyRunSnapshot]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "tolerance": self.tolerance,
            "max_score_diff": self.max_score_diff,
            "max_grad_diff": self.max_grad_diff,
            "max_weight_diff": self.max_weight_diff,
            "rank_order_identical": self.rank_order_identical,
            "quarantined_camps": list(self.quarantined_camps),
            "topologies": {k: v.to_dict() for k, v in self.topologies.items()},
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Verification outcome for stale-epoch, idempotent, retraction, and rollback faults."""

    stale_epoch_rejected: bool
    idempotent_replay_exact: bool
    retraction_exact_cancelled: bool
    retraction_max_residual: float
    rollback_isolated_stale_accum: bool
    post_sync_recovery_passed: bool
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "stale_epoch_rejected": self.stale_epoch_rejected,
            "idempotent_replay_exact": self.idempotent_replay_exact,
            "retraction_exact_cancelled": self.retraction_exact_cancelled,
            "retraction_max_residual": self.retraction_max_residual,
            "rollback_isolated_stale_accum": self.rollback_isolated_stale_accum,
            "post_sync_recovery_passed": self.post_sync_recovery_passed,
            "all_passed": self.all_passed,
        }


@dataclass(frozen=True)
class MemoryScalingProbe:
    """Linear O(N) memory probe statistics captured via tracemalloc."""

    small_n: int
    large_n: int
    small_peak_kb: float
    large_peak_kb: float
    bytes_per_record_small: float
    bytes_per_record_large: float
    growth_ratio: float
    linear_bound_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "small_n": self.small_n,
            "large_n": self.large_n,
            "small_peak_kb": round(self.small_peak_kb, 2),
            "large_peak_kb": round(self.large_peak_kb, 2),
            "bytes_per_record_small": round(self.bytes_per_record_small, 2),
            "bytes_per_record_large": round(self.bytes_per_record_large, 2),
            "growth_ratio": round(self.growth_ratio, 3),
            "linear_bound_passed": self.linear_bound_passed,
        }
