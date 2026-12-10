"""Contracts for compensated (hi, lo) pair reduction across alpine valley shards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CompensatedPair:
    """Error-free double-component accumulator storing high and residual low parts."""

    hi: float = 0.0
    lo: float = 0.0

    def value(self) -> float:
        return self.hi + self.lo

    def to_tuple(self) -> tuple[float, float]:
        return (self.hi, self.lo)


@dataclass(frozen=True)
class CampScoreTerm:
    """Weighted score and 4-D gradient contribution for one camp-crew candidate."""

    camp_id: str
    valley_id: str
    crew_id: str
    migration_week: int
    score_contrib: float
    grad_contribs: tuple[float, float, float, float]
    effective_weight: float
    is_active: bool = True
    retract_sign: int = 1

    def canonical_key(self) -> tuple[str, str, str, int]:
        return (self.valley_id, self.camp_id, self.crew_id, self.migration_week)


@dataclass(frozen=True)
class ValleyShardPartial:
    """Associative partial reduction state produced by one micro-batch or valley shard."""

    shard_id: str
    active_count: int
    score_pair: CompensatedPair
    weight_pair: CompensatedPair
    grad_pairs: tuple[CompensatedPair, CompensatedPair, CompensatedPair, CompensatedPair]
    entry_keys: tuple[tuple[str, str, str, int], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "active_count": self.active_count,
            "score": self.score_pair.value(),
            "weight": self.weight_pair.value(),
            "gradients": [pair.value() for pair in self.grad_pairs],
        }


@dataclass(frozen=True)
class RankedCampResult:
    """Deterministic dispatch-priority ranking entry for one camp-crew pair."""

    rank: int
    camp_id: str
    valley_id: str
    crew_id: str
    migration_week: int
    ranking_score: float
    effective_weight: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "camp_id": self.camp_id,
            "valley_id": self.valley_id,
            "crew_id": self.crew_id,
            "migration_week": self.migration_week,
            "ranking_score": round(self.ranking_score, 10),
            "effective_weight": round(self.effective_weight, 10),
        }


@dataclass(frozen=True)
class ValleyReductionSummary:
    """Final merged reduction output invariant to shard boundaries and input order."""

    total_active: int
    total_score: float
    mean_score: float
    total_weight: float
    total_gradients: tuple[float, float, float, float]
    mean_gradients: tuple[float, float, float, float]
    ranked_camps: tuple[RankedCampResult, ...]
    reduction_digest: str
