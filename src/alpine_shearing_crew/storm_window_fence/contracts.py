"""Contracts for blizzard outlier attenuation, quarantine, and epoch gating."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class StaleEpochFenceError(RuntimeError):
    """Raised when a batch targets an outdated dispatch epoch or fence generation."""


@dataclass(frozen=True)
class StormFencePolicy:
    """Thresholds controlling wet-fleece attenuation and blizzard quarantine."""

    quarantine_moisture_pct: float = 45.0
    attenuate_moisture_pct: float = 24.0
    quarantine_squall_risk: float = 12.0
    attenuate_squall_risk: float = 3.5
    outlier_z_threshold: float = 3.2
    min_attenuation: float = 0.05


@dataclass(frozen=True)
class CampStormVerdict:
    """Quarantine or attenuation verdict assigned to a single pasture camp."""

    camp_id: str
    valley_id: str
    crew_id: str
    migration_week: int
    status: str
    attenuation_weight: float
    normalized_risk: float
    reason: str

    def canonical_key(self) -> tuple[str, str, str, int]:
        return (self.valley_id, self.camp_id, self.crew_id, self.migration_week)

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "valley_id": self.valley_id,
            "crew_id": self.crew_id,
            "migration_week": self.migration_week,
            "status": self.status,
            "attenuation_weight": round(self.attenuation_weight, 8),
            "normalized_risk": round(self.normalized_risk, 8),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class StormFenceBatchReport:
    """Aggregated storm verdicts and camp attenuation weights for one dispatch window."""

    epoch_id: int
    fence_generation: int
    verdicts: tuple[CampStormVerdict, ...]
    attenuation_map: dict[tuple[str, str, str, int], float]
    quarantined_camps: tuple[str, ...]
    attenuated_camps: tuple[str, ...]
    normalized_risk_map: dict[tuple[str, str, str, int], float]
    baseline_median_moisture: float
    baseline_mad_moisture: float


@dataclass(frozen=True)
class EpochGateDecision:
    """Outcome of validating a batch's epoch and fence generation against live state."""

    accepted: bool
    submitted_epoch: int
    expected_epoch: int
    submitted_generation: int
    expected_generation: int
    reason: str
