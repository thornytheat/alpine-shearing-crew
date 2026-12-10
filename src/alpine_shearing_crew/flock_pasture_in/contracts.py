"""Contracts for alpine pasture and shearing-crew candidate pair slicing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PastureCrewPair:
    """Single candidate assignment between an alpine pasture camp and a shearing crew."""

    camp_id: str
    valley_id: str
    crew_id: str
    migration_week: int
    flock_headcount: int
    fleece_moisture_pct: float
    pass_elevation_m: float
    transit_hours: float
    squall_risk_raw: float
    priority_label: float
    active_mask: bool = True
    is_padding: bool = False
    retract_flag: bool = False

    def canonical_key(self) -> tuple[str, str, str, int]:
        """Deterministic sort key invariant to ingestion arrival order."""
        return (self.valley_id, self.camp_id, self.crew_id, self.migration_week)

    def to_dict(self) -> dict[str, Any]:
        return {
            "camp_id": self.camp_id,
            "valley_id": self.valley_id,
            "crew_id": self.crew_id,
            "migration_week": self.migration_week,
            "flock_headcount": self.flock_headcount,
            "fleece_moisture_pct": self.fleece_moisture_pct,
            "pass_elevation_m": self.pass_elevation_m,
            "transit_hours": self.transit_hours,
            "squall_risk_raw": self.squall_risk_raw,
            "priority_label": self.priority_label,
            "active_mask": self.active_mask,
            "is_padding": self.is_padding,
            "retract_flag": self.retract_flag,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PastureCrewPair:
        return cls(
            camp_id=str(payload["camp_id"]),
            valley_id=str(payload["valley_id"]),
            crew_id=str(payload["crew_id"]),
            migration_week=int(payload["migration_week"]),
            flock_headcount=int(payload["flock_headcount"]),
            fleece_moisture_pct=float(payload["fleece_moisture_pct"]),
            pass_elevation_m=float(payload["pass_elevation_m"]),
            transit_hours=float(payload["transit_hours"]),
            squall_risk_raw=float(payload["squall_risk_raw"]),
            priority_label=float(payload["priority_label"]),
            active_mask=bool(payload.get("active_mask", True)),
            is_padding=bool(payload.get("is_padding", False)),
            retract_flag=bool(payload.get("retract_flag", False)),
        )


@dataclass(frozen=True)
class WindowSlicePolicy:
    """Causal cutoff, mask isolation, and micro-batch slicing configuration."""

    cutoff_week: int
    micro_batch_size: int = 4
    min_headcount: int = 1
    max_moisture_pct: float = 100.0
    allow_retracted: bool = False


@dataclass(frozen=True)
class SliceExclusionStats:
    """Accounting of records excluded before normalization and ranking."""

    total_received: int
    accepted_count: int
    dropped_future_week: int
    dropped_padding: int
    dropped_snowbound_mask: int
    dropped_sentinel: int
    dropped_retracted: int
    dropped_duplicate: int

    def to_dict(self) -> dict[str, int]:
        return {
            "total_received": self.total_received,
            "accepted_count": self.accepted_count,
            "dropped_future_week": self.dropped_future_week,
            "dropped_padding": self.dropped_padding,
            "dropped_snowbound_mask": self.dropped_snowbound_mask,
            "dropped_sentinel": self.dropped_sentinel,
            "dropped_retracted": self.dropped_retracted,
            "dropped_duplicate": self.dropped_duplicate,
        }


@dataclass(frozen=True)
class PastureWindowSlice:
    """Canonicalized, mask-isolated pasture-crew window ready for downstream stages."""

    cutoff_week: int
    records: tuple[PastureCrewPair, ...]
    micro_batches: tuple[tuple[PastureCrewPair, ...], ...]
    valley_buckets: dict[str, tuple[PastureCrewPair, ...]]
    stats: SliceExclusionStats
    window_digest: str
