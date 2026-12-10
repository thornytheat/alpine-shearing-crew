"""Contracts for offset-shifted alpine pasture feature standardization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEATURE_NAMES: tuple[str, str, str, str] = (
    "flock_headcount",
    "fleece_moisture_pct",
    "pass_elevation_m",
    "transit_hours",
)


@dataclass(frozen=True)
class FeatureAnchorStats:
    """Shift-anchored centered moments for a single numeric pasture feature."""

    feature_name: str
    anchor_shift: float
    mean: float
    variance: float
    std_dev: float
    count: int
    zero_variance: bool
    min_val: float
    max_val: float
    m2_sum: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "anchor_shift": self.anchor_shift,
            "mean": self.mean,
            "variance": self.variance,
            "std_dev": self.std_dev,
            "count": self.count,
            "zero_variance": self.zero_variance,
            "min_val": self.min_val,
            "max_val": self.max_val,
        }


@dataclass(frozen=True)
class ValleyNormProfile:
    """Standardization profile across an alpine valley or full dispatch window."""

    valley_id: str
    sample_count: int
    empty_valley: bool
    feature_stats: dict[str, FeatureAnchorStats]
    squall_log_normalizer: float
    confidence_floor: float


@dataclass(frozen=True)
class NormalizedCampVector:
    """Standardized camp-crew feature vector with stable squall confidence."""

    camp_id: str
    valley_id: str
    crew_id: str
    migration_week: int
    z_features: tuple[float, float, float, float]
    confidence_weight: float
    priority_label: float
    squall_risk_raw: float
    fleece_moisture_pct: float
    active_weight: float = 1.0

    def canonical_key(self) -> tuple[str, str, str, int]:
        return (self.valley_id, self.camp_id, self.crew_id, self.migration_week)


@dataclass(frozen=True)
class NormalizationBatchResult:
    """Output bundle of standardized camp vectors and global/valley moment profiles."""

    vectors: tuple[NormalizedCampVector, ...]
    global_profile: ValleyNormProfile
    valley_profiles: dict[str, ValleyNormProfile]
    zero_variance_columns: tuple[str, ...]
