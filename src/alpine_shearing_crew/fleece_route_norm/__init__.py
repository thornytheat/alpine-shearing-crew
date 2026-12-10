"""Offset-shifted feature standardization and squall confidence weighting subpackage."""

from .contracts import (
    FEATURE_NAMES,
    FeatureAnchorStats,
    NormalizationBatchResult,
    NormalizedCampVector,
    ValleyNormProfile,
)
from .service import FleeceRouteNormalizer

__all__ = [
    "FEATURE_NAMES",
    "FeatureAnchorStats",
    "FleeceRouteNormalizer",
    "NormalizationBatchResult",
    "NormalizedCampVector",
    "ValleyNormProfile",
]
