"""Transhumance alpine pasture and shearing-crew candidate ingestion subpackage."""

from .contracts import (
    PastureCrewPair,
    PastureWindowSlice,
    SliceExclusionStats,
    WindowSlicePolicy,
)
from .service import PastureIngestionService

__all__ = [
    "PastureCrewPair",
    "PastureIngestionService",
    "PastureWindowSlice",
    "SliceExclusionStats",
    "WindowSlicePolicy",
]
