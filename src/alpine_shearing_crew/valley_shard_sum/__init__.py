"""Compensated (hi, lo) pair and canonical valley-camp shard reduction subpackage."""

from .contracts import (
    CampScoreTerm,
    CompensatedPair,
    RankedCampResult,
    ValleyReductionSummary,
    ValleyShardPartial,
)
from .service import ValleyShardReducer

__all__ = [
    "CampScoreTerm",
    "CompensatedPair",
    "RankedCampResult",
    "ValleyReductionSummary",
    "ValleyShardPartial",
    "ValleyShardReducer",
]
