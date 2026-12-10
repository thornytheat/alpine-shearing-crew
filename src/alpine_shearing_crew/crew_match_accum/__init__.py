"""Micro-batch dispatch-ranking gradient accumulation and epoch fencing subpackage."""

from .contracts import (
    AccumCommitStep,
    AccumConfig,
    DispatchWeights,
    EpochFenceViolationError,
    MicroBatchGradientReport,
)
from .service import CrewMatchAccumulator

__all__ = [
    "AccumCommitStep",
    "AccumConfig",
    "CrewMatchAccumulator",
    "DispatchWeights",
    "EpochFenceViolationError",
    "MicroBatchGradientReport",
]
