"""Micro-batch fouling gradient accumulation, clipping, and ledger-pinned updates."""

from .contracts import (
    AccumulationState,
    FoulAccumConfig,
    ParameterUpdateResult,
    StackStepOutcome,
)
from .service import FoulingAccumulator

__all__ = [
    "AccumulationState",
    "FoulAccumConfig",
    "ParameterUpdateResult",
    "StackStepOutcome",
    "FoulingAccumulator",
]
