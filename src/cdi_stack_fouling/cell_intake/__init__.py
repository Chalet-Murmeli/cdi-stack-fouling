"""CDI electrode cell-pair telemetry intake and micro-batch slicing."""

from .contracts import (
    FEATURE_NAMES,
    CellPairSample,
    IntakeReport,
    IntakeSlicePolicy,
    MicroBatchSlice,
)
from .service import CellIntakeService

__all__ = [
    "FEATURE_NAMES",
    "CellPairSample",
    "IntakeReport",
    "IntakeSlicePolicy",
    "MicroBatchSlice",
    "CellIntakeService",
]
