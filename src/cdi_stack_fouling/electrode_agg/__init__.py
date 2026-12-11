"""Deterministic multi-cell CDI electrode gradient reducer."""

from .contracts import (
    AggregatedStackGradient,
    CellGradientContribution,
    ReductionMode,
    ShardPartialSum,
)
from .service import ElectrodeAggregator

__all__ = [
    "AggregatedStackGradient",
    "CellGradientContribution",
    "ReductionMode",
    "ShardPartialSum",
    "ElectrodeAggregator",
]
