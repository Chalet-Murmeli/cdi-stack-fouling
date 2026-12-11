"""CDI electrode stack desalination fouling gradient accumulation and alignment package."""

from cdi_stack_fouling.brine_scale import BrineScaleConfig, BrineScaleService, BrineScaleStats
from cdi_stack_fouling.cdi_replay import CdiReplayVerifier
from cdi_stack_fouling.cell_intake import CellIntakeService, CellPairSample, IntakeSlicePolicy
from cdi_stack_fouling.electrode_agg import ElectrodeAggregator, ReductionMode
from cdi_stack_fouling.flux_audit import FluxAuditService
from cdi_stack_fouling.foul_accum import FoulAccumConfig, FoulingAccumulator
from cdi_stack_fouling.polar_gate import PolarGatePolicy, PolarGateService
from cdi_stack_fouling.stack_ledger import StackLedgerStore

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BrineScaleConfig",
    "BrineScaleService",
    "BrineScaleStats",
    "CdiReplayVerifier",
    "CellIntakeService",
    "CellPairSample",
    "ElectrodeAggregator",
    "FluxAuditService",
    "FoulAccumConfig",
    "FoulingAccumulator",
    "IntakeSlicePolicy",
    "PolarGatePolicy",
    "PolarGateService",
    "ReductionMode",
    "StackLedgerStore",
]
