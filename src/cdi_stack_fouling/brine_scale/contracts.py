"""Contracts for shift-invariant CDI feature scaling and probe sentinel handling."""

from __future__ import annotations

from dataclasses import dataclass

from cdi_stack_fouling.cell_intake.contracts import CellPairSample


@dataclass(frozen=True, slots=True)
class BrineScaleConfig:
    """Configuration for probe sentinel detection and zero-variance protection."""

    min_std_floor: float = 1e-9
    max_abs_reading: float = 1e14
    sentinel_codes: tuple[float, ...] = (-999.0, -9999.0)


@dataclass(frozen=True, slots=True)
class ProbeSentinelReport:
    """Record of an isolated conductivity or pressure probe fault."""

    stack_id: str
    cell_pair_no: int
    cycle_ts: int
    fault_field: str
    reason: str


@dataclass(frozen=True, slots=True)
class BrineScaleStats:
    """Deterministic shift-invariant scaling statistics pinned to a model version."""

    model_version_id: str
    feature_anchors: tuple[float, ...]
    mean_shifts: tuple[float, ...]
    feature_means: tuple[float, ...]
    feature_stds: tuple[float, ...]
    zero_variance_flags: tuple[bool, ...]
    valid_cell_count: int
    total_valid_weight: float
    sentinel_reports: tuple[ProbeSentinelReport, ...]


@dataclass(frozen=True, slots=True)
class ScaledCellVector:
    """Normalized electrode cell feature vector ready for polarization gating."""

    sample: CellPairSample
    is_active: bool
    is_sentinel_fault: bool
    sentinel_reason: str | None
    scaled_features: tuple[float, ...]
    effective_base_weight: float
