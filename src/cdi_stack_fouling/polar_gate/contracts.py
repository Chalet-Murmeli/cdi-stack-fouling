"""Contracts for CDI concentration-polarization outlier gating and backwash triggers."""

from __future__ import annotations

from dataclasses import dataclass

from cdi_stack_fouling.brine_scale.contracts import ScaledCellVector


@dataclass(frozen=True, slots=True)
class PolarGatePolicy:
    """Thresholds governing down-weighting, cell quarantine, and stack backwash."""

    mild_polar_drop_kpa: float = 55.0
    severe_polar_drop_kpa: float = 95.0
    min_flow_rate_lpm: float = 0.45
    max_resistance_ohm_cm2: float = 1.80
    zscore_downweight_threshold: float = 2.6
    zscore_quarantine_threshold: float = 4.5
    backwash_quarantine_ratio: float = 0.15
    immediate_flush_ratio: float = 0.30


@dataclass(frozen=True, slots=True)
class CellGateVerdict:
    """Per-cell polarization gate decision and adjusted training weight."""

    scaled_vector: ScaledCellVector
    status: str  # bypassed, sentinel_quarantined, quarantined, downweighted, accepted
    reason_code: str
    severity_score: float
    attenuation_factor: float
    effective_weight: float


@dataclass(frozen=True, slots=True)
class BackwashArbitration:
    """Stack-level maintenance recommendation based on gated cell severity."""

    stack_id: str
    action: str  # continue, schedule_backwash, immediate_flush
    active_evaluated_count: int
    quarantined_count: int
    downweighted_count: int
    quarantine_ratio: float
    max_severity_score: float


@dataclass(frozen=True, slots=True)
class PolarGateBatchResult:
    """Aggregated gating verdicts and per-stack backwash arbitrations."""

    verdicts: tuple[CellGateVerdict, ...]
    arbitrations: tuple[BackwashArbitration, ...]
    accepted_count: int
    downweighted_count: int
    quarantined_count: int
    bypassed_count: int
