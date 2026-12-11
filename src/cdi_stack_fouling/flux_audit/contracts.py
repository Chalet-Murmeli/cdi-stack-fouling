"""Contracts for CDI pressure-drop parity reconciliation and drift telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class AuditThresholds:
    """Numerical parity and fouling drift guardrails."""

    max_abs_parity_tol: float = 1e-12
    max_loss_drift_ratio: float = 1.65
    max_grad_norm_warn: float = 10.0
    max_quarantine_hold_count: int = 4


@dataclass(frozen=True, slots=True)
class ParityAuditReport:
    """Comparison between two reduction trajectories over the same CDI cycle."""

    reference_mode: str
    candidate_mode: str
    max_abs_grad_diff: float
    l2_grad_diff: float
    bias_grad_diff: float
    loss_abs_diff: float
    weight_sum_abs_diff: float
    digest_matched: bool
    within_tolerance: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_mode": self.reference_mode,
            "candidate_mode": self.candidate_mode,
            "max_abs_grad_diff": self.max_abs_grad_diff,
            "l2_grad_diff": self.l2_grad_diff,
            "bias_grad_diff": self.bias_grad_diff,
            "loss_abs_diff": self.loss_abs_diff,
            "weight_sum_abs_diff": self.weight_sum_abs_diff,
            "digest_matched": self.digest_matched,
            "within_tolerance": self.within_tolerance,
        }


@dataclass(frozen=True, slots=True)
class DriftTelemetry:
    """Cross-checkpoint fouling loss, gradient norm, and parameter drift summary."""

    active_version_id: str
    active_revision: int
    committed_checkpoint_count: int
    latest_weighted_loss: float
    baseline_weighted_loss: float
    loss_drift_ratio: float
    latest_grad_norm: float
    parameter_l2_delta: float
    active_quarantined_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_version_id": self.active_version_id,
            "active_revision": self.active_revision,
            "committed_checkpoint_count": self.committed_checkpoint_count,
            "latest_weighted_loss": self.latest_weighted_loss,
            "baseline_weighted_loss": self.baseline_weighted_loss,
            "loss_drift_ratio": self.loss_drift_ratio,
            "latest_grad_norm": self.latest_grad_norm,
            "parameter_l2_delta": self.parameter_l2_delta,
            "active_quarantined_count": self.active_quarantined_count,
        }


@dataclass(frozen=True, slots=True)
class StackHoldDecision:
    """Operational hold status derived from parity reconciliation and drift telemetry."""

    status: str  # clear, warn, hold_stack
    reasons: tuple[str, ...]
    affected_stacks: tuple[str, ...]
    telemetry: DriftTelemetry

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reasons": list(self.reasons),
            "affected_stacks": list(self.affected_stacks),
            "telemetry": self.telemetry.to_dict(),
        }
