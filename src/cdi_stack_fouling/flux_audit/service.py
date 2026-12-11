"""Pre/post-cycle pressure-drop parity reconciliation and cross-cell drift audit."""

from __future__ import annotations

import math
from typing import Any, Sequence

from cdi_stack_fouling.electrode_agg.contracts import AggregatedStackGradient
from cdi_stack_fouling.foul_accum.contracts import StackStepOutcome
from cdi_stack_fouling.stack_ledger.service import StackLedgerStore

from .contracts import (
    AuditThresholds,
    DriftTelemetry,
    ParityAuditReport,
    StackHoldDecision,
)


class FluxAuditService:
    """Reconciles multi-mode gradient parity and flags anomalous stack fouling drift."""

    def __init__(
        self,
        ledger: StackLedgerStore,
        thresholds: AuditThresholds | None = None,
    ) -> None:
        self._ledger = ledger
        self._thresholds = thresholds or AuditThresholds()

    def compare_gradients(
        self,
        reference: AggregatedStackGradient,
        candidate: AggregatedStackGradient,
    ) -> ParityAuditReport:
        """Compare reference and candidate aggregated gradients against strict parity bounds."""
        if len(reference.weight_grads) != len(candidate.weight_grads):
            raise ValueError("gradient dimension mismatch during parity comparison")

        diffs = [
            abs(r - c) for r, c in zip(reference.weight_grads, candidate.weight_grads)
        ]
        bias_diff = abs(reference.bias_grad - candidate.bias_grad)
        max_abs = max((*diffs, bias_diff), default=0.0)
        l2_diff = math.sqrt(sum(d * d for d in diffs) + bias_diff * bias_diff)
        loss_diff = abs(reference.weighted_loss - candidate.weighted_loss)
        weight_diff = abs(reference.effective_weight_sum - candidate.effective_weight_sum)
        digest_matched = reference.canonical_digest == candidate.canonical_digest

        tol = self._thresholds.max_abs_parity_tol
        within = (
            max_abs <= tol
            and loss_diff <= tol
            and weight_diff <= tol
            and digest_matched
        )

        return ParityAuditReport(
            reference_mode=reference.mode.value,
            candidate_mode=candidate.mode.value,
            max_abs_grad_diff=max_abs,
            l2_grad_diff=l2_diff,
            bias_grad_diff=bias_diff,
            loss_abs_diff=loss_diff,
            weight_sum_abs_diff=weight_diff,
            digest_matched=digest_matched,
            within_tolerance=within,
        )

    def compute_drift_telemetry(self) -> DriftTelemetry:
        """Summarize cross-checkpoint loss drift, gradient magnitude, and parameter delta."""
        active = self._ledger.get_active_version()
        checkpoints = self._ledger.list_checkpoints(include_retracted=False)
        quarantined = self._ledger.list_quarantined_cells(active_only=True)

        if not checkpoints:
            return DriftTelemetry(
                active_version_id=active.version_id,
                active_revision=active.revision,
                committed_checkpoint_count=0,
                latest_weighted_loss=0.0,
                baseline_weighted_loss=0.0,
                loss_drift_ratio=1.0,
                latest_grad_norm=0.0,
                parameter_l2_delta=0.0,
                active_quarantined_count=len(quarantined),
            )

        baseline_loss = max(checkpoints[0].weighted_loss, 1e-12)
        latest_chk = checkpoints[-1]
        loss_ratio = latest_chk.weighted_loss / baseline_loss if checkpoints[0].weighted_loss > 0.0 else 1.0

        param_delta = 0.0
        if active.parent_version_id is not None:
            parent = self._ledger.get_version(active.parent_version_id)
            sq_sum = sum(
                (a - b) * (a - b) for a, b in zip(active.weights, parent.weights)
            ) + (active.bias - parent.bias) ** 2
            param_delta = math.sqrt(sq_sum)

        return DriftTelemetry(
            active_version_id=active.version_id,
            active_revision=active.revision,
            committed_checkpoint_count=len(checkpoints),
            latest_weighted_loss=round(latest_chk.weighted_loss, 8),
            baseline_weighted_loss=round(checkpoints[0].weighted_loss, 8),
            loss_drift_ratio=round(loss_ratio, 6),
            latest_grad_norm=round(latest_chk.grad_l2_norm, 8),
            parameter_l2_delta=round(param_delta, 8),
            active_quarantined_count=len(quarantined),
        )

    def evaluate_stack_hold(
        self,
        parity_reports: Sequence[ParityAuditReport] = (),
        latest_outcome: StackStepOutcome | None = None,
    ) -> StackHoldDecision:
        """Arbitrate whether CDI stacks are clear, warning, or held due to drift/parity."""
        telemetry = self.compute_drift_telemetry()
        quarantined = self._ledger.list_quarantined_cells(active_only=True)
        affected_stacks = sorted({item.stack_id for item in quarantined})
        reasons: list[str] = []
        severity = "clear"

        failed_parity = [rep for rep in parity_reports if not rep.within_tolerance]
        if failed_parity:
            reasons.append(f"parity_drift_detected:{len(failed_parity)}")
            severity = "hold_stack"

        if telemetry.active_quarantined_count >= self._thresholds.max_quarantine_hold_count:
            reasons.append(f"quarantine_cell_count_exceeded:{telemetry.active_quarantined_count}")
            severity = "hold_stack"

        if latest_outcome is not None:
            for arb in latest_outcome.state.arbitrations:
                if arb.action == "immediate_flush":
                    reasons.append(f"immediate_flush_required:{arb.stack_id}")
                    if arb.stack_id not in affected_stacks:
                        affected_stacks.append(arb.stack_id)
                    severity = "hold_stack"
                elif arb.action == "schedule_backwash" and severity == "clear":
                    reasons.append(f"backwash_scheduled:{arb.stack_id}")
                    if arb.stack_id not in affected_stacks:
                        affected_stacks.append(arb.stack_id)
                    severity = "warn"

        if telemetry.loss_drift_ratio > self._thresholds.max_loss_drift_ratio:
            reasons.append(f"loss_drift_ratio_high:{telemetry.loss_drift_ratio:.3f}")
            if severity == "clear":
                severity = "warn"

        if telemetry.latest_grad_norm > self._thresholds.max_grad_norm_warn:
            reasons.append(f"grad_norm_elevated:{telemetry.latest_grad_norm:.3f}")
            if severity == "clear":
                severity = "warn"

        return StackHoldDecision(
            status=severity,
            reasons=tuple(reasons),
            affected_stacks=tuple(sorted(affected_stacks)),
            telemetry=telemetry,
        )

    def build_audit_summary(
        self,
        parity_reports: Sequence[ParityAuditReport] = (),
        latest_outcome: StackStepOutcome | None = None,
    ) -> dict[str, Any]:
        """Produce a structured JSON-ready audit report for CLI and HTTP endpoints."""
        hold = self.evaluate_stack_hold(parity_reports, latest_outcome)
        quarantined = self._ledger.list_quarantined_cells(active_only=True)
        return {
            "hold_decision": hold.to_dict(),
            "parity_reports": [rep.to_dict() for rep in parity_reports],
            "active_quarantined_cells": [cell.to_dict() for cell in quarantined],
            "journal_mode": self._ledger.journal_mode(),
        }
