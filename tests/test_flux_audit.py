"""Unit tests for flux_audit module."""

from __future__ import annotations

import dataclasses
import unittest

from cdi_stack_fouling.cell_intake import CellIntakeService
from cdi_stack_fouling.electrode_agg import AggregatedStackGradient, ReductionMode
from cdi_stack_fouling.flux_audit import AuditThresholds, FluxAuditService
from cdi_stack_fouling.foul_accum import FoulingAccumulator
from cdi_stack_fouling.stack_ledger import StackLedgerStore


class TestFluxAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = StackLedgerStore(":memory:")
        self.intake = CellIntakeService()
        self.accum = FoulingAccumulator(self.ledger, intake=self.intake)
        self.audit = FluxAuditService(self.ledger)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_compare_gradients_detects_exact_parity_and_drift(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-AUD", cell_count=16)
        st_full, _ = self.accum.accumulate_cycle(samples, mode=ReductionMode.FULL_STACK)
        st_mb, _ = self.accum.accumulate_cycle(samples, mode=ReductionMode.MICRO_BATCH)

        rep_ok = self.audit.compare_gradients(st_full.gradient, st_mb.gradient)
        self.assertTrue(rep_ok.within_tolerance)
        self.assertEqual(rep_ok.max_abs_grad_diff, 0.0)
        self.assertTrue(rep_ok.digest_matched)

        drifted = AggregatedStackGradient(
            mode=ReductionMode.MICRO_BATCH,
            weight_grads=(st_mb.gradient.weight_grads[0] + 1e-4, *st_mb.gradient.weight_grads[1:]),
            bias_grad=st_mb.gradient.bias_grad,
            weighted_loss=st_mb.gradient.weighted_loss,
            effective_weight_sum=st_mb.gradient.effective_weight_sum,
            grad_l2_norm=st_mb.gradient.grad_l2_norm,
            contributing_cell_count=st_mb.gradient.contributing_cell_count,
            zero_contribution_count=st_mb.gradient.zero_contribution_count,
            merged_shard_count=st_mb.gradient.merged_shard_count,
            canonical_digest="drifted-digest",
        )
        rep_bad = self.audit.compare_gradients(st_full.gradient, drifted)
        self.assertFalse(rep_bad.within_tolerance)
        self.assertGreater(rep_bad.max_abs_grad_diff, 1e-5)

    def test_drift_telemetry_tracks_committed_checkpoints(self) -> None:
        empty_tel = self.audit.compute_drift_telemetry()
        self.assertEqual(empty_tel.committed_checkpoint_count, 0)
        self.assertEqual(empty_tel.loss_drift_ratio, 1.0)

        samples = self.intake.generate_synthetic_stack("STACK-TEL", cell_count=16)
        self.accum.run_and_commit_cycle(samples, commit_token="aud-tok-1")
        tel = self.audit.compute_drift_telemetry()
        self.assertEqual(tel.committed_checkpoint_count, 1)
        self.assertEqual(tel.active_revision, 2)
        self.assertGreater(tel.parameter_l2_delta, 0.0)

    def test_hold_decision_triggers_on_parity_failure(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-HOLD", cell_count=10)
        st_full, _ = self.accum.accumulate_cycle(samples, mode=ReductionMode.FULL_STACK)
        drifted = dataclasses.replace(
            st_full.gradient,
            bias_grad=st_full.gradient.bias_grad + 0.05,
            canonical_digest="mismatch",
        )
        bad_rep = self.audit.compare_gradients(st_full.gradient, drifted)
        decision = self.audit.evaluate_stack_hold([bad_rep])
        self.assertEqual(decision.status, "hold_stack")
        self.assertTrue(any("parity_drift_detected" in r for r in decision.reasons))

    def test_hold_decision_triggers_on_excessive_quarantined_cells(self) -> None:
        audit = FluxAuditService(self.ledger, AuditThresholds(max_quarantine_hold_count=2))
        samples = self.intake.generate_synthetic_stack("STACK-QHOLD", cell_count=10)
        samples[0] = dataclasses.replace(samples[0], polar_drop_kpa=145.0)
        samples[1] = dataclasses.replace(samples[1], polar_drop_kpa=150.0)
        outcome = self.accum.run_and_commit_cycle(samples, commit_token="aud-q-1")

        decision = audit.evaluate_stack_hold(latest_outcome=outcome)
        self.assertEqual(decision.status, "hold_stack")
        self.assertIn("STACK-QHOLD", decision.affected_stacks)

    def test_audit_summary_payload_structure(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-SUM", cell_count=12)
        outcome = self.accum.run_and_commit_cycle(samples, commit_token="aud-sum-1")
        summary = self.audit.build_audit_summary(latest_outcome=outcome)
        self.assertIn("hold_decision", summary)
        self.assertIn("parity_reports", summary)
        self.assertIn("active_quarantined_cells", summary)
        self.assertIn("journal_mode", summary)

    def test_compare_gradients_dimension_mismatch_raises(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-MIS", cell_count=8)
        st, _ = self.accum.accumulate_cycle(samples, mode=ReductionMode.FULL_STACK)
        bad = dataclasses.replace(st.gradient, weight_grads=(0.1, 0.2))
        with self.assertRaises(ValueError):
            self.audit.compare_gradients(st.gradient, bad)


if __name__ == "__main__":
    unittest.main()
