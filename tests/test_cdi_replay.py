"""Unit tests for cdi_replay verification and bounded-memory benchmarks."""

from __future__ import annotations

import unittest

from cdi_stack_fouling.cdi_replay import CdiReplayVerifier
from cdi_stack_fouling.cell_intake import CellIntakeService


class TestCdiReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.verifier = CdiReplayVerifier()
        self.intake = CellIntakeService()

    def test_five_mode_parity_with_bypass_and_large_offset_invariance(self) -> None:
        report = self.verifier.verify_five_mode_parity()
        self.assertTrue(report.all_modes_exact)
        self.assertEqual(report.max_abs_grad_diff, 0.0)
        self.assertEqual(report.max_loss_diff, 0.0)
        self.assertTrue(report.bypassed_invariant)
        self.assertTrue(report.shift_offset_invariant)
        self.assertEqual(len(report.mode_reports), 4)

    def test_concurrent_rollback_and_retraction_isolation(self) -> None:
        report = self.verifier.replay_concurrent_rollback()
        self.assertTrue(report.optimistic_lock_blocked)
        self.assertTrue(report.idempotent_replay_verified)
        self.assertTrue(report.payload_conflict_blocked)
        self.assertTrue(report.retraction_isolated)
        self.assertTrue(report.rollback_clean_after_recommit)
        self.assertEqual(report.active_quarantined_after_replay, 0)

    def test_linear_time_and_bounded_memory_bench(self) -> None:
        report = self.verifier.run_memory_bench(items=400, batches=20)
        self.assertEqual(report.items, 400)
        self.assertEqual(report.batches, 20)
        self.assertTrue(report.bounded_memory_ok)
        self.assertGreater(report.throughput_items_per_sec, 0.0)
        self.assertLessEqual(report.peak_growth_ratio, 2.2)

    def test_combined_fault_replay_passes_end_to_end(self) -> None:
        summary = self.verifier.run_fault_replay()
        self.assertTrue(summary.overall_passed)
        payload = summary.to_dict()
        self.assertTrue(payload["overall_passed"])
        self.assertIn("parity", payload)
        self.assertIn("rollback", payload)

    def test_custom_dataset_parity_verification(self) -> None:
        custom = self.intake.generate_synthetic_stack(
            "STACK-CUSTOM-99",
            cell_count=20,
            bypass_every=4,
            tds_offset=5000.0,
        )
        report = self.verifier.verify_five_mode_parity(samples=custom, seed=77)
        self.assertTrue(report.all_modes_exact)
        self.assertTrue(report.shift_offset_invariant)

    def test_memory_bench_rejects_non_positive_args(self) -> None:
        with self.assertRaises(ValueError):
            self.verifier.run_memory_bench(items=0, batches=10)
        with self.assertRaises(ValueError):
            self.verifier.run_memory_bench(items=100, batches=0)

    def test_retraction_memory_bench_keeps_peak_growth_under_half(self) -> None:
        report = self.verifier.run_retraction_memory_bench(
            first_phase_commits=20, second_phase_extra_commits=20, retractions_per_phase=6
        )
        self.assertEqual(report.total_commits, 40)
        self.assertTrue(report.bounded_memory_ok)
        # Doubled history must not grow the retraction peak beyond 1.5x.
        self.assertLessEqual(report.peak_growth_ratio, 1.5)
        self.assertGreater(report.first_phase_peak_kib, 0.0)
        self.assertGreater(report.second_phase_peak_kib, 0.0)

    def test_retraction_memory_bench_rejects_non_positive_args(self) -> None:
        with self.assertRaises(ValueError):
            self.verifier.run_retraction_memory_bench(first_phase_commits=0)
        with self.assertRaises(ValueError):
            self.verifier.run_retraction_memory_bench(retractions_per_phase=0)


if __name__ == "__main__":
    unittest.main()
