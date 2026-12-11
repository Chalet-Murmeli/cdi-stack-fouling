"""Unit tests for brine_scale module."""

from __future__ import annotations

import dataclasses
import math
import unittest

from cdi_stack_fouling.brine_scale import BrineScaleService
from cdi_stack_fouling.cell_intake import CellIntakeService
from cdi_stack_fouling.stack_ledger import StackLedgerStore


class TestBrineScale(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = StackLedgerStore(":memory:")
        self.intake = CellIntakeService()
        self.scaler = BrineScaleService(self.ledger)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_large_offset_shift_invariance_and_zero_variance_guard(self) -> None:
        base = self.intake.generate_synthetic_stack("STACK-SHIFT", cell_count=20)
        # Make inlet_temp_c strictly constant to verify zero-variance guard
        base_const_temp = [dataclasses.replace(s, inlet_temp_c=25.0) for s in base]
        shifted = [
            dataclasses.replace(
                s,
                feed_tds_ppm=s.feed_tds_ppm + 1_000_000_000.0,
                rinse_cycle_count=s.rinse_cycle_count + 100_000_000.0,
            )
            for s in base_const_temp
        ]

        stats_a, vecs_a = self.scaler.fit_transform(base_const_temp)
        stats_b, vecs_b = self.scaler.fit_transform(shifted)

        self.assertTrue(stats_a.zero_variance_flags[5])
        self.assertEqual(stats_a.feature_stds[5], 1.0)
        self.assertEqual(stats_a.feature_stds, stats_b.feature_stds)
        for va, vb in zip(vecs_a, vecs_b):
            self.assertEqual(va.scaled_features[5], 0.0)
            for fa, fb in zip(va.scaled_features, vb.scaled_features):
                self.assertAlmostEqual(fa, fb, places=12)

    def test_probe_sentinel_isolation_nan_inf_and_fault_codes(self) -> None:
        base = self.intake.generate_synthetic_stack("STACK-PROBE", cell_count=10)
        corrupted = list(base)
        corrupted[1] = dataclasses.replace(corrupted[1], feed_tds_ppm=float("nan"))
        corrupted[3] = dataclasses.replace(corrupted[3], polar_drop_kpa=-999.0)
        corrupted[5] = dataclasses.replace(corrupted[5], flow_rate_lpm=float("inf"))
        corrupted[7] = dataclasses.replace(corrupted[7], feed_tds_ppm=-12.5)

        stats, vectors = self.scaler.fit_transform(corrupted)
        self.assertEqual(stats.valid_cell_count, 6)
        self.assertEqual(len(stats.sentinel_reports), 4)
        sentinel_vecs = [v for v in vectors if v.is_sentinel_fault]
        self.assertEqual(len(sentinel_vecs), 4)
        for vec in sentinel_vecs:
            self.assertFalse(vec.is_active)
            self.assertEqual(vec.effective_base_weight, 0.0)
            self.assertEqual(vec.scaled_features, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_order_invariant_statistics_across_permutations(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-PERM", cell_count=16, bypass_every=5)
        reversed_samples = list(reversed(samples))
        stats_fwd = self.scaler.fit_stats(samples)
        stats_rev = self.scaler.fit_stats(reversed_samples)

        self.assertEqual(stats_fwd.feature_anchors, stats_rev.feature_anchors)
        self.assertEqual(stats_fwd.feature_means, stats_rev.feature_means)
        self.assertEqual(stats_fwd.feature_stds, stats_rev.feature_stds)
        self.assertEqual(stats_fwd.total_valid_weight, stats_rev.total_valid_weight)

    def test_reads_active_version_pin_from_stack_ledger(self) -> None:
        active = self.ledger.get_active_version()
        samples = self.intake.generate_synthetic_stack("STACK-VER", cell_count=8)
        stats = self.scaler.fit_stats(samples)
        self.assertEqual(stats.model_version_id, active.version_id)

    def test_all_bypassed_batch_returns_safe_fallback_stats(self) -> None:
        samples = [self.intake.make_padding_sample("STACK-EMPTY", idx, 1000) for idx in range(4)]
        stats, vectors = self.scaler.fit_transform(samples)
        self.assertEqual(stats.valid_cell_count, 0)
        self.assertEqual(stats.total_valid_weight, 0.0)
        self.assertTrue(all(stats.zero_variance_flags))
        self.assertTrue(all(not v.is_active and v.effective_base_weight == 0.0 for v in vectors))

    def test_sensor_overflow_sentinel_rejected(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-OVF", cell_count=6)
        samples[2] = dataclasses.replace(samples[2], current_density_ma_cm2=1e16)
        report = self.scaler.detect_probe_sentinel(samples[2])
        self.assertIsNotNone(report)
        assert report is not None
        self.assertEqual(report.reason, "sensor_overflow_sentinel")
        self.assertTrue(math.isfinite(self.scaler.fit_stats(samples).feature_stds[2]))


if __name__ == "__main__":
    unittest.main()
