"""Unit tests for cell_intake module."""

from __future__ import annotations

import unittest

from cdi_stack_fouling.cell_intake import (
    CellIntakeService,
    CellPairSample,
    IntakeSlicePolicy,
)
from cdi_stack_fouling.electrode_agg import ElectrodeAggregator, ReductionMode
from cdi_stack_fouling.polar_gate import PolarGateService
from cdi_stack_fouling.brine_scale import BrineScaleService
from cdi_stack_fouling.stack_ledger import StackLedgerStore


class TestCellIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = CellIntakeService()

    def test_parse_sample_and_validation(self) -> None:
        raw = {
            "stack_id": "STACK-01",
            "cell_pair_no": 3,
            "feed_tds_ppm": 1950.0,
            "cell_voltage_v": 1.15,
            "current_density_ma_cm2": 1.62,
            "flow_rate_lpm": 2.4,
            "rinse_cycle_count": 140.0,
            "inlet_temp_c": 23.0,
            "polar_drop_kpa": 22.4,
            "cell_weight": 1.5,
            "is_bypassed_cell": False,
            "cycle_ts": 1733700100,
        }
        sample = self.intake.parse_sample(raw)
        self.assertEqual(sample.stack_id, "STACK-01")
        self.assertEqual(sample.canonical_key(), ("STACK-01", 3, 1733700100))
        self.assertEqual(sample.to_dict()["cell_pair_no"], 3)

        with self.assertRaises(ValueError):
            self.intake.parse_sample({**raw, "stack_id": "   "})
        with self.assertRaises(ValueError):
            self.intake.parse_sample({**raw, "cell_pair_no": -1})

    def test_cycle_window_cutoff_filtering(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-W", cell_count=10, base_ts=1000)
        report = self.intake.ingest_and_slice(
            samples,
            IntakeSlicePolicy(
                micro_batch_size=4,
                min_cycle_ts=1030,
                max_cycle_ts=1105,
            ),
        )
        self.assertEqual(report.total_received, 10)
        self.assertEqual(report.retained_count, 6)
        self.assertEqual(report.window_filtered_count, 4)
        for sl in report.slices:
            for item in sl.samples:
                self.assertGreaterEqual(item.cycle_ts, 1030)
                self.assertLessEqual(item.cycle_ts, 1105)

    def test_bypassed_and_padded_cells_zero_contribution(self) -> None:
        base_samples = self.intake.generate_synthetic_stack("STACK-MASK", cell_count=12)
        with_padding = list(base_samples) + [
            self.intake.make_padding_sample("STACK-MASK", 1, 1733700000),
            CellPairSample(
                stack_id="STACK-MASK",
                cell_pair_no=99,
                feed_tds_ppm=99999.0,
                cell_voltage_v=2.9,
                current_density_ma_cm2=8.5,
                flow_rate_lpm=0.1,
                rinse_cycle_count=999.0,
                inlet_temp_c=40.0,
                polar_drop_kpa=450.0,
                cell_weight=5.0,
                is_bypassed_cell=True,
                cycle_ts=1733700999,
            ),
            CellPairSample(
                stack_id="STACK-MASK",
                cell_pair_no=100,
                feed_tds_ppm=50000.0,
                cell_voltage_v=1.5,
                current_density_ma_cm2=2.0,
                flow_rate_lpm=1.2,
                rinse_cycle_count=500.0,
                inlet_temp_c=30.0,
                polar_drop_kpa=220.0,
                cell_weight=0.0,
                is_bypassed_cell=False,
                cycle_ts=1733701000,
            ),
        ]
        ledger = StackLedgerStore(":memory:")
        try:
            scaler = BrineScaleService(ledger)
            gate = PolarGateService()
            agg = ElectrodeAggregator()
            ver = ledger.get_active_version()

            _, scaled_base = scaler.fit_transform(base_samples)
            _, scaled_pad = scaler.fit_transform(with_padding)

            grad_base = agg.reduce_all(
                gate.evaluate_batch(scaled_base).verdicts,
                ver.weights,
                ver.bias,
                ReductionMode.FULL_STACK,
            )
            grad_pad = agg.reduce_all(
                gate.evaluate_batch(scaled_pad).verdicts,
                ver.weights,
                ver.bias,
                ReductionMode.FULL_STACK,
            )
            self.assertEqual(grad_base.weight_grads, grad_pad.weight_grads)
            self.assertEqual(grad_base.bias_grad, grad_pad.bias_grad)
            self.assertEqual(grad_base.weighted_loss, grad_pad.weighted_loss)
            self.assertEqual(grad_base.effective_weight_sum, grad_pad.effective_weight_sum)
            self.assertEqual(grad_pad.zero_contribution_count, 3)
        finally:
            ledger.close()

    def test_padding_to_batch_multiple_tags_mask(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-PAD", cell_count=10)
        report = self.intake.ingest_and_slice(
            samples,
            IntakeSlicePolicy(micro_batch_size=4, pad_to_batch_multiple=True),
        )
        self.assertEqual(report.retained_count, 12)
        self.assertEqual(report.active_count, 10)
        self.assertEqual(report.bypassed_or_padded_count, 2)
        self.assertEqual(report.batch_count, 3)
        self.assertEqual(report.slices[-1].masked_count, 2)

    def test_shard_by_cell_modulo_deterministic(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-SHARD", cell_count=18)
        shards = self.intake.shard_by_cell_modulo(samples, num_shards=4)
        self.assertEqual(len(shards), 4)
        total = sum(len(sl.samples) for sl in shards)
        self.assertEqual(total, 18)
        for sl in shards:
            mods = {item.cell_pair_no % 4 for item in sl.samples}
            self.assertEqual(len(mods), 1)

    def test_invalid_policy_parameters_rejected(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-ERR", cell_count=4)
        with self.assertRaises(ValueError):
            self.intake.ingest_and_slice(samples, IntakeSlicePolicy(micro_batch_size=0))
        with self.assertRaises(ValueError):
            self.intake.filter_cycle_window(samples, min_cycle_ts=500, max_cycle_ts=400)
        with self.assertRaises(ValueError):
            self.intake.shard_by_cell_modulo(samples, num_shards=0)


if __name__ == "__main__":
    unittest.main()
