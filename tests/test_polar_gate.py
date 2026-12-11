"""Unit tests for polar_gate module."""

from __future__ import annotations

import dataclasses
import unittest

from cdi_stack_fouling.brine_scale import BrineScaleService
from cdi_stack_fouling.cell_intake import CellIntakeService
from cdi_stack_fouling.polar_gate import PolarGatePolicy, PolarGateService
from cdi_stack_fouling.stack_ledger import StackLedgerStore


class TestPolarGate(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = StackLedgerStore(":memory:")
        self.intake = CellIntakeService()
        self.scaler = BrineScaleService(self.ledger)
        self.gate = PolarGateService()

    def tearDown(self) -> None:
        self.ledger.close()

    def test_nominal_cells_accepted_with_unit_attenuation(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-NOM", cell_count=12)
        _, scaled = self.scaler.fit_transform(samples)
        result = self.gate.evaluate_batch(scaled)
        self.assertEqual(result.accepted_count, 12)
        self.assertEqual(result.quarantined_count, 0)
        self.assertEqual(result.downweighted_count, 0)
        self.assertEqual(result.arbitrations[0].action, "continue")

    def test_sentinel_and_severe_polarization_quarantine(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-Q", cell_count=12)
        samples[0] = dataclasses.replace(samples[0], polar_drop_kpa=140.0)
        samples[1] = dataclasses.replace(samples[1], flow_rate_lpm=0.12)
        samples[2] = dataclasses.replace(samples[2], feed_tds_ppm=-999.0)

        _, scaled = self.scaler.fit_transform(samples)
        result = self.gate.evaluate_batch(scaled)
        self.assertEqual(result.quarantined_count, 3)
        for idx in (0, 1, 2):
            self.assertEqual(result.verdicts[idx].effective_weight, 0.0)
            self.assertIn(result.verdicts[idx].status, {"quarantined", "sentinel_quarantined"})

    def test_mild_polarization_downweights_without_quarantine(self) -> None:
        policy = PolarGatePolicy(
            mild_polar_drop_kpa=50.0,
            severe_polar_drop_kpa=110.0,
            zscore_quarantine_threshold=8.0,
        )
        gate = PolarGateService(policy)
        samples = self.intake.generate_synthetic_stack("STACK-MILD", cell_count=12)
        samples[4] = dataclasses.replace(samples[4], polar_drop_kpa=68.0)

        _, scaled = self.scaler.fit_transform(samples)
        result = gate.evaluate_batch(scaled)
        verdict = result.verdicts[4]
        self.assertEqual(verdict.status, "downweighted")
        self.assertLess(verdict.attenuation_factor, 1.0)
        self.assertGreater(verdict.effective_weight, 0.0)

    def test_resistance_spike_triggers_quarantine(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-RES", cell_count=10)
        samples[5] = dataclasses.replace(
            samples[5],
            cell_voltage_v=1.8,
            current_density_ma_cm2=0.4,
        )
        _, scaled = self.scaler.fit_transform(samples)
        result = self.gate.evaluate_batch(scaled)
        self.assertEqual(result.verdicts[5].status, "quarantined")
        self.assertIn("electrode_scaling_resistance_spike", result.verdicts[5].reason_code)

    def test_backwash_and_immediate_flush_arbitration(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-BW", cell_count=10)
        # 2 of 10 quarantined -> 20% -> schedule_backwash
        samples[0] = dataclasses.replace(samples[0], polar_drop_kpa=125.0)
        samples[1] = dataclasses.replace(samples[1], polar_drop_kpa=130.0)
        _, scaled_bw = self.scaler.fit_transform(samples)
        res_bw = self.gate.evaluate_batch(scaled_bw)
        self.assertEqual(res_bw.arbitrations[0].action, "schedule_backwash")

        # 4 of 10 quarantined -> 40% -> immediate_flush
        samples[2] = dataclasses.replace(samples[2], polar_drop_kpa=135.0)
        samples[3] = dataclasses.replace(samples[3], polar_drop_kpa=140.0)
        _, scaled_flush = self.scaler.fit_transform(samples)
        res_flush = self.gate.evaluate_batch(scaled_flush)
        self.assertEqual(res_flush.arbitrations[0].action, "immediate_flush")

    def test_bypassed_cells_stay_zero_weight_and_excluded_from_backwash_ratio(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-BYP", cell_count=8, bypass_every=2)
        _, scaled = self.scaler.fit_transform(samples)
        res = self.gate.evaluate_batch(scaled)
        self.assertEqual(res.bypassed_count, 4)
        self.assertEqual(res.arbitrations[0].active_evaluated_count, 4)
        for verdict in res.verdicts:
            if verdict.status == "bypassed":
                self.assertEqual(verdict.effective_weight, 0.0)


if __name__ == "__main__":
    unittest.main()
