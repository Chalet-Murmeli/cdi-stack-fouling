"""Unit tests for electrode_agg module."""

from __future__ import annotations

import random
import unittest

from cdi_stack_fouling.brine_scale import BrineScaleService
from cdi_stack_fouling.cell_intake import CellIntakeService
from cdi_stack_fouling.electrode_agg import ElectrodeAggregator, ReductionMode
from cdi_stack_fouling.polar_gate import PolarGateService
from cdi_stack_fouling.stack_ledger import StackLedgerStore


class TestElectrodeAgg(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = StackLedgerStore(":memory:")
        self.intake = CellIntakeService()
        self.scaler = BrineScaleService(self.ledger)
        self.gate = PolarGateService()
        self.agg = ElectrodeAggregator()

    def tearDown(self) -> None:
        self.ledger.close()

    def test_five_mode_reduction_bit_identical(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-5M", cell_count=28, bypass_every=6)
        ver = self.ledger.get_active_version()
        _, scaled = self.scaler.fit_transform(samples)
        verdicts = list(self.gate.evaluate_batch(scaled).verdicts)

        full_grad = self.agg.reduce_all(verdicts, ver.weights, ver.bias, ReductionMode.FULL_STACK)

        single_partials = [
            self.agg.reduce_verdict_shard(
                [v],
                ver.weights,
                ver.bias,
                shard_id=f"cell-{i}",
                mode=ReductionMode.SINGLE_CELL,
            )
            for i, v in enumerate(verdicts)
        ]
        single_grad = self.agg.merge_partials(single_partials, ReductionMode.SINGLE_CELL)

        micro_partials = [
            self.agg.reduce_verdict_shard(
                verdicts[i : i + 5],
                ver.weights,
                ver.bias,
                shard_id=f"mb-{i}",
                mode=ReductionMode.MICRO_BATCH,
            )
            for i in range(0, len(verdicts), 5)
        ]
        micro_grad = self.agg.merge_partials(micro_partials, ReductionMode.MICRO_BATCH)

        shuffled = list(verdicts)
        random.Random(991).shuffle(shuffled)
        shuf_partials = [
            self.agg.reduce_verdict_shard(
                shuffled[i : i + 7],
                ver.weights,
                ver.bias,
                shard_id=f"shuf-{i}",
                mode=ReductionMode.SHUFFLED_ARRIVAL,
            )
            for i in range(0, len(shuffled), 7)
        ]
        shuf_grad = self.agg.merge_partials(shuf_partials, ReductionMode.SHUFFLED_ARRIVAL)

        shard_buckets = [[], [], [], []]
        for v in shuffled:
            shard_buckets[v.scaled_vector.sample.cell_pair_no % 4].append(v)
        shard_partials = [
            self.agg.reduce_verdict_shard(
                bucket,
                ver.weights,
                ver.bias,
                shard_id=f"shard-{idx}",
                mode=ReductionMode.CELL_SHARDED,
            )
            for idx, bucket in enumerate(shard_buckets)
        ]
        sharded_grad = self.agg.merge_partials(shard_partials, ReductionMode.CELL_SHARDED)

        for cand in (single_grad, micro_grad, shuf_grad, sharded_grad):
            self.assertEqual(full_grad.weight_grads, cand.weight_grads)
            self.assertEqual(full_grad.bias_grad, cand.bias_grad)
            self.assertEqual(full_grad.weighted_loss, cand.weighted_loss)
            self.assertEqual(full_grad.effective_weight_sum, cand.effective_weight_sum)
            self.assertEqual(full_grad.canonical_digest, cand.canonical_digest)

    def test_zero_active_cells_produces_exact_zero_gradient(self) -> None:
        samples = [self.intake.make_padding_sample("STACK-Z", idx, 1000) for idx in range(5)]
        ver = self.ledger.get_active_version()
        _, scaled = self.scaler.fit_transform(samples)
        verdicts = self.gate.evaluate_batch(scaled).verdicts
        grad = self.agg.reduce_all(verdicts, ver.weights, ver.bias, ReductionMode.FULL_STACK)

        self.assertEqual(grad.weight_grads, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(grad.bias_grad, 0.0)
        self.assertEqual(grad.weighted_loss, 0.0)
        self.assertEqual(grad.effective_weight_sum, 0.0)
        self.assertEqual(grad.contributing_cell_count, 0)
        self.assertEqual(grad.zero_contribution_count, 5)

    def test_shard_partial_sum_wire_ratio_serialization(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-WIRE", cell_count=6)
        ver = self.ledger.get_active_version()
        _, scaled = self.scaler.fit_transform(samples)
        verdicts = self.gate.evaluate_batch(scaled).verdicts
        partial = self.agg.reduce_verdict_shard(verdicts, ver.weights, ver.bias, shard_id="w-0")
        wire = partial.to_wire_ratios()
        self.assertEqual(wire["shard_id"], "w-0")
        self.assertEqual(len(wire["grad_weight_numerators"]), 6)
        self.assertEqual(wire["contributing_cell_count"], 6)

    def test_single_cell_analytic_gradient_formula(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-ANALYTIC", cell_count=2)
        ver = self.ledger.get_active_version()
        _, scaled = self.scaler.fit_transform(samples)
        verdicts = self.gate.evaluate_batch(scaled).verdicts
        single = self.agg.compute_cell_contribution(verdicts[0], ver.weights, ver.bias)
        z = verdicts[0].scaled_vector.scaled_features
        y = verdicts[0].scaled_vector.sample.polar_drop_kpa
        y_hat = ver.bias + sum(w * x for w, x in zip(ver.weights, z))
        expected_res = y_hat - y
        self.assertAlmostEqual(float(single.residual), expected_res, places=12)
        self.assertAlmostEqual(
            float(single.grad_bias),
            verdicts[0].effective_weight * expected_res,
            places=12,
        )

    def test_dimension_mismatch_raises_value_error(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-DIM", cell_count=3)
        _, scaled = self.scaler.fit_transform(samples)
        verdicts = self.gate.evaluate_batch(scaled).verdicts
        with self.assertRaises(ValueError):
            self.agg.reduce_all(verdicts, (0.1, 0.2), 1.0)

    def test_merge_empty_partials_returns_zero_gradient(self) -> None:
        grad = self.agg.merge_partials([], ReductionMode.MICRO_BATCH)
        self.assertEqual(grad.contributing_cell_count, 0)
        self.assertEqual(grad.merged_shard_count, 0)
        self.assertEqual(grad.grad_l2_norm, 0.0)


if __name__ == "__main__":
    unittest.main()
