"""Unit tests for foul_accum module."""

from __future__ import annotations

import dataclasses
import math
import unittest

from cdi_stack_fouling.cell_intake import CellIntakeService
from cdi_stack_fouling.electrode_agg import ReductionMode
from cdi_stack_fouling.foul_accum import FoulAccumConfig, FoulingAccumulator
from cdi_stack_fouling.stack_ledger import CommitConflictError, StackLedgerStore


class TestFoulAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = StackLedgerStore(":memory:")
        self.intake = CellIntakeService()
        self.accum = FoulingAccumulator(self.ledger, intake=self.intake)

    def tearDown(self) -> None:
        self.ledger.close()

    def test_gradient_norm_clipping_and_adsorption_decay(self) -> None:
        cfg = FoulAccumConfig(
            learning_rate=0.1,
            max_grad_norm=2.0,
            adsorption_weight_decay=0.05,
        )
        accum = FoulingAccumulator(self.ledger, intake=self.intake, config=cfg)
        base = self.ledger.get_active_version()
        update = accum.apply_gradient_update(base, (6.0, 8.0, 0.0, 0.0, 0.0, 0.0), 0.0)
        self.assertAlmostEqual(update.pre_clip_norm, 10.0, places=12)
        self.assertAlmostEqual(update.post_clip_norm, 2.0, places=12)
        self.assertAlmostEqual(update.clip_scale, 0.2, places=12)
        expected_w0 = base.weights[0] * (1.0 - 0.1 * 0.05) - 0.1 * 1.2
        self.assertAlmostEqual(update.new_weights[0], expected_w0, places=12)

    def test_idempotent_commit_and_payload_conflict_guard(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-ACC", cell_count=16)
        first = self.accum.run_and_commit_cycle(samples, commit_token="cycle-idem-01")
        self.assertFalse(first.was_idempotent_replay)
        self.assertEqual(first.committed_version.revision, 2)

        replay = self.accum.run_and_commit_cycle(samples, commit_token="cycle-idem-01")
        self.assertTrue(replay.was_idempotent_replay)
        self.assertEqual(replay.committed_version.version_id, first.committed_version.version_id)

        altered = list(samples)
        altered[0] = dataclasses.replace(altered[0], polar_drop_kpa=altered[0].polar_drop_kpa + 3.5)
        with self.assertRaises(CommitConflictError):
            self.accum.run_and_commit_cycle(altered, commit_token="cycle-idem-01")

    def test_micro_batch_and_sharded_updates_produce_identical_weights(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-EQ", cell_count=24, bypass_every=5)
        base = self.ledger.get_active_version()

        st_mb, _ = self.accum.accumulate_cycle(samples, mode=ReductionMode.MICRO_BATCH, micro_batch_size=5)
        st_sh, _ = self.accum.accumulate_cycle(samples, mode=ReductionMode.CELL_SHARDED, num_shards=4)

        up_mb = self.accum.apply_gradient_update(base, st_mb.gradient.weight_grads, st_mb.gradient.bias_grad)
        up_sh = self.accum.apply_gradient_update(base, st_sh.gradient.weight_grads, st_sh.gradient.bias_grad)
        self.assertEqual(up_mb.new_weights, up_sh.new_weights)
        self.assertEqual(up_mb.new_bias, up_sh.new_bias)

    def test_quarantined_cells_persisted_on_commit(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-QC", cell_count=12)
        samples[2] = dataclasses.replace(samples[2], polar_drop_kpa=150.0)
        samples[5] = dataclasses.replace(samples[5], feed_tds_ppm=float("nan"))

        outcome = self.accum.run_and_commit_cycle(samples, commit_token="cycle-qc-01")
        self.assertEqual(outcome.quarantined_count, 2)
        stored = self.ledger.list_quarantined_cells(active_only=True)
        self.assertEqual(len(stored), 2)
        self.assertTrue(math.isfinite(outcome.checkpoint.weighted_loss))

    def test_cycle_window_filters_late_samples_before_accumulation(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-WIN", cell_count=12, base_ts=2000)
        state, _ = self.accum.accumulate_cycle(
            samples,
            mode=ReductionMode.MICRO_BATCH,
            min_cycle_ts=2045,
            max_cycle_ts=2135,
        )
        self.assertEqual(state.gradient.contributing_cell_count, 7)

    def test_invalid_hyperparameters_rejected(self) -> None:
        bad_cfg = FoulAccumConfig(learning_rate=0.0, max_grad_norm=5.0)
        accum = FoulingAccumulator(self.ledger, config=bad_cfg)
        base = self.ledger.get_active_version()
        with self.assertRaises(ValueError):
            accum.apply_gradient_update(base, (0.1,) * 6, 0.1)


if __name__ == "__main__":
    unittest.main()
