"""Unit tests for foul_accum module."""

from __future__ import annotations

import dataclasses
import math
import threading
import unittest

from cdi_stack_fouling.cell_intake import CellIntakeService
from cdi_stack_fouling.electrode_agg import ReductionMode
from cdi_stack_fouling.foul_accum import FoulAccumConfig, FoulingAccumulator
from cdi_stack_fouling.stack_ledger import (
    CommitConflictError,
    RetractedCommitError,
    StackLedgerStore,
)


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

    def test_retraction_rebuild_matches_full_stack_skipping_bad_batch(self) -> None:
        batch_a = self.intake.generate_synthetic_stack("STACK-A", cell_count=16, base_ts=1733700000)
        batch_b = self.intake.generate_synthetic_stack("STACK-B", cell_count=16, base_ts=1733710000)
        batch_c = self.intake.generate_synthetic_stack("STACK-C", cell_count=16, base_ts=1733720000)
        bad_batch = list(batch_b)
        bad_batch[3] = dataclasses.replace(bad_batch[3], polar_drop_kpa=145.0)

        self.accum.run_and_commit_cycle(batch_a, commit_token="chain-a")
        self.accum.run_and_commit_cycle(batch_b, commit_token="chain-b")
        self.accum.run_and_commit_cycle(bad_batch, commit_token="chain-bad")
        self.accum.run_and_commit_cycle(batch_c, commit_token="chain-c")

        restored, rec = self.accum.retract_and_rebuild("chain-bad")
        self.assertEqual(rec.status, "retracted")

        # Reference: a clean stack that never saw the bad batch.
        ref_ledger = StackLedgerStore(":memory:")
        try:
            ref_accum = FoulingAccumulator(ref_ledger, intake=CellIntakeService())
            ref_accum.run_and_commit_cycle(batch_a, commit_token="ref-a")
            ref_accum.run_and_commit_cycle(batch_b, commit_token="ref-b")
            ref_tip = ref_accum.run_and_commit_cycle(batch_c, commit_token="ref-c").committed_version
        finally:
            ref_ledger.close()

        self.assertEqual(restored.weights, ref_tip.weights)
        self.assertEqual(restored.bias, ref_tip.bias)
        self.assertEqual(restored.scale_anchors, ref_tip.scale_anchors)

        # The rebuilt C checkpoint's metrics were recomputed, not copied stale.
        rebuilt_c = next(c for c in self.ledger.list_checkpoints(False) if c.commit_token == "chain-c")
        self.assertEqual(rebuilt_c.version_id, restored.version_id)
        self.assertTrue(math.isfinite(rebuilt_c.weighted_loss))

        # Replaying the voided token still raises, even with identical raw payload.
        with self.assertRaises(RetractedCommitError):
            self.accum.run_and_commit_cycle(bad_batch, commit_token="chain-bad")

    def test_concurrent_healthy_commits_land_but_stale_writers_are_rejected(self) -> None:
        samples = self.intake.generate_synthetic_stack("STACK-CONC", cell_count=12)
        genesis_rev = self.ledger.get_active_version().revision
        outcomes: list[object] = []
        errors: list[Exception] = []
        barrier = threading.Barrier(4)

        def worker(idx: int) -> None:
            barrier.wait()
            try:
                outcome = self.accum.run_and_commit_cycle(
                    samples, commit_token=f"conc-tok-{idx}", expected_revision=genesis_rev
                )
                outcomes.append(outcome)
            except Exception as exc:  # noqa: BLE001 - asserted below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        # Exactly one writer wins the optimistic lock; the other three are rejected rather
        # than silently overwriting, and exactly one new version/checkpoint exists.
        self.assertEqual(len(outcomes), 1)
        self.assertEqual(len(errors), 3)
        self.assertEqual({type(e).__name__ for e in errors}, {"OptimisticLockError"})
        self.assertEqual(len(self.ledger.list_checkpoints(False)), 1)
        self.assertEqual(self.ledger.get_active_version().revision, genesis_rev + 1)


if __name__ == "__main__":
    unittest.main()
