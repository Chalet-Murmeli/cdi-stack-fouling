"""Unit tests for stack_ledger SQLite WAL persistence and concurrency guards."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cdi_stack_fouling.stack_ledger import (
    CommitConflictError,
    OptimisticLockError,
    QuarantinedCellRecord,
    RetractedCommitError,
    RetractedVersionError,
    StackLedgerStore,
    VersionNotFoundError,
)

DEFAULT_DIM = 6


def _commit_kwargs(**overrides):
    base = dict(
        expected_revision=1,
        base_version_id="polar-v0001",
        stack_ids=["STACK-X"],
        weights=(0.5, 0.3, 0.2, -0.2, 0.3, -0.1),
        bias=18.2,
        scale_anchors=(1800.0, 1.1, 1.5, 2.5, 120.0, 22.0),
        weighted_loss=1.25,
        grad_l2_norm=0.8,
        effective_weight_sum=12.0,
        active_cell_count=12,
        payload_digest="digest-x",
        clipped_weight_grads=(0.1,) * DEFAULT_DIM,
        clipped_bias_grad=0.2,
        learning_rate=0.045,
        weight_decay=0.0025,
        training_samples=[{"stack_id": "STACK-X", "cell_pair_no": 1, "feed_tds_ppm": 1800.0,
                           "cell_voltage_v": 1.0, "current_density_ma_cm2": 1.4, "flow_rate_lpm": 2.6,
                           "rinse_cycle_count": 120.0, "inlet_temp_c": 21.5, "polar_drop_kpa": 20.0}],
    )
    base.update(overrides)
    return base


class TestStackLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.ledger = StackLedgerStore(":memory:")

    def tearDown(self) -> None:
        self.ledger.close()

    def test_wal_mode_enabled_on_file_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "cdi_ledger.sqlite3"
            store = StackLedgerStore(db_file)
            try:
                self.assertEqual(store.journal_mode(), "wal")
                genesis = store.get_active_version()
                self.assertEqual(genesis.version_id, "polar-v0001")
                self.assertEqual(genesis.revision, 1)
            finally:
                store.close()

    def test_optimistic_lock_rejects_stale_version_commit(self) -> None:
        genesis = self.ledger.get_active_version()
        v2, _, replay = self.ledger.commit_model_update(
            commit_token="tok-1",
            expected_revision=genesis.revision,
            base_version_id=genesis.version_id,
            stack_ids=["STACK-A"],
            weights=(0.5, 0.3, 0.2, -0.2, 0.3, -0.1),
            bias=18.2,
            scale_anchors=genesis.scale_anchors,
            weighted_loss=1.25,
            grad_l2_norm=0.8,
            effective_weight_sum=12.0,
            active_cell_count=12,
            payload_digest="digest-1",
        )
        self.assertFalse(replay)
        self.assertEqual(v2.revision, 2)

        with self.assertRaises(OptimisticLockError):
            self.ledger.commit_model_update(
                commit_token="tok-2-stale",
                expected_revision=genesis.revision,
                base_version_id=genesis.version_id,
                stack_ids=["STACK-B"],
                weights=(0.6, 0.3, 0.2, -0.2, 0.3, -0.1),
                bias=18.4,
                scale_anchors=genesis.scale_anchors,
                weighted_loss=1.1,
                grad_l2_norm=0.7,
                effective_weight_sum=10.0,
                active_cell_count=10,
                payload_digest="digest-2",
            )

    def test_idempotent_commit_and_payload_conflict(self) -> None:
        genesis = self.ledger.get_active_version()
        v2, chk2, replay1 = self.ledger.commit_model_update(
            commit_token="tok-idem",
            expected_revision=1,
            base_version_id=genesis.version_id,
            stack_ids=["STACK-I"],
            weights=genesis.weights,
            bias=18.5,
            scale_anchors=genesis.scale_anchors,
            weighted_loss=0.9,
            grad_l2_norm=0.4,
            effective_weight_sum=8.0,
            active_cell_count=8,
            payload_digest="digest-same",
        )
        v2_again, chk2_again, replay2 = self.ledger.commit_model_update(
            commit_token="tok-idem",
            expected_revision=1,
            base_version_id=genesis.version_id,
            stack_ids=["STACK-I"],
            weights=genesis.weights,
            bias=18.5,
            scale_anchors=genesis.scale_anchors,
            weighted_loss=0.9,
            grad_l2_norm=0.4,
            effective_weight_sum=8.0,
            active_cell_count=8,
            payload_digest="digest-same",
        )
        self.assertFalse(replay1)
        self.assertTrue(replay2)
        self.assertEqual(v2.version_id, v2_again.version_id)
        self.assertEqual(chk2.checkpoint_id, chk2_again.checkpoint_id)

        with self.assertRaises(CommitConflictError):
            self.ledger.commit_model_update(
                commit_token="tok-idem",
                expected_revision=2,
                base_version_id=v2.version_id,
                stack_ids=["STACK-I"],
                weights=genesis.weights,
                bias=19.0,
                scale_anchors=genesis.scale_anchors,
                weighted_loss=0.8,
                grad_l2_norm=0.3,
                effective_weight_sum=8.0,
                active_cell_count=8,
                payload_digest="digest-different",
            )

    def test_retract_commit_isolates_checkpoints_and_quarantined_cells(self) -> None:
        genesis = self.ledger.get_active_version()
        qcell = QuarantinedCellRecord(
            version_id=genesis.version_id,
            commit_token="tok-late",
            stack_id="STACK-LATE",
            cell_pair_no=5,
            reason_code="severe_polar_drop_kpa",
            severity_score=6.2,
            polar_drop_kpa=142.0,
            status="active",
            recorded_at=1733700500,
        )
        self.ledger.commit_model_update(
            commit_token="tok-late",
            expected_revision=1,
            base_version_id=genesis.version_id,
            stack_ids=["STACK-LATE"],
            weights=genesis.weights,
            bias=19.1,
            scale_anchors=genesis.scale_anchors,
            weighted_loss=2.4,
            grad_l2_norm=1.9,
            effective_weight_sum=9.0,
            active_cell_count=9,
            payload_digest="digest-late",
            quarantined_cells=[qcell],
        )
        self.assertEqual(len(self.ledger.list_quarantined_cells(active_only=True)), 1)
        restored, rec = self.ledger.retract_commit("tok-late")
        self.assertEqual(restored.version_id, genesis.version_id)
        self.assertEqual(rec.status, "retracted")
        self.assertEqual(len(self.ledger.list_quarantined_cells(active_only=True)), 0)
        self.assertEqual(len(self.ledger.list_checkpoints(include_retracted=False)), 0)

    def test_rollback_to_earlier_version_allows_clean_new_branch(self) -> None:
        v1 = self.ledger.get_active_version()
        v2, _, _ = self.ledger.commit_model_update(
            commit_token="tok-v2",
            expected_revision=1,
            base_version_id=v1.version_id,
            stack_ids=["STACK-1"],
            weights=v1.weights,
            bias=18.4,
            scale_anchors=v1.scale_anchors,
            weighted_loss=1.5,
            grad_l2_norm=0.9,
            effective_weight_sum=10.0,
            active_cell_count=10,
            payload_digest="d-v2",
        )
        self.ledger.commit_model_update(
            commit_token="tok-v3",
            expected_revision=2,
            base_version_id=v2.version_id,
            stack_ids=["STACK-2"],
            weights=v1.weights,
            bias=18.9,
            scale_anchors=v1.scale_anchors,
            weighted_loss=1.8,
            grad_l2_norm=1.1,
            effective_weight_sum=10.0,
            active_cell_count=10,
            payload_digest="d-v3",
        )
        restored = self.ledger.rollback_to_version(v2.version_id)
        self.assertEqual(restored.version_id, v2.version_id)
        self.assertEqual(len(self.ledger.list_checkpoints(include_retracted=False)), 1)

        v4, _, _ = self.ledger.commit_model_update(
            commit_token="tok-v4-clean",
            expected_revision=2,
            base_version_id=v2.version_id,
            stack_ids=["STACK-3"],
            weights=v1.weights,
            bias=18.6,
            scale_anchors=v1.scale_anchors,
            weighted_loss=1.2,
            grad_l2_norm=0.6,
            effective_weight_sum=10.0,
            active_cell_count=10,
            payload_digest="d-v4",
        )
        self.assertEqual(v4.revision, 4)
        self.assertEqual(v4.parent_version_id, v2.version_id)

    def test_unknown_version_and_token_raise_not_found(self) -> None:
        with self.assertRaises(VersionNotFoundError):
            self.ledger.get_version("polar-v9999")
        with self.assertRaises(VersionNotFoundError):
            self.ledger.rollback_to_version("polar-v9999")
        with self.assertRaises(VersionNotFoundError):
            self.ledger.retract_commit("missing-token")

    def test_retracted_token_never_returns_a_valid_receipt(self) -> None:
        self.ledger.commit_model_update(commit_token="tok-void", **_commit_kwargs())
        self.ledger.retract_commit("tok-void")

        # Same payload replay is denied; no new checkpoint/version is minted.
        with self.assertRaises(RetractedCommitError):
            self.ledger.commit_model_update(commit_token="tok-void", **_commit_kwargs())

        # A retracted token cannot be retracted twice either.
        with self.assertRaises(RetractedCommitError):
            self.ledger.retract_commit("tok-void")

        versions_before = len(self.ledger.list_versions())
        with self.assertRaises(RetractedCommitError):
            self.ledger.commit_model_update(
                commit_token="tok-void", **_commit_kwargs(payload_digest="different")
            )
        self.assertEqual(len(self.ledger.list_versions()), versions_before)
        self.assertEqual(self.ledger.list_checkpoints(include_retracted=False), [])

    def test_retraction_without_successors_needs_no_replay_callable(self) -> None:
        self.ledger.commit_model_update(commit_token="tok-tail", **_commit_kwargs())
        restored, rec = self.ledger.retract_commit("tok-tail")
        self.assertEqual(rec.status, "retracted")
        self.assertEqual(restored.version_id, "polar-v0001")
        self.assertEqual(restored.revision, 1)

    def test_retraction_with_successors_requires_replay_callable(self) -> None:
        self.ledger.commit_model_update(
            commit_token="tok-first", **_commit_kwargs(expected_revision=1)
        )
        self.ledger.commit_model_update(
            commit_token="tok-second",
            **_commit_kwargs(
                expected_revision=2, base_version_id="polar-v0002",
                payload_digest="digest-y", bias=18.6,
            ),
        )
        with self.assertRaises(RuntimeError):
            self.ledger.retract_commit("tok-first")

    def test_rebuild_replays_healthy_successors_and_keeps_them_in_audit(self) -> None:
        replay_calls: list[tuple[str, str]] = []

        def fake_replay(base_vid, payloads, mode, mb_size, min_ts, max_ts):
            replay_calls.append((base_vid, mode))
            return (
                (0.4, 0.2, 0.1, -0.1, 0.2, -0.05),
                17.9,
                (1801.0, 1.1, 1.5, 2.5, 120.0, 22.0),
                0.7,
                0.3,
                11.0,
                11,
            )

        self.ledger.commit_model_update(
            commit_token="tok-bad", **_commit_kwargs(expected_revision=1)
        )
        self.ledger.commit_model_update(
            commit_token="tok-good",
            **_commit_kwargs(
                expected_revision=2, base_version_id="polar-v0002",
                payload_digest="digest-good", bias=19.0,
            ),
        )
        restored, rec = self.ledger.retract_commit("tok-bad", replay_step=fake_replay)

        self.assertEqual(rec.status, "retracted")
        # Replay ran exactly once for the healthy successor, anchored on the bad batch's base.
        self.assertEqual(replay_calls, [("polar-v0001", "micro_batch")])

        active_chks = self.ledger.list_checkpoints(include_retracted=False)
        self.assertEqual([c.commit_token for c in active_chks], ["tok-good"])
        self.assertEqual(active_chks[0].weighted_loss, 0.7)
        self.assertEqual(active_chks[0].version_id, restored.version_id)
        self.assertEqual(restored.bias, 17.9)
        self.assertEqual(restored.parent_version_id, "polar-v0001")

        all_chks = self.ledger.list_checkpoints(include_retracted=True)
        self.assertEqual({c.status for c in all_chks}, {"committed", "retracted"})
        voided = next(c for c in all_chks if c.commit_token == "tok-bad")
        self.assertEqual(voided.status, "retracted")

    def test_retracted_and_superseded_versions_remain_queryable_but_cannot_go_live(self) -> None:
        def fake_replay(base_vid, payloads, mode, mb_size, min_ts, max_ts):
            return (
                (0.4, 0.2, 0.1, -0.1, 0.2, -0.05), 17.9,
                (1801.0, 1.1, 1.5, 2.5, 120.0, 22.0), 0.7, 0.3, 11.0, 11,
            )

        self.ledger.commit_model_update(
            commit_token="tok-bad", **_commit_kwargs(expected_revision=1)
        )
        bad_vid = self.ledger.get_active_version().version_id
        self.ledger.commit_model_update(
            commit_token="tok-good",
            **_commit_kwargs(
                expected_revision=2, base_version_id="polar-v0002",
                payload_digest="digest-good", bias=19.0,
            ),
        )
        superseded_vid = self.ledger.get_active_version().version_id
        self.ledger.retract_commit("tok-bad", replay_step=fake_replay)

        # Historical versions are still fully inspectable.
        statuses = {v.version_id: v.status for v in self.ledger.list_versions()}
        self.assertEqual(statuses[bad_vid], "retracted")
        self.assertEqual(statuses[superseded_vid], "superseded")

        # Neither tainted version may ever be restored to live.
        with self.assertRaises(RetractedVersionError):
            self.ledger.rollback_to_version(bad_vid)
        with self.assertRaises(RetractedVersionError):
            self.ledger.rollback_to_version(superseded_vid)

        # The clean base version remains a legal rollback target.
        restored = self.ledger.rollback_to_version("polar-v0001")
        self.assertEqual(restored.version_id, "polar-v0001")

    def test_consecutive_retractions_rebuild_linear_lineage_with_stable_identity(self) -> None:
        seen_bases: list[str] = []

        def fake_replay(base_vid, payloads, mode, mb_size, min_ts, max_ts):
            seen_bases.append(base_vid)
            return (
                (0.4, 0.2, 0.1, -0.1, 0.2, -0.05), 17.9,
                (1801.0, 1.1, 1.5, 2.5, 120.0, 22.0), 0.7, 0.3, 11.0, 11,
            )

        self.ledger.commit_model_update(commit_token="t1", **_commit_kwargs(expected_revision=1))
        self.ledger.commit_model_update(
            commit_token="t2", **_commit_kwargs(
                expected_revision=2, base_version_id="polar-v0002", payload_digest="d2"))
        self.ledger.commit_model_update(
            commit_token="t3", **_commit_kwargs(
                expected_revision=3, base_version_id="polar-v0003", payload_digest="d3"))

        self.ledger.retract_commit("t1", replay_step=fake_replay)
        # After the first rebuild, t2/t3 are committed again with new versions; retract t2.
        self.ledger.retract_commit("t2", replay_step=fake_replay)

        active = self.ledger.list_checkpoints(include_retracted=False)
        self.assertEqual([c.commit_token for c in active], ["t3"])
        log_rows = {
            r["commit_token"]: r["status"]
            for r in self.ledger._conn.execute(
                "SELECT commit_token, status FROM stack_commit_log"
            ).fetchall()
        }
        self.assertEqual(log_rows["t1"], "retracted")
        self.assertEqual(log_rows["t2"], "retracted")
        self.assertEqual(log_rows["t3"], "committed")

    def test_file_ledger_migrates_rebuild_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "cdi_migrate.sqlite3"
            store = StackLedgerStore(db_file)
            try:
                store.commit_model_update(commit_token="mig-1", **_commit_kwargs())
                cols = {r["name"] for r in store._conn.execute(
                    "PRAGMA table_info(stack_commit_log)").fetchall()}
                for required in (
                    "seq_no", "samples_json", "mode", "micro_batch_size",
                    "min_cycle_ts", "max_cycle_ts", "clipped_grads_json",
                ):
                    self.assertIn(required, cols)
            finally:
                store.close()
            # Reopen to prove the additive migration is idempotent.
            reopened = StackLedgerStore(db_file)
            try:
                self.assertEqual(reopened.get_active_version().version_id, "polar-v0002")
            finally:
                reopened.close()


if __name__ == "__main__":
    unittest.main()
