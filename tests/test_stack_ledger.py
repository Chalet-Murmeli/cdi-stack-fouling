"""Unit tests for stack_ledger SQLite WAL persistence and concurrency guards."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cdi_stack_fouling.stack_ledger import (
    CommitConflictError,
    OptimisticLockError,
    QuarantinedCellRecord,
    StackLedgerStore,
    VersionNotFoundError,
)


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


if __name__ == "__main__":
    unittest.main()
