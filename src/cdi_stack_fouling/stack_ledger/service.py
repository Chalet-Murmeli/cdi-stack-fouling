"""SQLite WAL persistence for CDI model versions, checkpoints, and rollback isolation."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable, Sequence

from .contracts import (
    CommitConflictError,
    FoulingCheckpoint,
    OptimisticLockError,
    PolarModelVersion,
    QuarantinedCellRecord,
    RetractedCommitError,
    RetractedVersionError,
    StackCommitRecord,
    VersionNotFoundError,
)

# Replay output produced by the training layer when a healthy successor batch is re-derived
# against a rebuilt base version after retraction.
StepReplay = tuple[
    Sequence[float],  # new weights
    float,            # new bias
    Sequence[float],  # feature scale anchors
    float,            # weighted loss
    float,            # post-clip gradient norm
    float,            # effective weight sum
    int,              # active cell count
]
ReplayCallable = Callable[[str, list[dict], str, int | None, int | None, int | None], StepReplay]

DEFAULT_WEIGHTS: tuple[float, ...] = (0.45, 0.35, 0.28, -0.22, 0.30, -0.10)
DEFAULT_BIAS: float = 18.0
DEFAULT_SCALE_ANCHORS: tuple[float, ...] = (1800.0, 1.10, 1.50, 2.50, 120.0, 22.0)

# Rows replayed per page during lineage rebuild; keeps retraction working memory
# bounded regardless of how many historical batches have accumulated.
REPLAY_PAGE_SIZE = 128

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS polar_model_versions (
    version_id TEXT PRIMARY KEY, revision INTEGER NOT NULL UNIQUE, parent_version_id TEXT,
    weights_json TEXT NOT NULL, bias REAL NOT NULL, scale_anchors_json TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'active', created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS fouling_checkpoints (
    checkpoint_id TEXT PRIMARY KEY, version_id TEXT NOT NULL, commit_token TEXT NOT NULL UNIQUE,
    weighted_loss REAL NOT NULL, grad_l2_norm REAL NOT NULL, effective_weight_sum REAL NOT NULL,
    active_cell_count INTEGER NOT NULL, payload_digest TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'committed', created_at INTEGER NOT NULL,
    FOREIGN KEY (version_id) REFERENCES polar_model_versions(version_id)
);
CREATE TABLE IF NOT EXISTS stack_commit_log (
    commit_token TEXT PRIMARY KEY, seq_no INTEGER NOT NULL,
    stack_ids_json TEXT NOT NULL, base_version_id TEXT NOT NULL,
    resulting_version_id TEXT NOT NULL, payload_digest TEXT NOT NULL,
    samples_json TEXT NOT NULL, mode TEXT NOT NULL,
    micro_batch_size INTEGER, min_cycle_ts INTEGER, max_cycle_ts INTEGER,
    clipped_grads_json TEXT NOT NULL, clipped_bias_grad REAL NOT NULL,
    learning_rate REAL NOT NULL, weight_decay REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'committed', created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS quarantined_cells (
    id INTEGER PRIMARY KEY AUTOINCREMENT, version_id TEXT NOT NULL, commit_token TEXT NOT NULL,
    stack_id TEXT NOT NULL, cell_pair_no INTEGER NOT NULL, reason_code TEXT NOT NULL,
    severity_score REAL NOT NULL, polar_drop_kpa REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'active', recorded_at INTEGER NOT NULL
);
"""

# Additive migration for ledger files created before lineage-rebuild support.
_COMMIT_LOG_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("seq_no", "INTEGER NOT NULL DEFAULT 0"),
    ("clipped_grads_json", "TEXT NOT NULL DEFAULT ''"),
    ("clipped_bias_grad", "REAL NOT NULL DEFAULT 0.0"),
    ("learning_rate", "REAL NOT NULL DEFAULT 0.0"),
    ("weight_decay", "REAL NOT NULL DEFAULT 0.0"),
    ("samples_json", "TEXT NOT NULL DEFAULT ''"),
    ("mode", "TEXT NOT NULL DEFAULT 'micro_batch'"),
    ("micro_batch_size", "INTEGER"),
    ("min_cycle_ts", "INTEGER"),
    ("max_cycle_ts", "INTEGER"),
)


class StackLedgerStore:
    """Thread-safe SQLite WAL ledger with optimistic locking and rollback isolation."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.executescript(SCHEMA_SQL)
            self._migrate_commit_log()
            if not self._conn.execute("SELECT 1 FROM polar_model_versions LIMIT 1").fetchone():
                self._conn.execute(
                    "INSERT INTO polar_model_versions VALUES (?,?,?,?,?,?,1,'active',?)",
                    ("polar-v0001", 1, None, json.dumps(list(DEFAULT_WEIGHTS)), DEFAULT_BIAS, json.dumps(list(DEFAULT_SCALE_ANCHORS)), int(time.time())),
                )
            self._conn.commit()

    def _migrate_commit_log(self) -> None:
        """Backfill lineage-rebuild columns on ledger databases created by older releases."""
        existing = {row["name"] for row in self._conn.execute("PRAGMA table_info(stack_commit_log)").fetchall()}
        for column, ddl in _COMMIT_LOG_MIGRATIONS:
            if column not in existing:
                self._conn.execute(f"ALTER TABLE stack_commit_log ADD COLUMN {column} {ddl}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row else "unknown"

    def _row_to_version(self, r: sqlite3.Row) -> PolarModelVersion:
        return PolarModelVersion(
            version_id=str(r["version_id"]), revision=int(r["revision"]),
            parent_version_id=r["parent_version_id"],
            weights=tuple(float(v) for v in json.loads(r["weights_json"])),
            bias=float(r["bias"]),
            scale_anchors=tuple(float(v) for v in json.loads(r["scale_anchors_json"])),
            is_active=bool(r["is_active"]), status=str(r["status"]), created_at=int(r["created_at"]),
        )

    def _row_to_checkpoint(self, r: sqlite3.Row) -> FoulingCheckpoint:
        return FoulingCheckpoint(
            checkpoint_id=str(r["checkpoint_id"]), version_id=str(r["version_id"]),
            commit_token=str(r["commit_token"]), weighted_loss=float(r["weighted_loss"]),
            grad_l2_norm=float(r["grad_l2_norm"]), effective_weight_sum=float(r["effective_weight_sum"]),
            active_cell_count=int(r["active_cell_count"]), payload_digest=str(r["payload_digest"]),
            status=str(r["status"]), created_at=int(r["created_at"]),
        )

    def get_active_version(self) -> PolarModelVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM polar_model_versions WHERE is_active = 1 LIMIT 1").fetchone()
            if row is None:
                raise VersionNotFoundError("no active polarization model version found")
            return self._row_to_version(row)

    def get_version(self, version_id: str) -> PolarModelVersion:
        with self._lock:
            row = self._conn.execute("SELECT * FROM polar_model_versions WHERE version_id = ?", (version_id,)).fetchone()
            if row is None:
                raise VersionNotFoundError(f"unknown model version: {version_id}")
            return self._row_to_version(row)

    def list_versions(self) -> list[PolarModelVersion]:
        """Return every pinned version, including retracted/superseded history (never deleted)."""
        with self._lock:
            rows = self._conn.execute("SELECT * FROM polar_model_versions ORDER BY revision ASC").fetchall()
            return [self._row_to_version(r) for r in rows]

    def list_checkpoints(self, include_retracted: bool = False) -> list[FoulingCheckpoint]:
        with self._lock:
            sql = "SELECT * FROM fouling_checkpoints"
            if not include_retracted:
                sql += " WHERE status = 'committed'"
            rows = self._conn.execute(f"{sql} ORDER BY created_at ASC, checkpoint_id ASC").fetchall()
            return [self._row_to_checkpoint(r) for r in rows]

    def list_quarantined_cells(self, active_only: bool = True) -> list[QuarantinedCellRecord]:
        with self._lock:
            sql = "SELECT * FROM quarantined_cells" + (" WHERE status = 'active'" if active_only else "") + " ORDER BY id ASC"
            return [
                QuarantinedCellRecord(
                    version_id=str(r["version_id"]), commit_token=str(r["commit_token"]),
                    stack_id=str(r["stack_id"]), cell_pair_no=int(r["cell_pair_no"]),
                    reason_code=str(r["reason_code"]), severity_score=float(r["severity_score"]),
                    polar_drop_kpa=float(r["polar_drop_kpa"]), status=str(r["status"]),
                    recorded_at=int(r["recorded_at"]),
                )
                for r in self._conn.execute(sql).fetchall()
            ]

    def commit_model_update(
        self, *, commit_token: str, expected_revision: int, base_version_id: str,
        stack_ids: Sequence[str], weights: Sequence[float], bias: float,
        scale_anchors: Sequence[float], weighted_loss: float, grad_l2_norm: float,
        effective_weight_sum: float, active_cell_count: int, payload_digest: str,
        quarantined_cells: Sequence[QuarantinedCellRecord] = (), now_ts: int | None = None,
        clipped_weight_grads: Sequence[float] | None = None, clipped_bias_grad: float | None = None,
        learning_rate: float | None = None, weight_decay: float | None = None,
        training_samples: Sequence[dict] | None = None, mode: str = "micro_batch",
        micro_batch_size: int | None = None, min_cycle_ts: int | None = None,
        max_cycle_ts: int | None = None,
    ) -> tuple[PolarModelVersion, FoulingCheckpoint, bool]:
        """Atomically persist a model update with optimistic lock and idempotency."""
        if not commit_token.strip():
            raise ValueError("commit_token must be non-empty")
        ts = int(time.time()) if now_ts is None else int(now_ts)
        grads_json = json.dumps([float(g) for g in (clipped_weight_grads or ())])
        clipped_bias = float(clipped_bias_grad if clipped_bias_grad is not None else 0.0)
        lr = float(learning_rate if learning_rate is not None else 0.0)
        wd = float(weight_decay if weight_decay is not None else 0.0)
        samples_json = json.dumps(list(training_samples or ()))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM stack_commit_log WHERE commit_token = ?", (commit_token,)
                ).fetchone()
                if existing is not None:
                    existing_status = str(existing["status"])
                    if existing_status == "retracted":
                        raise RetractedCommitError(
                            f"commit_token {commit_token} was retracted and cannot produce a new receipt"
                        )
                    if existing_status != "committed":
                        raise CommitConflictError(
                            f"commit_token {commit_token} is {existing_status} and cannot be replayed"
                        )
                    if str(existing["payload_digest"]) != payload_digest:
                        raise CommitConflictError(f"commit_token {commit_token} payload mismatch")
                    ver = self.get_version(str(existing["resulting_version_id"]))
                    chk = self._conn.execute(
                        "SELECT * FROM fouling_checkpoints WHERE commit_token = ?", (commit_token,)
                    ).fetchone()
                    self._conn.rollback()
                    return ver, self._row_to_checkpoint(chk), True

                active = self._conn.execute("SELECT * FROM polar_model_versions WHERE is_active = 1 LIMIT 1").fetchone()
                if active is None:
                    raise VersionNotFoundError("no active version available")
                if int(active["revision"]) != expected_revision or str(active["version_id"]) != base_version_id:
                    raise OptimisticLockError(
                        f"expected ({base_version_id}, rev={expected_revision}), found ({active['version_id']}, rev={active['revision']})"
                    )

                next_rev = int(self._conn.execute("SELECT COALESCE(MAX(revision), 0) FROM polar_model_versions").fetchone()[0]) + 1
                next_seq = int(self._conn.execute("SELECT COALESCE(MAX(seq_no), 0) FROM stack_commit_log").fetchone()[0]) + 1
                next_vid = f"polar-v{next_rev:04d}"
                chk_id = f"chk-{next_rev:04d}-{commit_token[:12]}"

                self._conn.execute("UPDATE polar_model_versions SET is_active = 0 WHERE is_active = 1")
                self._conn.execute(
                    "INSERT INTO polar_model_versions VALUES (?,?,?,?,?,?,1,'active',?)",
                    (next_vid, next_rev, base_version_id, json.dumps([float(w) for w in weights]),
                     float(bias), json.dumps([float(a) for a in scale_anchors]), ts),
                )
                self._conn.execute(
                    "INSERT INTO fouling_checkpoints VALUES (?,?,?,?,?,?,?,?,'committed',?)",
                    (chk_id, next_vid, commit_token, float(weighted_loss), float(grad_l2_norm),
                     float(effective_weight_sum), int(active_cell_count), payload_digest, ts),
                )
                self._conn.execute(
                    "INSERT INTO stack_commit_log VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'committed',?)",
                    (commit_token, next_seq, json.dumps(sorted(set(stack_ids))), base_version_id, next_vid,
                     payload_digest, samples_json, mode, micro_batch_size, min_cycle_ts, max_cycle_ts,
                     grads_json, clipped_bias, lr, wd, ts),
                )
                for qc in quarantined_cells:
                    self._conn.execute(
                        "INSERT INTO quarantined_cells (version_id,commit_token,stack_id,cell_pair_no,reason_code,severity_score,polar_drop_kpa,status,recorded_at) VALUES (?,?,?,?,?,?,?,'active',?)",
                        (next_vid, commit_token, qc.stack_id, qc.cell_pair_no, qc.reason_code, float(qc.severity_score), float(qc.polar_drop_kpa), ts),
                    )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            chk_row = self._conn.execute("SELECT * FROM fouling_checkpoints WHERE checkpoint_id = ?", (chk_id,)).fetchone()
            return self.get_version(next_vid), self._row_to_checkpoint(chk_row), False

    def _assert_rollback_target_active(self, target: sqlite3.Row) -> None:
        status = str(target["status"])
        if status in {"retracted", "superseded"}:
            raise RetractedVersionError(
                f"version {target['version_id']} is {status} and contains a voided batch; it must never go live again"
            )

    def rollback_to_version(self, target_version_id: str) -> PolarModelVersion:
        """Roll back active state to target_version_id and isolate all later revisions."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target = self._conn.execute("SELECT * FROM polar_model_versions WHERE version_id = ?", (target_version_id,)).fetchone()
                if target is None:
                    raise VersionNotFoundError(f"cannot rollback to unknown version {target_version_id}")
                self._assert_rollback_target_active(target)
                later_vids = [
                    str(r["version_id"])
                    for r in self._conn.execute("SELECT version_id FROM polar_model_versions WHERE revision > ?", (int(target["revision"]),)).fetchall()
                ]
                self._conn.execute("UPDATE polar_model_versions SET is_active = 0")
                self._conn.execute("UPDATE polar_model_versions SET is_active = 1, status = 'active' WHERE version_id = ?", (target_version_id,))
                if later_vids:
                    ph = ",".join("?" for _ in later_vids)
                    for tbl, col in (("polar_model_versions", "version_id"), ("fouling_checkpoints", "version_id"), ("stack_commit_log", "resulting_version_id"), ("quarantined_cells", "version_id")):
                        self._conn.execute(f"UPDATE {tbl} SET status = 'rolled_back' WHERE {col} IN ({ph})", later_vids)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            return self.get_version(target_version_id)

    def retract_commit(
        self, commit_token: str, replay_step: ReplayCallable | None = None,
    ) -> tuple[PolarModelVersion, StackCommitRecord]:
        """Retract a late/corrupted batch and rebuild the lineage with healthy batches replayed.

        The retracted batch's gradient step is skipped; every healthy batch that followed it
        on the active lineage is recomputed in original order from its persisted raw samples
        against the rebuilt base versions, producing bit-identical parameters to a full-stack
        run that never saw the bad batch. Versions preceding the bad batch are untouched.
        Retracted and superseded versions remain queryable but can never go live again.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target = self._conn.execute(
                    "SELECT * FROM stack_commit_log WHERE commit_token = ?", (commit_token,)
                ).fetchone()
                if target is None:
                    raise VersionNotFoundError(f"unknown commit_token: {commit_token}")
                target_status = str(target["status"])
                if target_status == "retracted":
                    raise RetractedCommitError(
                        f"commit_token {commit_token} is already retracted and cannot produce a new receipt"
                    )
                if target_status != "committed":
                    raise CommitConflictError(
                        f"commit_token {commit_token} is {target_status} and cannot be retracted"
                    )

                base_vid = str(target["base_version_id"])
                base_version = self._conn.execute(
                    "SELECT * FROM polar_model_versions WHERE version_id = ?", (base_vid,)
                ).fetchone()
                if base_version is None:
                    raise VersionNotFoundError(f"base version {base_vid} of commit {commit_token} is missing")

                # Active lineage = committed steps in arrival order; only these participate
                # in the rebuild. Rolled-back branches are already isolated and stay untouched.
                lineage = self._conn.execute(
                    "SELECT commit_token, resulting_version_id FROM stack_commit_log "
                    "WHERE status = 'committed' ORDER BY seq_no ASC"
                ).fetchall()
                tokens = [str(r["commit_token"]) for r in lineage]
                if commit_token not in tokens:
                    raise CommitConflictError(
                        f"commit_token {commit_token} is not on the active lineage and cannot be retracted"
                    )
                target_index = tokens.index(commit_token)
                retire_vids = [str(r["resulting_version_id"]) for r in lineage[target_index:]]
                target_vid = str(target["resulting_version_id"])
                later_vids = retire_vids[1:]
                successor_tokens = tokens[target_index + 1:]

                # Versions up to and including the bad batch's base are untouched: their
                # gradient steps did not depend on the voided batch. Only the bad batch's own
                # version ('retracted') and its healthy successors ('superseded', rebuilt below)
                # leave the live lineage. All retired rows stay queryable but can never go live.
                self._conn.execute("UPDATE polar_model_versions SET is_active = 0 WHERE is_active = 1")
                self._conn.execute(
                    "UPDATE polar_model_versions SET is_active = 1 WHERE version_id = ?",
                    (base_vid,),
                )
                self._conn.execute(
                    "UPDATE polar_model_versions SET status = 'retracted' WHERE version_id = ?",
                    (target_vid,),
                )
                if later_vids:
                    ph = ",".join("?" for _ in later_vids)
                    self._conn.execute(
                        f"UPDATE polar_model_versions SET status = 'superseded' WHERE version_id IN ({ph})",
                        later_vids,
                    )

                # Void the bad batch's artifacts; every healthy successor's artifacts are
                # superseded until their gradient steps have been replayed into the new lineage.
                for tbl in ("stack_commit_log", "fouling_checkpoints", "quarantined_cells"):
                    self._conn.execute(
                        f"UPDATE {tbl} SET status = 'retracted' WHERE commit_token = ?", (commit_token,)
                    )
                for token in successor_tokens:
                    for tbl in ("fouling_checkpoints", "quarantined_cells"):
                        self._conn.execute(
                            f"UPDATE {tbl} SET status = 'superseded' WHERE commit_token = ?", (token,)
                        )
                    self._conn.execute(
                        "UPDATE stack_commit_log SET status = 'superseded' WHERE commit_token = ?",
                        (token,),
                    )

                # Stream the healthy successor batches through keyset pages so repeated
                # retractions over a doubling history keep a constant-size working set:
                # each statement is re-executed after the previous page's mutations, and at
                # most REPLAY_PAGE_SIZE full rows (with their samples) are materialized at once.
                max_rev = int(
                    self._conn.execute("SELECT COALESCE(MAX(revision), 0) FROM polar_model_versions").fetchone()[0]
                )
                current = self._row_to_version(base_version)
                final_vid = base_vid
                rebuild_ts = int(time.time())
                last_seq = int(target["seq_no"])
                has_successors = bool(successor_tokens)
                if has_successors and replay_step is None:
                    raise RuntimeError(
                        "retraction requires a replay_step callable to recompute healthy successor batches"
                    )
                while True:
                    page = self._conn.execute(
                        "SELECT * FROM stack_commit_log WHERE status = 'superseded' AND seq_no > ? "
                        "ORDER BY seq_no ASC LIMIT ?",
                        (last_seq, REPLAY_PAGE_SIZE),
                    ).fetchall()
                    if not page:
                        break
                    for row in page:
                        if not str(row["samples_json"]):
                            raise RuntimeError(
                                f"commit {row['commit_token']} predates sample persistence; "
                                "it cannot be recomputed during lineage rebuild"
                            )
                        new_weights, new_bias, anchors, w_loss, g_norm, w_sum, cell_count = replay_step(
                            current.version_id,
                            json.loads(str(row["samples_json"])),
                            str(row["mode"]),
                            row["micro_batch_size"],
                            row["min_cycle_ts"],
                            row["max_cycle_ts"],
                        )
                        max_rev += 1
                        new_vid = f"polar-v{max_rev:04d}"
                        self._conn.execute(
                            "INSERT INTO polar_model_versions VALUES (?,?,?,?,?,?,0,'active',?)",
                            (new_vid, max_rev, current.version_id, json.dumps([float(w) for w in new_weights]),
                             float(new_bias), json.dumps([float(a) for a in anchors]), rebuild_ts),
                        )
                        self._conn.execute(
                            "UPDATE fouling_checkpoints SET version_id = ?, status = 'committed', "
                            "weighted_loss = ?, grad_l2_norm = ?, effective_weight_sum = ?, active_cell_count = ? "
                            "WHERE commit_token = ?",
                            (new_vid, float(w_loss), float(g_norm), float(w_sum), int(cell_count),
                             str(row["commit_token"])),
                        )
                        self._conn.execute(
                            "UPDATE quarantined_cells SET version_id = ?, status = 'active' "
                            "WHERE commit_token = ?",
                            (new_vid, str(row["commit_token"])),
                        )
                        self._conn.execute(
                            "UPDATE stack_commit_log SET base_version_id = ?, resulting_version_id = ?, "
                            "status = 'committed' WHERE commit_token = ?",
                            (current.version_id, new_vid, str(row["commit_token"])),
                        )
                        current = self.get_version(new_vid)
                        final_vid = new_vid
                    last_seq = int(page[-1]["seq_no"])

                # Re-assert a single active pointer: clears the temporary base activation so
                # the rebuilt tip (or the base itself when no healthy successors existed) wins.
                self._conn.execute("UPDATE polar_model_versions SET is_active = 0")
                self._conn.execute(
                    "UPDATE polar_model_versions SET is_active = 1, status = 'active' WHERE version_id = ?",
                    (final_vid,),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            upd = self._conn.execute(
                "SELECT * FROM stack_commit_log WHERE commit_token = ?", (commit_token,)
            ).fetchone()
            record = StackCommitRecord(
                commit_token=str(upd["commit_token"]), stack_ids=tuple(json.loads(upd["stack_ids_json"])),
                base_version_id=str(upd["base_version_id"]), resulting_version_id=str(upd["resulting_version_id"]),
                payload_digest=str(upd["payload_digest"]), status=str(upd["status"]), created_at=int(upd["created_at"]),
            )
            return self.get_active_version(), record
