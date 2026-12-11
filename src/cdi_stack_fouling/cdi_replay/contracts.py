"""Contracts for CDI 5-mode parity verification, rollback replay, and memory bench."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from cdi_stack_fouling.flux_audit.contracts import ParityAuditReport


@dataclass(frozen=True, slots=True)
class FiveModeParityReport:
    """Verification outcome across single-cell, micro-batch, full, shuffled, and sharded runs."""

    all_modes_exact: bool
    max_abs_grad_diff: float
    max_loss_diff: float
    bypassed_invariant: bool
    shift_offset_invariant: bool
    canonical_digest: str
    mode_reports: tuple[ParityAuditReport, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_modes_exact": self.all_modes_exact,
            "max_abs_grad_diff": self.max_abs_grad_diff,
            "max_loss_diff": self.max_loss_diff,
            "bypassed_invariant": self.bypassed_invariant,
            "shift_offset_invariant": self.shift_offset_invariant,
            "canonical_digest": self.canonical_digest,
            "mode_reports": [rep.to_dict() for rep in self.mode_reports],
        }


@dataclass(frozen=True, slots=True)
class RollbackReplayReport:
    """Outcome of concurrent optimistic-lock, idempotency, retraction, and rollback replay."""

    optimistic_lock_blocked: bool
    idempotent_replay_verified: bool
    payload_conflict_blocked: bool
    retraction_isolated: bool
    rollback_clean_after_recommit: bool
    active_version_after_replay: str
    active_quarantined_after_replay: int
    healthy_batches_retained_after_retraction: bool
    retracted_token_replay_denied: bool
    retracted_version_restore_denied: bool
    retraction_matches_skip_bad_batch_full_stack: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MemoryBenchReport:
    """Streaming O(N) linear time and bounded working-set memory benchmark summary."""

    items: int
    batches: int
    items_per_batch: int
    elapsed_ms: float
    throughput_items_per_sec: float
    peak_memory_kib: float
    first_half_peak_kib: float
    second_half_peak_kib: float
    peak_growth_ratio: float
    bounded_memory_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RetractionMemoryBenchReport:
    """Bounded-memory benchmark for repeated retractions over a doubling history."""

    total_commits: int
    first_phase_retractions: int
    second_phase_retractions: int
    first_phase_peak_kib: float
    second_phase_peak_kib: float
    peak_growth_ratio: float
    bounded_memory_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class FaultReplaySummary:
    """Combined 5-mode numerical parity and concurrent ledger rollback replay report."""

    parity: FiveModeParityReport
    rollback: RollbackReplayReport
    retraction_memory: RetractionMemoryBenchReport
    overall_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "parity": self.parity.to_dict(),
            "rollback": self.rollback.to_dict(),
            "retraction_memory": self.retraction_memory.to_dict(),
            "overall_passed": self.overall_passed,
        }
