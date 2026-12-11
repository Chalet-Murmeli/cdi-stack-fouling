"""Replay verification for 5-mode numerical parity, rollback isolation, and memory bounds."""

from __future__ import annotations

import dataclasses
import random
import time
import tracemalloc
from typing import Sequence

from cdi_stack_fouling.brine_scale.service import BrineScaleService
from cdi_stack_fouling.cell_intake.contracts import CellPairSample
from cdi_stack_fouling.cell_intake.service import CellIntakeService
from cdi_stack_fouling.electrode_agg.contracts import ReductionMode
from cdi_stack_fouling.electrode_agg.service import ElectrodeAggregator
from cdi_stack_fouling.flux_audit.service import FluxAuditService
from cdi_stack_fouling.foul_accum.contracts import FoulAccumConfig
from cdi_stack_fouling.foul_accum.service import FoulingAccumulator
from cdi_stack_fouling.polar_gate.service import PolarGateService
from cdi_stack_fouling.stack_ledger.contracts import CommitConflictError, OptimisticLockError
from cdi_stack_fouling.stack_ledger.service import StackLedgerStore

from .contracts import (
    FaultReplaySummary,
    FiveModeParityReport,
    MemoryBenchReport,
    RollbackReplayReport,
)


class CdiReplayVerifier:
    """Runs deterministic parity checks, concurrent ledger fault replays, and memory benches."""

    def __init__(self, config: FoulAccumConfig | None = None) -> None:
        self._config = config or FoulAccumConfig()
        self._intake = CellIntakeService()

    def _build_stack_pipeline(self, ledger: StackLedgerStore) -> tuple[FoulingAccumulator, FluxAuditService]:
        acc = FoulingAccumulator(
            ledger=ledger, intake=self._intake, scaler=BrineScaleService(ledger),
            gate=PolarGateService(), aggregator=ElectrodeAggregator(), config=self._config,
        )
        return acc, FluxAuditService(ledger)

    def verify_five_mode_parity(
        self, samples: Sequence[CellPairSample] | None = None, seed: int = 20261110
    ) -> FiveModeParityReport:
        """Verify bit-stable gradient parity across 5 modes, bypass masking, and large offsets."""
        ledger = StackLedgerStore(":memory:")
        try:
            acc, audit = self._build_stack_pipeline(ledger)
            dataset = (
                list(samples)
                if samples is not None
                else self._intake.generate_synthetic_stack("STACK-PARITY-01", cell_count=32, bypass_every=7)
            )
            shuffled = list(dataset)
            random.Random(seed).shuffle(shuffled)
            ref_state, _ = acc.accumulate_cycle(dataset, mode=ReductionMode.FULL_STACK)

            mode_runs = (
                (ReductionMode.SINGLE_CELL, dataset),
                (ReductionMode.MICRO_BATCH, dataset),
                (ReductionMode.SHUFFLED_ARRIVAL, shuffled),
                (ReductionMode.CELL_SHARDED, shuffled),
            )
            reports = [
                audit.compare_gradients(
                    ref_state.gradient,
                    acc.accumulate_cycle(data, mode=mode, micro_batch_size=5, num_shards=4)[0].gradient,
                )
                for mode, data in mode_runs
            ]

            padded = list(dataset) + [self._intake.make_padding_sample("STACK-PARITY-01", i, 1733700000) for i in range(1, 7)]
            pad_rep = audit.compare_gradients(
                ref_state.gradient,
                acc.accumulate_cycle(padded, mode=ReductionMode.MICRO_BATCH, micro_batch_size=5)[0].gradient,
            )

            shifted = [
                dataclasses.replace(
                    s, feed_tds_ppm=s.feed_tds_ppm + 1_000_000_000.0, rinse_cycle_count=s.rinse_cycle_count + 100_000_000.0
                )
                for s in dataset
            ]
            shift_rep = audit.compare_gradients(
                ref_state.gradient,
                acc.accumulate_cycle(shifted, mode=ReductionMode.MICRO_BATCH, micro_batch_size=5)[0].gradient,
            )

            return FiveModeParityReport(
                all_modes_exact=all(r.within_tolerance for r in reports),
                max_abs_grad_diff=max((r.max_abs_grad_diff for r in reports), default=0.0),
                max_loss_diff=max((r.loss_abs_diff for r in reports), default=0.0),
                bypassed_invariant=pad_rep.within_tolerance,
                shift_offset_invariant=shift_rep.within_tolerance,
                canonical_digest=ref_state.gradient.canonical_digest,
                mode_reports=tuple(reports),
            )
        finally:
            ledger.close()

    def replay_concurrent_rollback(self) -> RollbackReplayReport:
        """Verify optimistic lock, idempotency, conflict guard, retraction, and clean rollback."""
        ledger = StackLedgerStore(":memory:")
        try:
            acc, _ = self._build_stack_pipeline(ledger)
            genesis = ledger.get_active_version()
            batch_a = self._intake.generate_synthetic_stack("STACK-RB-A", cell_count=16)
            batch_b = self._intake.generate_synthetic_stack("STACK-RB-B", cell_count=16, base_ts=1733710000)
            batch_b_faulted = list(batch_b)
            batch_b_faulted[3] = dataclasses.replace(batch_b_faulted[3], polar_drop_kpa=145.0)

            out_a = acc.run_and_commit_cycle(batch_a, commit_token="replay-commit-a", expected_revision=genesis.revision)

            optimistic_blocked = False
            try:
                acc.run_and_commit_cycle(batch_b, commit_token="replay-stale-b", expected_revision=genesis.revision)
            except OptimisticLockError:
                optimistic_blocked = True

            rep_a = acc.run_and_commit_cycle(batch_a, commit_token="replay-commit-a", expected_revision=genesis.revision)
            idempotent_ok = rep_a.was_idempotent_replay and rep_a.committed_version.version_id == out_a.committed_version.version_id

            conflict_blocked = False
            try:
                acc.run_and_commit_cycle(batch_b, commit_token="replay-commit-a", expected_revision=out_a.committed_version.revision)
            except CommitConflictError:
                conflict_blocked = True

            acc.run_and_commit_cycle(batch_b_faulted, commit_token="replay-commit-b-late", expected_revision=out_a.committed_version.revision)
            restored, rec = ledger.retract_commit("replay-commit-b-late")
            retraction_isolated = (
                rec.status == "retracted"
                and restored.version_id == out_a.committed_version.version_id
                and len(ledger.list_quarantined_cells(active_only=True)) == 0
            )

            ledger.rollback_to_version(genesis.version_id)
            clean_out = acc.run_and_commit_cycle(batch_a, commit_token="replay-commit-clean-post-rb", expected_revision=genesis.revision)
            active_chks = ledger.list_checkpoints(include_retracted=False)
            active_q = ledger.list_quarantined_cells(active_only=True)
            rollback_clean = (
                clean_out.committed_version.parent_version_id == genesis.version_id
                and clean_out.committed_version.weights == out_a.committed_version.weights
                and len(active_chks) == 1
                and len(active_q) == 0
            )
            return RollbackReplayReport(
                optimistic_lock_blocked=optimistic_blocked, idempotent_replay_verified=idempotent_ok,
                payload_conflict_blocked=conflict_blocked, retraction_isolated=retraction_isolated,
                rollback_clean_after_recommit=rollback_clean,
                active_version_after_replay=clean_out.committed_version.version_id,
                active_quarantined_after_replay=len(active_q),
            )
        finally:
            ledger.close()

    def run_memory_bench(self, items: int = 600, batches: int = 30) -> MemoryBenchReport:
        """Stream CDI micro-batches under tracemalloc to verify O(N) bounded working memory."""
        if items <= 0 or batches <= 0:
            raise ValueError("items and batches must be positive")
        per_batch = max(1, items // batches)
        actual_items = per_batch * batches
        ledger = StackLedgerStore(":memory:")
        scaler, gate, agg = BrineScaleService(ledger), PolarGateService(), ElectrodeAggregator()
        base_ver = ledger.get_active_version()

        tracemalloc.start()
        try:
            start_ns = time.perf_counter_ns()
            midpoint = max(1, batches // 2)
            first_peak, second_peak, overall_peak = 0, 0, 0
            for idx in range(batches):
                if idx == midpoint:
                    tracemalloc.reset_peak()
                batch = self._intake.generate_synthetic_stack(
                    f"STACK-BENCH-{idx % 4:02d}", cell_count=per_batch, base_ts=1733700000 + idx * 1000, bypass_every=9
                )
                _, scaled = scaler.fit_transform(batch, model_version_id=base_ver.version_id)
                gate_res = gate.evaluate_batch(scaled)
                agg.reduce_all(gate_res.verdicts, base_ver.weights, base_ver.bias, mode=ReductionMode.MICRO_BATCH)
                _, peak = tracemalloc.get_traced_memory()
                overall_peak = max(overall_peak, peak)
                if idx < midpoint:
                    first_peak = max(first_peak, peak)
                else:
                    second_peak = max(second_peak, peak)

            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            first_kib = max(first_peak / 1024.0, 1.0)
            second_kib = second_peak / 1024.0
            growth = second_kib / first_kib
            return MemoryBenchReport(
                items=actual_items, batches=batches, items_per_batch=per_batch,
                elapsed_ms=round(elapsed_ms, 3),
                throughput_items_per_sec=round(actual_items / max(elapsed_ms / 1000.0, 1e-6), 1),
                peak_memory_kib=round(overall_peak / 1024.0, 2),
                first_half_peak_kib=round(first_peak / 1024.0, 2),
                second_half_peak_kib=round(second_kib, 2),
                peak_growth_ratio=round(growth, 4),
                bounded_memory_ok=growth <= 2.2,
            )
        finally:
            tracemalloc.stop()
            ledger.close()

    def run_fault_replay(self) -> FaultReplaySummary:
        """Execute combined 5-mode numerical parity and concurrent rollback fault replay."""
        parity = self.verify_five_mode_parity()
        rollback = self.replay_concurrent_rollback()
        passed = (
            parity.all_modes_exact and parity.bypassed_invariant and parity.shift_offset_invariant
            and rollback.optimistic_lock_blocked and rollback.idempotent_replay_verified
            and rollback.payload_conflict_blocked and rollback.retraction_isolated
            and rollback.rollback_clean_after_recommit
        )
        return FaultReplaySummary(parity=parity, rollback=rollback, overall_passed=passed)
