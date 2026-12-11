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
from cdi_stack_fouling.stack_ledger.contracts import (
    CommitConflictError,
    OptimisticLockError,
    RetractedCommitError,
    RetractedVersionError,
)
from cdi_stack_fouling.stack_ledger.service import StackLedgerStore

from .contracts import (
    FaultReplaySummary,
    FiveModeParityReport,
    MemoryBenchReport,
    RetractionMemoryBenchReport,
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
            batch_c = self._intake.generate_synthetic_stack("STACK-RB-C", cell_count=16, base_ts=1733720000)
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

            # Healthy batch B (signed), then a late faulted batch that must be retracted,
            # followed by another healthy batch C that already landed before retraction.
            out_b = acc.run_and_commit_cycle(
                batch_b, commit_token="replay-commit-b-healthy",
                expected_revision=out_a.committed_version.revision,
            )
            acc.run_and_commit_cycle(
                batch_b_faulted, commit_token="replay-commit-b-late",
                expected_revision=out_b.committed_version.revision,
            )
            out_c = acc.run_and_commit_cycle(
                batch_c, commit_token="replay-commit-c-healthy",
                expected_revision=out_b.committed_version.revision + 1,
            )

            pre_active_chks = ledger.list_checkpoints(include_retracted=False)
            restored, rec = acc.retract_and_rebuild("replay-commit-b-late")
            post_active_chks = ledger.list_checkpoints(include_retracted=False)
            post_active_q = ledger.list_quarantined_cells(active_only=True)
            retraction_isolated = (
                rec.status == "retracted"
                and rec.resulting_version_id != restored.version_id
                and any(
                    v.version_id == str(rec.resulting_version_id) and v.status == "retracted"
                    for v in ledger.list_versions()
                )
                and len(post_active_q) == 0
            )

            # Requirement: healthy batches already signed must stay on the books after retraction.
            healthy_retained = (
                {chk.commit_token for chk in post_active_chks}
                == {chk.commit_token for chk in pre_active_chks if chk.commit_token != "replay-commit-b-late"}
                and len(post_active_chks) == len(pre_active_chks) - 1
            )

            # Requirement: replaying the retracted token must never yield a valid receipt.
            retracted_token_denied = False
            try:
                ledger.commit_model_update(
                    commit_token="replay-commit-b-late", expected_revision=restored.revision,
                    base_version_id=restored.version_id, stack_ids=["STACK-RB-B"],
                    weights=restored.weights, bias=restored.bias, scale_anchors=restored.scale_anchors,
                    weighted_loss=2.4, grad_l2_norm=1.9, effective_weight_sum=9.0,
                    active_cell_count=9, payload_digest="digest-late",
                    clipped_weight_grads=(0.0,) * len(restored.weights), clipped_bias_grad=0.0,
                    learning_rate=self._config.learning_rate,
                    weight_decay=self._config.adsorption_weight_decay,
                )
            except RetractedCommitError:
                retracted_token_denied = True

            # Requirement: versions containing the voided batch remain queryable but cannot go live.
            voided_vid = rec.resulting_version_id
            historical_queryable = any(v.version_id == voided_vid for v in ledger.list_versions())
            retracted_version_denied = historical_queryable
            if historical_queryable:
                try:
                    ledger.rollback_to_version(voided_vid)
                    retracted_version_denied = False
                except RetractedVersionError:
                    retracted_version_denied = True

            # Requirement: rebuilt online state must equal a full-stack run that skipped the bad batch.
            reference_ledger = StackLedgerStore(":memory:")
            try:
                ref_acc, _ = self._build_stack_pipeline(reference_ledger)
                ref_a = ref_acc.run_and_commit_cycle(batch_a, commit_token="ref-a")
                ref_b = ref_acc.run_and_commit_cycle(batch_b, commit_token="ref-b")
                ref_c = ref_acc.run_and_commit_cycle(batch_c, commit_token="ref-c")
            finally:
                reference_ledger.close()
            rebuilt_versions = ledger.list_versions()
            rebuilt_tip = ledger.get_active_version()
            # B is the bad batch's base version: it predates the voided step and must remain
            # on the live lineage with its original weights untouched.
            rebuilt_b = ledger.get_version(out_b.committed_version.version_id)
            skip_bad_batch_matches = (
                rebuilt_tip.weights == ref_c.committed_version.weights
                and rebuilt_tip.bias == ref_c.committed_version.bias
                and rebuilt_tip.parent_version_id is not None
                and rebuilt_b.status == "active"
                and rebuilt_b.weights == out_b.committed_version.weights
                and rebuilt_b.bias == out_b.committed_version.bias
                # Genesis + three healthy steps (A, B, C) remain on the rebuilt lineage.
                and len([v for v in rebuilt_versions if v.status == "active"]) == 4
                and len(post_active_chks) == 3
                and ref_b.committed_version.weights == out_b.committed_version.weights
                and ref_a.committed_version.weights == out_a.committed_version.weights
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
                healthy_batches_retained_after_retraction=healthy_retained,
                retracted_token_replay_denied=retracted_token_denied,
                retracted_version_restore_denied=retracted_version_denied,
                retraction_matches_skip_bad_batch_full_stack=skip_bad_batch_matches,
            )
        finally:
            ledger.close()

    def run_retraction_memory_bench(
        self, first_phase_commits: int = 24, second_phase_extra_commits: int = 24,
        retractions_per_phase: int = 8,
    ) -> RetractionMemoryBenchReport:
        """Stream repeated retractions over a doubling history with a paged, bounded working set.

        Peak traced memory in the second phase (twice the accumulated history) must stay within
        1.5x of the first phase, i.e. retraction cost must not scale with accumulated history.
        """
        if first_phase_commits <= 0 or second_phase_extra_commits <= 0 or retractions_per_phase <= 0:
            raise ValueError("commit and retraction counts must be positive")
        ledger = StackLedgerStore(":memory:")
        try:
            acc, _ = self._build_stack_pipeline(ledger)
            datasets = [
                self._intake.generate_synthetic_stack(
                    f"STACK-MEM-{idx:03d}", cell_count=8, base_ts=1733800000 + idx * 100, bypass_every=9
                )
                for idx in range(first_phase_commits + second_phase_extra_commits)
            ]
            tokens: list[str] = []

            def commit_next(idx: int) -> None:
                token = f"mem-commit-{idx:03d}"
                acc.run_and_commit_cycle(datasets[idx], commit_token=token)
                tokens.append(token)

            tracemalloc.start()
            try:
                for idx in range(first_phase_commits):
                    commit_next(idx)
                first_peak = 0
                # Retract early (already-superseded) batches so each rebuild replays a long
                # healthy successor chain over the accumulated history.
                for k in range(retractions_per_phase):
                    acc.retract_and_rebuild(tokens[k * 2])
                    _, peak = tracemalloc.get_traced_memory()
                    first_peak = max(first_peak, peak)

                tracemalloc.reset_peak()
                for idx in range(first_phase_commits, first_phase_commits + second_phase_extra_commits):
                    commit_next(idx)
                second_peak = 0
                start = first_phase_commits
                for k in range(retractions_per_phase):
                    acc.retract_and_rebuild(tokens[start + k * 2])
                    _, peak = tracemalloc.get_traced_memory()
                    second_peak = max(second_peak, peak)
            finally:
                tracemalloc.stop()

            first_kib = max(first_peak / 1024.0, 1.0)
            second_kib = max(second_peak / 1024.0, 1.0)
            growth = second_kib / first_kib
            return RetractionMemoryBenchReport(
                total_commits=first_phase_commits + second_phase_extra_commits,
                first_phase_retractions=retractions_per_phase,
                second_phase_retractions=retractions_per_phase,
                first_phase_peak_kib=round(first_kib, 2),
                second_phase_peak_kib=round(second_kib, 2),
                peak_growth_ratio=round(growth, 4),
                bounded_memory_ok=growth <= 1.5,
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
        retraction_memory = self.run_retraction_memory_bench()
        passed = (
            parity.all_modes_exact and parity.bypassed_invariant and parity.shift_offset_invariant
            and rollback.optimistic_lock_blocked and rollback.idempotent_replay_verified
            and rollback.payload_conflict_blocked and rollback.retraction_isolated
            and rollback.rollback_clean_after_recommit
            and rollback.healthy_batches_retained_after_retraction
            and rollback.retracted_token_replay_denied
            and rollback.retracted_version_restore_denied
            and rollback.retraction_matches_skip_bad_batch_full_stack
            and retraction_memory.bounded_memory_ok
        )
        return FaultReplaySummary(
            parity=parity, rollback=rollback, retraction_memory=retraction_memory, overall_passed=passed
        )
