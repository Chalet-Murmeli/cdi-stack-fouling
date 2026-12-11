"""Micro-batch fouling gradient accumulation, norm clipping, and ledger commit service."""

from __future__ import annotations

import hashlib
import math
import time
from typing import Sequence

from cdi_stack_fouling.brine_scale.service import BrineScaleService
from cdi_stack_fouling.cell_intake.contracts import CellPairSample, IntakeSlicePolicy
from cdi_stack_fouling.cell_intake.service import CellIntakeService
from cdi_stack_fouling.electrode_agg.contracts import ReductionMode, ShardPartialSum
from cdi_stack_fouling.electrode_agg.service import ElectrodeAggregator
from cdi_stack_fouling.polar_gate.contracts import CellGateVerdict
from cdi_stack_fouling.polar_gate.service import PolarGateService
from cdi_stack_fouling.stack_ledger.contracts import PolarModelVersion, QuarantinedCellRecord
from cdi_stack_fouling.stack_ledger.service import StackLedgerStore

from .contracts import (
    AccumulationState,
    FoulAccumConfig,
    ParameterUpdateResult,
    StackStepOutcome,
)


class FoulingAccumulator:
    """Orchestrates deterministic micro-batch gradient accumulation and versioned updates."""

    def __init__(
        self, ledger: StackLedgerStore, intake: CellIntakeService | None = None,
        scaler: BrineScaleService | None = None, gate: PolarGateService | None = None,
        aggregator: ElectrodeAggregator | None = None, config: FoulAccumConfig | None = None,
    ) -> None:
        self._ledger = ledger
        self._intake = intake or CellIntakeService()
        self._scaler = scaler or BrineScaleService(ledger)
        self._gate = gate or PolarGateService()
        self._aggregator = aggregator or ElectrodeAggregator()
        self._config = config or FoulAccumConfig()

    def compute_payload_digest(self, samples: Sequence[CellPairSample]) -> str:
        """Compute order-invariant payload digest over canonical active and masked cells."""
        hasher = hashlib.sha256()
        for s in sorted(samples, key=lambda item: item.canonical_key()):
            hasher.update(
                f"{s.stack_id},{s.cell_pair_no},{s.cycle_ts},{s.feed_tds_ppm:.12g},{s.cell_voltage_v:.12g},"
                f"{s.current_density_ma_cm2:.12g},{s.flow_rate_lpm:.12g},{s.rinse_cycle_count:.12g},"
                f"{s.inlet_temp_c:.12g},{s.polar_drop_kpa:.12g},{s.cell_weight:.12g},{int(s.is_bypassed_cell)};".encode("utf-8")
            )
        return hasher.hexdigest()[:32]

    def apply_gradient_update(
        self, base_version: PolarModelVersion, weight_grads: Sequence[float], bias_grad: float
    ) -> ParameterUpdateResult:
        """Apply deterministic L2 gradient clipping and adsorption-decay parameter update."""
        cfg = self._config
        if cfg.learning_rate <= 0.0 or cfg.max_grad_norm <= 0.0:
            raise ValueError("learning_rate and max_grad_norm must be positive")
        pre_norm = math.sqrt(sum(g * g for g in weight_grads) + bias_grad * bias_grad)
        clip_scale = cfg.max_grad_norm / pre_norm if pre_norm > cfg.max_grad_norm and pre_norm > 0.0 else 1.0
        clipped_w = tuple(g * clip_scale for g in weight_grads)
        clipped_b = bias_grad * clip_scale
        post_norm = math.sqrt(sum(g * g for g in clipped_w) + clipped_b * clipped_b)
        decay = 1.0 - cfg.learning_rate * cfg.adsorption_weight_decay
        new_weights = tuple(bw * decay - cfg.learning_rate * gw for bw, gw in zip(base_version.weights, clipped_w))
        new_bias = base_version.bias - cfg.learning_rate * clipped_b
        return ParameterUpdateResult(
            pre_clip_norm=pre_norm, post_clip_norm=post_norm, clip_scale=clip_scale,
            clipped_weight_grads=clipped_w, clipped_bias_grad=clipped_b,
            new_weights=new_weights, new_bias=new_bias,
        )

    def _slice_for_mode(
        self, samples: Sequence[CellPairSample], mode: ReductionMode,
        batch_sz: int, shard_cnt: int, min_ts: int | None, max_ts: int | None,
    ):
        if mode == ReductionMode.CELL_SHARDED:
            return self._intake.shard_by_cell_modulo(samples, num_shards=shard_cnt, min_cycle_ts=min_ts, max_cycle_ts=max_ts)
        size_map = {
            ReductionMode.SINGLE_CELL: (1, True),
            ReductionMode.FULL_STACK: (max(len(samples), 1), True),
            ReductionMode.SHUFFLED_ARRIVAL: (batch_sz, False),
            ReductionMode.MICRO_BATCH: (batch_sz, True),
        }
        mb_size, do_sort = size_map[mode]
        return self._intake.ingest_and_slice(
            samples,
            IntakeSlicePolicy(micro_batch_size=mb_size, min_cycle_ts=min_ts, max_cycle_ts=max_ts, canonical_sort=do_sort),
        ).slices

    def accumulate_cycle(
        self, samples: Sequence[CellPairSample], *, mode: ReductionMode = ReductionMode.MICRO_BATCH,
        micro_batch_size: int | None = None, num_shards: int | None = None,
        min_cycle_ts: int | None = None, max_cycle_ts: int | None = None, base_version_id: str | None = None,
    ) -> tuple[AccumulationState, list[CellGateVerdict]]:
        """Accumulate fouling gradients over cell micro-batches or shards with exact parity."""
        base_ver = self._ledger.get_version(base_version_id) if base_version_id else self._ledger.get_active_version()
        slices = self._slice_for_mode(
            samples, mode, micro_batch_size or self._config.micro_batch_size,
            num_shards or self._config.num_shards, min_cycle_ts, max_cycle_ts,
        )
        retained = [item for sl in slices for item in sl.samples]
        stats = self._scaler.fit_stats(retained, model_version_id=base_ver.version_id)
        all_scaled = self._scaler.transform_samples(retained, stats)
        polar_baseline = self._gate.compute_polar_baseline(all_scaled)

        partials: list[ShardPartialSum] = []
        all_verdicts: list[CellGateVerdict] = []
        for sl in slices:
            gate_res = self._gate.evaluate_batch(self._scaler.transform_samples(sl.samples, stats), baseline_override=polar_baseline)
            all_verdicts.extend(gate_res.verdicts)
            partials.append(
                self._aggregator.reduce_verdict_shard(
                    gate_res.verdicts, base_ver.weights, base_ver.bias, shard_id=sl.shard_id, mode=mode
                )
            )
        merged_grad = self._aggregator.merge_partials(partials, mode=mode)
        full_gate = self._gate.evaluate_batch(all_scaled, baseline_override=polar_baseline)
        state = AccumulationState(
            base_version_id=base_ver.version_id, base_revision=base_ver.revision, mode=mode,
            scale_stats=stats, gradient=merged_grad, arbitrations=full_gate.arbitrations,
            payload_digest=self.compute_payload_digest(retained),
        )
        return state, all_verdicts

    def replay_step_for_retraction(
        self, base_version_id: str, sample_payloads: list[dict], mode: str,
        micro_batch_size: int | None, min_cycle_ts: int | None, max_cycle_ts: int | None,
    ):
        """Recompute one healthy batch against a rebuilt base version without persisting.

        Used by the ledger's lineage rebuild after retraction so that gradients are derived
        from the post-retraction base weights, yielding bit-identical results to a full-stack
        run that skipped the bad batch.
        """
        base_ver = self._ledger.get_version(base_version_id)
        samples = self._intake.parse_samples(sample_payloads)
        state, _ = self.accumulate_cycle(
            samples, mode=ReductionMode(mode), micro_batch_size=micro_batch_size,
            min_cycle_ts=min_cycle_ts, max_cycle_ts=max_cycle_ts, base_version_id=base_version_id,
        )
        update = self.apply_gradient_update(
            base_ver, state.gradient.weight_grads, state.gradient.bias_grad
        )
        return (
            update.new_weights,
            update.new_bias,
            state.scale_stats.feature_anchors,
            state.gradient.weighted_loss,
            update.post_clip_norm,
            state.gradient.effective_weight_sum,
            state.gradient.contributing_cell_count,
        )

    def retract_and_rebuild(self, commit_token: str):
        """Retract a voided batch and replay every healthy successor batch in place."""
        return self._ledger.retract_commit(
            commit_token, replay_step=self.replay_step_for_retraction
        )

    def run_and_commit_cycle(
        self, samples: Sequence[CellPairSample], *, commit_token: str,
        expected_revision: int | None = None, mode: ReductionMode = ReductionMode.MICRO_BATCH,
        micro_batch_size: int | None = None, min_cycle_ts: int | None = None, max_cycle_ts: int | None = None,
    ) -> StackStepOutcome:
        """Accumulate gradients, apply update, and atomically commit to stack_ledger."""
        active_ver = self._ledger.get_active_version()
        target_rev = active_ver.revision if expected_revision is None else expected_revision
        state, verdicts = self.accumulate_cycle(
            samples, mode=mode, micro_batch_size=micro_batch_size,
            min_cycle_ts=min_cycle_ts, max_cycle_ts=max_cycle_ts, base_version_id=active_ver.version_id,
        )
        update = self.apply_gradient_update(active_ver, state.gradient.weight_grads, state.gradient.bias_grad)
        now_ts = int(time.time())
        q_records = [
            QuarantinedCellRecord(
                version_id=active_ver.version_id, commit_token=commit_token,
                stack_id=v.scaled_vector.sample.stack_id, cell_pair_no=v.scaled_vector.sample.cell_pair_no,
                reason_code=v.reason_code, severity_score=v.severity_score,
                polar_drop_kpa=v.scaled_vector.sample.polar_drop_kpa if math.isfinite(v.scaled_vector.sample.polar_drop_kpa) else -999.0,
                status="active", recorded_at=now_ts,
            )
            for v in verdicts if v.status in {"quarantined", "sentinel_quarantined"}
        ]
        committed_ver, checkpoint, is_replay = self._ledger.commit_model_update(
            commit_token=commit_token, expected_revision=target_rev, base_version_id=active_ver.version_id,
            stack_ids=sorted({v.scaled_vector.sample.stack_id for v in verdicts}),
            weights=update.new_weights, bias=update.new_bias, scale_anchors=state.scale_stats.feature_anchors,
            weighted_loss=state.gradient.weighted_loss, grad_l2_norm=update.post_clip_norm,
            effective_weight_sum=state.gradient.effective_weight_sum,
            active_cell_count=state.gradient.contributing_cell_count, payload_digest=state.payload_digest,
            quarantined_cells=q_records, now_ts=now_ts,
            clipped_weight_grads=update.clipped_weight_grads, clipped_bias_grad=update.clipped_bias_grad,
            learning_rate=self._config.learning_rate, weight_decay=self._config.adsorption_weight_decay,
            training_samples=[s.to_dict() for s in samples], mode=mode.value,
            micro_batch_size=micro_batch_size, min_cycle_ts=min_cycle_ts, max_cycle_ts=max_cycle_ts,
        )
        return StackStepOutcome(
            state=state, update=update, committed_version=committed_ver,
            checkpoint=checkpoint, was_idempotent_replay=is_replay, quarantined_count=len(q_records),
        )
