"""Service implementation for CDI cell-pair intake, masking, and micro-batch slicing."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

from .contracts import CellPairSample, IntakeReport, IntakeSlicePolicy, MicroBatchSlice


class CellIntakeService:
    """Normalizes CDI stack telemetry, tags bypassed slots, and slices micro-batches."""

    def parse_sample(self, payload: Mapping[str, Any]) -> CellPairSample:
        """Parse and validate a raw mapping into a CellPairSample."""
        stack_id = str(payload.get("stack_id", "")).strip()
        if not stack_id:
            raise ValueError("stack_id must be a non-empty string")
        cell_pair_no = int(payload["cell_pair_no"])
        if cell_pair_no < 0:
            raise ValueError("cell_pair_no must be non-negative")
        return CellPairSample(
            stack_id=stack_id, cell_pair_no=cell_pair_no,
            feed_tds_ppm=float(payload["feed_tds_ppm"]), cell_voltage_v=float(payload["cell_voltage_v"]),
            current_density_ma_cm2=float(payload["current_density_ma_cm2"]), flow_rate_lpm=float(payload["flow_rate_lpm"]),
            rinse_cycle_count=float(payload["rinse_cycle_count"]), inlet_temp_c=float(payload["inlet_temp_c"]),
            polar_drop_kpa=float(payload["polar_drop_kpa"]), cell_weight=float(payload.get("cell_weight", 1.0)),
            is_bypassed_cell=bool(payload.get("is_bypassed_cell", False)), cycle_ts=int(payload.get("cycle_ts", 0)),
        )

    def parse_samples(self, payloads: Iterable[Mapping[str, Any]]) -> list[CellPairSample]:
        return [self.parse_sample(item) for item in payloads]

    def is_cell_active(self, sample: CellPairSample) -> bool:
        """Return True iff the cell slot is hydraulically active with finite positive weight."""
        return not sample.is_bypassed_cell and math.isfinite(sample.cell_weight) and sample.cell_weight > 0.0

    def make_padding_sample(self, stack_id: str, slot_index: int, cycle_ts: int) -> CellPairSample:
        """Create an explicitly bypassed zero-weight padding slot."""
        return CellPairSample(
            stack_id=stack_id, cell_pair_no=0, feed_tds_ppm=0.0, cell_voltage_v=0.0,
            current_density_ma_cm2=0.0, flow_rate_lpm=0.0, rinse_cycle_count=0.0,
            inlet_temp_c=0.0, polar_drop_kpa=0.0, cell_weight=0.0,
            is_bypassed_cell=True, cycle_ts=cycle_ts - slot_index,
        )

    def filter_cycle_window(
        self, samples: Sequence[CellPairSample], min_cycle_ts: int | None = None, max_cycle_ts: int | None = None
    ) -> tuple[list[CellPairSample], int]:
        """Filter samples by inclusive [min_cycle_ts, max_cycle_ts] cutoff window."""
        if min_cycle_ts is not None and max_cycle_ts is not None and min_cycle_ts > max_cycle_ts:
            raise ValueError("min_cycle_ts cannot exceed max_cycle_ts")
        kept: list[CellPairSample] = []
        dropped = 0
        for s in samples:
            if (min_cycle_ts is not None and s.cycle_ts < min_cycle_ts) or (max_cycle_ts is not None and s.cycle_ts > max_cycle_ts):
                dropped += 1
            else:
                kept.append(s)
        return kept, dropped

    def ingest_and_slice(
        self, samples: Sequence[CellPairSample], policy: IntakeSlicePolicy | None = None
    ) -> IntakeReport:
        """Apply cycle cutoff filtering, active masking, and micro-batch slicing."""
        cfg = policy or IntakeSlicePolicy()
        if cfg.micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")

        if cfg.drop_out_of_window:
            retained, window_filtered = self.filter_cycle_window(samples, cfg.min_cycle_ts, cfg.max_cycle_ts)
        else:
            retained, window_filtered = list(samples), 0

        if cfg.canonical_sort:
            retained.sort(key=lambda item: item.canonical_key())

        if cfg.pad_to_batch_multiple and retained:
            rem = len(retained) % cfg.micro_batch_size
            if rem != 0:
                anchor = retained[-1]
                for pad_idx in range(1, cfg.micro_batch_size - rem + 1):
                    retained.append(self.make_padding_sample(anchor.stack_id, pad_idx, anchor.cycle_ts))

        slices: list[MicroBatchSlice] = []
        active_total, masked_total = 0, 0
        stack_set: set[str] = set()
        for offset in range(0, len(retained), cfg.micro_batch_size):
            chunk = tuple(retained[offset : offset + cfg.micro_batch_size])
            mask = tuple(self.is_cell_active(item) for item in chunk)
            active_in_chunk = sum(1 for flag in mask if flag)
            active_total += active_in_chunk
            masked_total += len(chunk) - active_in_chunk
            for item, flag in zip(chunk, mask):
                if flag:
                    stack_set.add(item.stack_id)
            slices.append(MicroBatchSlice(len(slices), f"batch-{len(slices):04d}", chunk, mask))

        return IntakeReport(
            total_received=len(samples), retained_count=len(retained), active_count=active_total,
            bypassed_or_padded_count=masked_total, window_filtered_count=window_filtered,
            batch_count=len(slices), slices=tuple(slices), stack_ids=tuple(sorted(stack_set)),
        )

    def shard_by_cell_modulo(
        self, samples: Sequence[CellPairSample], num_shards: int,
        min_cycle_ts: int | None = None, max_cycle_ts: int | None = None,
    ) -> tuple[MicroBatchSlice, ...]:
        """Partition cell samples deterministically across shards by cell_pair_no modulo."""
        if num_shards <= 0:
            raise ValueError("num_shards must be positive")
        filtered, _ = self.filter_cycle_window(samples, min_cycle_ts, max_cycle_ts)
        buckets: list[list[CellPairSample]] = [[] for _ in range(num_shards)]
        for s in filtered:
            buckets[s.cell_pair_no % num_shards].append(s)
        return tuple(
            MicroBatchSlice(idx, f"cell-shard-{idx:02d}", tuple(b), tuple(self.is_cell_active(x) for x in b))
            for idx, b in enumerate(buckets) if b
        )

    def generate_synthetic_stack(
        self, stack_id: str, cell_count: int = 24, base_ts: int = 1733700000,
        bypass_every: int = 0, tds_offset: float = 0.0, rinse_offset: float = 0.0,
    ) -> list[CellPairSample]:
        """Generate deterministic CDI stack telemetry for local demos and replay checks."""
        if cell_count <= 0:
            raise ValueError("cell_count must be positive")
        samples: list[CellPairSample] = []
        for idx in range(1, cell_count + 1):
            phase = (idx * 37) % 19
            feed_tds = 1800.0 + tds_offset + 95.0 * (idx % 7) + 12.5 * phase
            voltage = 1.05 + 0.025 * (idx % 6)
            current = 1.40 + 0.11 * (idx % 5) + 0.015 * (phase % 4)
            flow = 2.60 - 0.06 * (idx % 5)
            rinse = 120.0 + rinse_offset + 8.0 * idx
            temp = 21.5 + 0.4 * (idx % 8)
            polar_drop = (
                18.2 + 0.0042 * (feed_tds - tds_offset - 1800.0) + 6.4 * (voltage - 1.0)
                + 3.1 * (current - 1.4) - 2.2 * (flow - 2.4)
                + 0.032 * (rinse - rinse_offset - 120.0) - 0.18 * (temp - 22.0)
            )
            is_bypassed = bypass_every > 0 and (idx % bypass_every == 0)
            weight = 0.0 if is_bypassed else (1.0 + 0.25 * (idx % 3))
            samples.append(
                CellPairSample(
                    stack_id=stack_id, cell_pair_no=idx, feed_tds_ppm=feed_tds, cell_voltage_v=voltage,
                    current_density_ma_cm2=current, flow_rate_lpm=flow, rinse_cycle_count=rinse,
                    inlet_temp_c=temp, polar_drop_kpa=round(polar_drop, 6), cell_weight=weight,
                    is_bypassed_cell=is_bypassed, cycle_ts=base_ts + idx * 15,
                )
            )
        return samples
