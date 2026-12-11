"""Shift-invariant brine scaling, zero-variance protection, and probe sentinel isolation."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Sequence

from cdi_stack_fouling.cell_intake.contracts import FEATURE_NAMES, CellPairSample
from cdi_stack_fouling.stack_ledger.service import StackLedgerStore

from .contracts import (
    BrineScaleConfig,
    BrineScaleStats,
    ProbeSentinelReport,
    ScaledCellVector,
)

NON_NEGATIVE_FIELDS: frozenset[str] = frozenset(
    {"feed_tds_ppm", "flow_rate_lpm", "rinse_cycle_count", "polar_drop_kpa"}
)


class BrineScaleService:
    """Computes exact shift-invariant scaling anchored to the active ledger model version."""

    def __init__(
        self,
        ledger: StackLedgerStore,
        config: BrineScaleConfig | None = None,
    ) -> None:
        self._ledger = ledger
        self._config = config or BrineScaleConfig()

    def detect_probe_sentinel(self, sample: CellPairSample) -> ProbeSentinelReport | None:
        """Return a ProbeSentinelReport if any physical sensor channel carries a fault."""
        channel_pairs = (
            ("feed_tds_ppm", sample.feed_tds_ppm),
            ("cell_voltage_v", sample.cell_voltage_v),
            ("current_density_ma_cm2", sample.current_density_ma_cm2),
            ("flow_rate_lpm", sample.flow_rate_lpm),
            ("rinse_cycle_count", sample.rinse_cycle_count),
            ("inlet_temp_c", sample.inlet_temp_c),
            ("polar_drop_kpa", sample.polar_drop_kpa),
        )
        for field_name, value in channel_pairs:
            if not math.isfinite(value):
                return ProbeSentinelReport(
                    stack_id=sample.stack_id,
                    cell_pair_no=sample.cell_pair_no,
                    cycle_ts=sample.cycle_ts,
                    fault_field=field_name,
                    reason="non_finite_reading",
                )
            for code in self._config.sentinel_codes:
                if abs(value - code) < 1e-9:
                    return ProbeSentinelReport(
                        stack_id=sample.stack_id,
                        cell_pair_no=sample.cell_pair_no,
                        cycle_ts=sample.cycle_ts,
                        fault_field=field_name,
                        reason="probe_fault_sentinel_code",
                    )
            if abs(value) >= self._config.max_abs_reading:
                return ProbeSentinelReport(
                    stack_id=sample.stack_id,
                    cell_pair_no=sample.cell_pair_no,
                    cycle_ts=sample.cycle_ts,
                    fault_field=field_name,
                    reason="sensor_overflow_sentinel",
                )
            if field_name in NON_NEGATIVE_FIELDS and value < 0.0:
                return ProbeSentinelReport(
                    stack_id=sample.stack_id,
                    cell_pair_no=sample.cell_pair_no,
                    cycle_ts=sample.cycle_ts,
                    fault_field=field_name,
                    reason="negative_physical_reading",
                )
        return None

    def _is_usable_cell(self, sample: CellPairSample) -> bool:
        return (
            not sample.is_bypassed_cell
            and math.isfinite(sample.cell_weight)
            and sample.cell_weight > 0.0
        )

    def fit_stats(
        self,
        samples: Sequence[CellPairSample],
        model_version_id: str | None = None,
    ) -> BrineScaleStats:
        """Compute canonical anchor-shifted weighted statistics over active non-sentinel cells."""
        active_ver = (
            self._ledger.get_version(model_version_id)
            if model_version_id is not None
            else self._ledger.get_active_version()
        )
        dim = len(FEATURE_NAMES)
        ordered = sorted(samples, key=lambda item: item.canonical_key())

        valid_samples: list[CellPairSample] = []
        sentinels: list[ProbeSentinelReport] = []
        for sample in ordered:
            if not self._is_usable_cell(sample):
                continue
            fault = self.detect_probe_sentinel(sample)
            if fault is not None:
                sentinels.append(fault)
                continue
            valid_samples.append(sample)

        if not valid_samples:
            anchors = active_ver.scale_anchors
            return BrineScaleStats(
                model_version_id=active_ver.version_id,
                feature_anchors=anchors,
                mean_shifts=tuple(0.0 for _ in range(dim)),
                feature_means=anchors,
                feature_stds=tuple(1.0 for _ in range(dim)),
                zero_variance_flags=tuple(True for _ in range(dim)),
                valid_cell_count=0,
                total_valid_weight=0.0,
                sentinel_reports=tuple(sentinels),
            )

        anchor_raw = valid_samples[0].raw_feature_tuple()
        anchor_fracs = [Fraction(v) for v in anchor_raw]
        weights_frac = [Fraction(s.cell_weight) for s in valid_samples]
        total_weight_frac = sum(weights_frac, Fraction(0))

        mean_shifts: list[float] = []
        means: list[float] = []
        stds: list[float] = []
        zero_var_flags: list[bool] = []

        for idx in range(dim):
            anchor_f = anchor_fracs[idx]
            shifted_vals = [Fraction(s.raw_feature_tuple()[idx]) - anchor_f for s in valid_samples]
            weighted_shift_sum = sum(
                (w * sv for w, sv in zip(weights_frac, shifted_vals)),
                Fraction(0),
            )
            mean_shift_f = weighted_shift_sum / total_weight_frac
            var_num = sum(
                (w * (sv - mean_shift_f) * (sv - mean_shift_f) for w, sv in zip(weights_frac, shifted_vals)),
                Fraction(0),
            )
            variance = float(var_num / total_weight_frac)
            std_val = math.sqrt(variance) if variance > 0.0 else 0.0
            is_zero = std_val < self._config.min_std_floor

            mean_shifts.append(float(mean_shift_f))
            means.append(float(anchor_f + mean_shift_f))
            stds.append(1.0 if is_zero else std_val)
            zero_var_flags.append(is_zero)

        return BrineScaleStats(
            model_version_id=active_ver.version_id,
            feature_anchors=tuple(float(v) for v in anchor_raw),
            mean_shifts=tuple(mean_shifts),
            feature_means=tuple(means),
            feature_stds=tuple(stds),
            zero_variance_flags=tuple(zero_var_flags),
            valid_cell_count=len(valid_samples),
            total_valid_weight=float(total_weight_frac),
            sentinel_reports=tuple(sentinels),
        )

    def transform_samples(
        self,
        samples: Sequence[CellPairSample],
        stats: BrineScaleStats,
    ) -> list[ScaledCellVector]:
        """Scale samples using exact anchor-shifted differences and zero-variance guard."""
        dim = len(FEATURE_NAMES)
        zeros = tuple(0.0 for _ in range(dim))
        anchor_fracs = [Fraction(v) for v in stats.feature_anchors]
        shift_fracs = [Fraction(v) for v in stats.mean_shifts]

        vectors: list[ScaledCellVector] = []
        for sample in samples:
            if not self._is_usable_cell(sample):
                vectors.append(
                    ScaledCellVector(
                        sample=sample,
                        is_active=False,
                        is_sentinel_fault=False,
                        sentinel_reason=None,
                        scaled_features=zeros,
                        effective_base_weight=0.0,
                    )
                )
                continue

            fault = self.detect_probe_sentinel(sample)
            if fault is not None:
                vectors.append(
                    ScaledCellVector(
                        sample=sample,
                        is_active=False,
                        is_sentinel_fault=True,
                        sentinel_reason=f"{fault.fault_field}:{fault.reason}",
                        scaled_features=zeros,
                        effective_base_weight=0.0,
                    )
                )
                continue

            raw = sample.raw_feature_tuple()
            scaled: list[float] = []
            for idx in range(dim):
                if stats.zero_variance_flags[idx]:
                    scaled.append(0.0)
                    continue
                centered = (Fraction(raw[idx]) - anchor_fracs[idx]) - shift_fracs[idx]
                scaled.append(float(centered) / stats.feature_stds[idx])

            vectors.append(
                ScaledCellVector(
                    sample=sample,
                    is_active=True,
                    is_sentinel_fault=False,
                    sentinel_reason=None,
                    scaled_features=tuple(scaled),
                    effective_base_weight=sample.cell_weight,
                )
            )
        return vectors

    def fit_transform(
        self,
        samples: Sequence[CellPairSample],
        model_version_id: str | None = None,
    ) -> tuple[BrineScaleStats, list[ScaledCellVector]]:
        """Fit scaling statistics and transform all samples in one pass."""
        stats = self.fit_stats(samples, model_version_id=model_version_id)
        return stats, self.transform_samples(samples, stats)
