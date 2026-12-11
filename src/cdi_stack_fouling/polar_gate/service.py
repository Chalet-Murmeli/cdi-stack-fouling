"""Concentration-polarization anomaly scoring, quarantine, and backwash arbitration."""

from __future__ import annotations

import math
from collections import defaultdict
from fractions import Fraction
from typing import Sequence

from cdi_stack_fouling.brine_scale.contracts import ScaledCellVector

from .contracts import (
    BackwashArbitration,
    CellGateVerdict,
    PolarGateBatchResult,
    PolarGatePolicy,
)


class PolarGateService:
    """Scores concentration-polarization severity, attenuates drift, and quarantines faults."""

    def __init__(self, policy: PolarGatePolicy | None = None) -> None:
        self._policy = policy or PolarGatePolicy()

    def compute_polar_baseline(
        self,
        vectors: Sequence[ScaledCellVector],
    ) -> tuple[float, float]:
        """Compute canonical order-invariant mean and std of polar_drop_kpa over active cells."""
        active = sorted(
            (vec for vec in vectors if vec.is_active and not vec.is_sentinel_fault),
            key=lambda item: item.sample.canonical_key(),
        )
        if not active:
            return 0.0, 1.0

        anchor = Fraction(active[0].sample.polar_drop_kpa)
        weights = [Fraction(v.effective_base_weight) for v in active]
        total_w = sum(weights, Fraction(0))
        if total_w <= 0:
            return 0.0, 1.0

        shifts = [Fraction(v.sample.polar_drop_kpa) - anchor for v in active]
        mean_shift = sum((w * s for w, s in zip(weights, shifts)), Fraction(0)) / total_w
        var_num = sum(
            (w * (s - mean_shift) * (s - mean_shift) for w, s in zip(weights, shifts)),
            Fraction(0),
        )
        variance = float(var_num / total_w)
        std = math.sqrt(variance) if variance > 1e-12 else 1.0
        return float(anchor + mean_shift), std

    def _evaluate_cell(
        self,
        vec: ScaledCellVector,
        polar_mean: float,
        polar_std: float,
    ) -> CellGateVerdict:
        sample = vec.sample
        cfg = self._policy

        if vec.is_sentinel_fault:
            return CellGateVerdict(
                scaled_vector=vec,
                status="sentinel_quarantined",
                reason_code=vec.sentinel_reason or "probe_sentinel_fault",
                severity_score=10.0,
                attenuation_factor=0.0,
                effective_weight=0.0,
            )

        if not vec.is_active or vec.effective_base_weight <= 0.0:
            return CellGateVerdict(
                scaled_vector=vec,
                status="bypassed",
                reason_code="bypassed_or_padded_slot",
                severity_score=0.0,
                attenuation_factor=0.0,
                effective_weight=0.0,
            )

        z_polar = abs(sample.polar_drop_kpa - polar_mean) / polar_std
        safe_current = max(abs(sample.current_density_ma_cm2), 1e-6)
        apparent_resistance = sample.cell_voltage_v / safe_current

        hard_reasons: list[str] = []
        if sample.polar_drop_kpa >= cfg.severe_polar_drop_kpa:
            hard_reasons.append("severe_polar_drop_kpa")
        if sample.flow_rate_lpm < cfg.min_flow_rate_lpm:
            hard_reasons.append("spacer_channel_flow_starvation")
        if apparent_resistance >= cfg.max_resistance_ohm_cm2:
            hard_reasons.append("electrode_scaling_resistance_spike")
        if z_polar >= cfg.zscore_quarantine_threshold:
            hard_reasons.append("polar_zscore_extreme_outlier")

        severity = max(
            z_polar,
            sample.polar_drop_kpa / max(cfg.mild_polar_drop_kpa, 1e-6),
            apparent_resistance / max(cfg.max_resistance_ohm_cm2, 1e-6),
        )

        if hard_reasons:
            return CellGateVerdict(
                scaled_vector=vec,
                status="quarantined",
                reason_code="+".join(hard_reasons),
                severity_score=round(severity, 6),
                attenuation_factor=0.0,
                effective_weight=0.0,
            )

        mild_reasons: list[str] = []
        attenuation = 1.0
        if sample.polar_drop_kpa >= cfg.mild_polar_drop_kpa:
            mild_reasons.append("elevated_polar_drop")
            ratio = cfg.mild_polar_drop_kpa / sample.polar_drop_kpa
            attenuation = min(attenuation, max(0.2, ratio))
        if z_polar >= cfg.zscore_downweight_threshold:
            mild_reasons.append("elevated_polar_zscore")
            ratio = cfg.zscore_downweight_threshold / z_polar
            attenuation = min(attenuation, max(0.25, ratio))

        if mild_reasons:
            attenuation = round(attenuation, 6)
            return CellGateVerdict(
                scaled_vector=vec,
                status="downweighted",
                reason_code="+".join(mild_reasons),
                severity_score=round(severity, 6),
                attenuation_factor=attenuation,
                effective_weight=vec.effective_base_weight * attenuation,
            )

        return CellGateVerdict(
            scaled_vector=vec,
            status="accepted",
            reason_code="nominal_desalination",
            severity_score=round(severity, 6),
            attenuation_factor=1.0,
            effective_weight=vec.effective_base_weight,
        )

    def evaluate_batch(
        self,
        vectors: Sequence[ScaledCellVector],
        baseline_override: tuple[float, float] | None = None,
    ) -> PolarGateBatchResult:
        """Gate every cell vector and arbitrate backwash decisions per stack."""
        polar_mean, polar_std = (
            baseline_override
            if baseline_override is not None
            else self.compute_polar_baseline(vectors)
        )
        verdicts: list[CellGateVerdict] = []
        per_stack: dict[str, list[CellGateVerdict]] = defaultdict(list)

        accepted = 0
        downweighted = 0
        quarantined = 0
        bypassed = 0

        for vec in vectors:
            verdict = self._evaluate_cell(vec, polar_mean, polar_std)
            verdicts.append(verdict)
            per_stack[vec.sample.stack_id].append(verdict)
            if verdict.status == "accepted":
                accepted += 1
            elif verdict.status == "downweighted":
                downweighted += 1
            elif verdict.status in {"quarantined", "sentinel_quarantined"}:
                quarantined += 1
            else:
                bypassed += 1

        arbitrations: list[BackwashArbitration] = []
        cfg = self._policy
        for stack_id in sorted(per_stack):
            stack_verdicts = per_stack[stack_id]
            evaluated = [v for v in stack_verdicts if v.status != "bypassed"]
            q_count = sum(
                1 for v in evaluated if v.status in {"quarantined", "sentinel_quarantined"}
            )
            dw_count = sum(1 for v in evaluated if v.status == "downweighted")
            denom = max(len(evaluated), 1)
            q_ratio = q_count / denom
            max_sev = max((v.severity_score for v in evaluated), default=0.0)

            if q_ratio >= cfg.immediate_flush_ratio:
                action = "immediate_flush"
            elif q_ratio >= cfg.backwash_quarantine_ratio or (dw_count >= 2 and q_count >= 1):
                action = "schedule_backwash"
            else:
                action = "continue"

            arbitrations.append(
                BackwashArbitration(
                    stack_id=stack_id,
                    action=action,
                    active_evaluated_count=len(evaluated),
                    quarantined_count=q_count,
                    downweighted_count=dw_count,
                    quarantine_ratio=round(q_ratio, 6),
                    max_severity_score=round(max_sev, 6),
                )
            )

        return PolarGateBatchResult(
            verdicts=tuple(verdicts),
            arbitrations=tuple(arbitrations),
            accepted_count=accepted,
            downweighted_count=downweighted,
            quarantined_count=quarantined,
            bypassed_count=bypassed,
        )
