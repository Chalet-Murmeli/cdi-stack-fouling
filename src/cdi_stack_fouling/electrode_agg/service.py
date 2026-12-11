"""Canonical key-sorted exact-precision multi-cell CDI gradient reducer."""

from __future__ import annotations

import hashlib
import math
from fractions import Fraction
from typing import Sequence

from cdi_stack_fouling.cell_intake.contracts import FEATURE_NAMES
from cdi_stack_fouling.polar_gate.contracts import CellGateVerdict

from .contracts import (
    AggregatedStackGradient,
    CellGradientContribution,
    ReductionMode,
    ShardPartialSum,
)

HALF = Fraction(1, 2)


class ElectrodeAggregator:
    """Reduces gated CDI cell gradients with exact rational precision across all 5 modes."""

    def compute_cell_contribution(
        self,
        verdict: CellGateVerdict,
        weights: Sequence[float],
        bias: float,
    ) -> CellGradientContribution:
        """Compute exact rational gradient contribution for a single gated cell verdict."""
        dim = len(FEATURE_NAMES)
        if len(weights) != dim:
            raise ValueError(f"expected {dim} weights, received {len(weights)}")

        sample = verdict.scaled_vector.sample
        key = sample.canonical_key()

        if (
            verdict.status not in {"accepted", "downweighted"}
            or not math.isfinite(verdict.effective_weight)
            or verdict.effective_weight <= 0.0
        ):
            return CellGradientContribution(
                canonical_key=key,
                effective_weight=Fraction(0),
                residual=Fraction(0),
                weighted_loss_term=Fraction(0),
                grad_weights=tuple(Fraction(0) for _ in range(dim)),
                grad_bias=Fraction(0),
                is_contributing=False,
            )

        alpha = Fraction(verdict.effective_weight)
        z_fracs = tuple(Fraction(val) for val in verdict.scaled_vector.scaled_features)
        w_fracs = tuple(Fraction(val) for val in weights)
        b_frac = Fraction(bias)
        y_true = Fraction(sample.polar_drop_kpa)

        y_pred = b_frac + sum((w * z for w, z in zip(w_fracs, z_fracs)), Fraction(0))
        residual = y_pred - y_true
        loss_term = HALF * alpha * residual * residual
        grad_w = tuple(alpha * residual * z for z in z_fracs)
        grad_b = alpha * residual

        return CellGradientContribution(
            canonical_key=key,
            effective_weight=alpha,
            residual=residual,
            weighted_loss_term=loss_term,
            grad_weights=grad_w,
            grad_bias=grad_b,
            is_contributing=True,
        )

    def reduce_verdict_shard(
        self,
        verdicts: Sequence[CellGateVerdict],
        weights: Sequence[float],
        bias: float,
        *,
        shard_id: str = "shard-00",
        mode: ReductionMode = ReductionMode.MICRO_BATCH,
    ) -> ShardPartialSum:
        """Reduce one shard or micro-batch in canonical key order using exact Fractions."""
        dim = len(FEATURE_NAMES)
        contributions = [
            self.compute_cell_contribution(verdict, weights, bias) for verdict in verdicts
        ]
        contributions.sort(key=lambda item: item.canonical_key)

        grad_w_nums = [Fraction(0) for _ in range(dim)]
        grad_b_num = Fraction(0)
        loss_num = Fraction(0)
        weight_sum = Fraction(0)
        contributing = 0
        zero_contrib = 0
        keys: list[tuple[str, int, int]] = []

        for item in contributions:
            if not item.is_contributing:
                zero_contrib += 1
                continue
            contributing += 1
            keys.append(item.canonical_key)
            weight_sum += item.effective_weight
            loss_num += item.weighted_loss_term
            grad_b_num += item.grad_bias
            for idx in range(dim):
                grad_w_nums[idx] += item.grad_weights[idx]

        return ShardPartialSum(
            shard_id=shard_id,
            mode=mode,
            grad_weight_numerators=tuple(grad_w_nums),
            grad_bias_numerator=grad_b_num,
            weighted_loss_numerator=loss_num,
            effective_weight_sum=weight_sum,
            contributing_cell_count=contributing,
            zero_contribution_count=zero_contrib,
            canonical_keys=tuple(keys),
        )

    def merge_partials(
        self,
        partials: Sequence[ShardPartialSum],
        mode: ReductionMode = ReductionMode.CELL_SHARDED,
    ) -> AggregatedStackGradient:
        """Merge partial sums from arbitrary shards/micro-batches with bit-exact parity."""
        dim = len(FEATURE_NAMES)
        ordered_partials = sorted(
            partials,
            key=lambda p: (
                p.canonical_keys[0] if p.canonical_keys else ("~", 0, 0),
                p.shard_id,
            ),
        )

        grad_w_nums = [Fraction(0) for _ in range(dim)]
        grad_b_num = Fraction(0)
        loss_num = Fraction(0)
        weight_sum = Fraction(0)
        contributing = 0
        zero_contrib = 0
        all_keys: list[tuple[str, int, int]] = []

        for part in ordered_partials:
            if len(part.grad_weight_numerators) != dim:
                raise ValueError("partial sum dimension mismatch")
            contributing += part.contributing_cell_count
            zero_contrib += part.zero_contribution_count
            weight_sum += part.effective_weight_sum
            loss_num += part.weighted_loss_numerator
            grad_b_num += part.grad_bias_numerator
            for idx in range(dim):
                grad_w_nums[idx] += part.grad_weight_numerators[idx]
            all_keys.extend(part.canonical_keys)

        all_keys.sort()

        if weight_sum <= 0:
            zero_grads = tuple(0.0 for _ in range(dim))
            digest = self._compute_canonical_digest(all_keys, zero_grads, 0.0, 0.0, 0.0)
            return AggregatedStackGradient(
                mode=mode,
                weight_grads=zero_grads,
                bias_grad=0.0,
                weighted_loss=0.0,
                effective_weight_sum=0.0,
                grad_l2_norm=0.0,
                contributing_cell_count=0,
                zero_contribution_count=zero_contrib,
                merged_shard_count=len(ordered_partials),
                canonical_digest=digest,
            )

        weight_grads = tuple(float(num / weight_sum) for num in grad_w_nums)
        bias_grad = float(grad_b_num / weight_sum)
        weighted_loss = float(loss_num / weight_sum)
        eff_weight = float(weight_sum)
        grad_norm = math.sqrt(sum(g * g for g in weight_grads) + bias_grad * bias_grad)
        digest = self._compute_canonical_digest(
            all_keys,
            weight_grads,
            bias_grad,
            weighted_loss,
            eff_weight,
        )

        return AggregatedStackGradient(
            mode=mode,
            weight_grads=weight_grads,
            bias_grad=bias_grad,
            weighted_loss=weighted_loss,
            effective_weight_sum=eff_weight,
            grad_l2_norm=grad_norm,
            contributing_cell_count=contributing,
            zero_contribution_count=zero_contrib,
            merged_shard_count=len(ordered_partials),
            canonical_digest=digest,
        )

    def reduce_all(
        self,
        verdicts: Sequence[CellGateVerdict],
        weights: Sequence[float],
        bias: float,
        mode: ReductionMode = ReductionMode.FULL_STACK,
    ) -> AggregatedStackGradient:
        """Reduce a complete sequence of cell verdicts in one call."""
        partial = self.reduce_verdict_shard(
            verdicts,
            weights,
            bias,
            shard_id="full-stack",
            mode=mode,
        )
        return self.merge_partials([partial], mode=mode)

    def _compute_canonical_digest(
        self,
        canonical_keys: Sequence[tuple[str, int, int]],
        weight_grads: tuple[float, ...],
        bias_grad: float,
        weighted_loss: float,
        effective_weight_sum: float,
    ) -> str:
        hasher = hashlib.sha256()
        for stack_id, cell_no, ts in canonical_keys:
            hasher.update(f"{stack_id}:{cell_no}:{ts}|".encode("utf-8"))
        for val in (*weight_grads, bias_grad, weighted_loss, effective_weight_sum):
            hasher.update(f"{val:.17g};".encode("utf-8"))
        return hasher.hexdigest()[:24]
