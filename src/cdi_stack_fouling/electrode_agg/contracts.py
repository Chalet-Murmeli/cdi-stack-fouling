"""Contracts for canonical exact-precision multi-cell CDI gradient reduction."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction


class ReductionMode(str, Enum):
    """Supported execution topologies for CDI stack gradient reduction."""

    SINGLE_CELL = "single_cell"
    MICRO_BATCH = "micro_batch"
    FULL_STACK = "full_stack"
    SHUFFLED_ARRIVAL = "shuffled_arrival"
    CELL_SHARDED = "cell_sharded"


@dataclass(frozen=True, slots=True)
class CellGradientContribution:
    """Exact per-cell pressure-drop residual and gradient contribution."""

    canonical_key: tuple[str, int, int]
    effective_weight: Fraction
    residual: Fraction
    weighted_loss_term: Fraction
    grad_weights: tuple[Fraction, ...]
    grad_bias: Fraction
    is_contributing: bool


@dataclass(frozen=True, slots=True)
class ShardPartialSum:
    """Associative exact rational partial sum emitted by a batch or shard worker."""

    shard_id: str
    mode: ReductionMode
    grad_weight_numerators: tuple[Fraction, ...]
    grad_bias_numerator: Fraction
    weighted_loss_numerator: Fraction
    effective_weight_sum: Fraction
    contributing_cell_count: int
    zero_contribution_count: int
    canonical_keys: tuple[tuple[str, int, int], ...]

    def to_wire_ratios(self) -> dict[str, object]:
        """Serialize rational partial sums as integer numerator/denominator pairs."""
        return {
            "shard_id": self.shard_id,
            "mode": self.mode.value,
            "grad_weight_numerators": [
                [val.numerator, val.denominator] for val in self.grad_weight_numerators
            ],
            "grad_bias_numerator": [
                self.grad_bias_numerator.numerator,
                self.grad_bias_numerator.denominator,
            ],
            "weighted_loss_numerator": [
                self.weighted_loss_numerator.numerator,
                self.weighted_loss_numerator.denominator,
            ],
            "effective_weight_sum": [
                self.effective_weight_sum.numerator,
                self.effective_weight_sum.denominator,
            ],
            "contributing_cell_count": self.contributing_cell_count,
            "zero_contribution_count": self.zero_contribution_count,
        }


@dataclass(frozen=True, slots=True)
class AggregatedStackGradient:
    """Final reduced CDI fouling gradient vector and weighted loss."""

    mode: ReductionMode
    weight_grads: tuple[float, ...]
    bias_grad: float
    weighted_loss: float
    effective_weight_sum: float
    grad_l2_norm: float
    contributing_cell_count: int
    zero_contribution_count: int
    merged_shard_count: int
    canonical_digest: str
