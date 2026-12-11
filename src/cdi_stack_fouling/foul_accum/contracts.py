"""Contracts for CDI micro-batch gradient accumulation and parameter updates."""

from __future__ import annotations

from dataclasses import dataclass

from cdi_stack_fouling.brine_scale.contracts import BrineScaleStats
from cdi_stack_fouling.electrode_agg.contracts import AggregatedStackGradient, ReductionMode
from cdi_stack_fouling.polar_gate.contracts import BackwashArbitration
from cdi_stack_fouling.stack_ledger.contracts import FoulingCheckpoint, PolarModelVersion


@dataclass(frozen=True, slots=True)
class FoulAccumConfig:
    """Hyperparameters for micro-batch gradient clipping and adsorption decay updates."""

    learning_rate: float = 0.045
    max_grad_norm: float = 12.0
    adsorption_weight_decay: float = 0.0025
    micro_batch_size: int = 8
    num_shards: int = 4


@dataclass(frozen=True, slots=True)
class AccumulationState:
    """Snapshot of an accumulated micro-batch step prior to parameter commitment."""

    base_version_id: str
    base_revision: int
    mode: ReductionMode
    scale_stats: BrineScaleStats
    gradient: AggregatedStackGradient
    arbitrations: tuple[BackwashArbitration, ...]
    payload_digest: str


@dataclass(frozen=True, slots=True)
class ParameterUpdateResult:
    """Clipped gradient and updated fouling model parameters."""

    pre_clip_norm: float
    post_clip_norm: float
    clip_scale: float
    clipped_weight_grads: tuple[float, ...]
    clipped_bias_grad: float
    new_weights: tuple[float, ...]
    new_bias: float


@dataclass(frozen=True, slots=True)
class StackStepOutcome:
    """End-to-end result of accumulating and committing a CDI stack update."""

    state: AccumulationState
    update: ParameterUpdateResult
    committed_version: PolarModelVersion
    checkpoint: FoulingCheckpoint
    was_idempotent_replay: bool
    quarantined_count: int
