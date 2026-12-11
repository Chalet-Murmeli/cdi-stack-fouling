"""Data contracts for CDI electrode cell-pair intake and micro-batch slicing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "feed_tds_ppm",
    "cell_voltage_v",
    "current_density_ma_cm2",
    "flow_rate_lpm",
    "rinse_cycle_count",
    "inlet_temp_c",
)


@dataclass(frozen=True, slots=True)
class CellPairSample:
    """Single CDI electrode stack cell-pair desalination/fouling observation."""

    stack_id: str
    cell_pair_no: int
    feed_tds_ppm: float
    cell_voltage_v: float
    current_density_ma_cm2: float
    flow_rate_lpm: float
    rinse_cycle_count: float
    inlet_temp_c: float
    polar_drop_kpa: float
    cell_weight: float = 1.0
    is_bypassed_cell: bool = False
    cycle_ts: int = 0

    def canonical_key(self) -> tuple[str, int, int]:
        """Deterministic canonical ordering key across arrival orders."""
        return (self.stack_id, self.cell_pair_no, self.cycle_ts)

    def raw_feature_tuple(self) -> tuple[float, ...]:
        """Return ordered raw physical features matching FEATURE_NAMES."""
        return (
            self.feed_tds_ppm,
            self.cell_voltage_v,
            self.current_density_ma_cm2,
            self.flow_rate_lpm,
            self.rinse_cycle_count,
            self.inlet_temp_c,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize sample to a JSON-compatible dictionary."""
        return {
            "stack_id": self.stack_id,
            "cell_pair_no": self.cell_pair_no,
            "feed_tds_ppm": self.feed_tds_ppm,
            "cell_voltage_v": self.cell_voltage_v,
            "current_density_ma_cm2": self.current_density_ma_cm2,
            "flow_rate_lpm": self.flow_rate_lpm,
            "rinse_cycle_count": self.rinse_cycle_count,
            "inlet_temp_c": self.inlet_temp_c,
            "polar_drop_kpa": self.polar_drop_kpa,
            "cell_weight": self.cell_weight,
            "is_bypassed_cell": self.is_bypassed_cell,
            "cycle_ts": self.cycle_ts,
        }


@dataclass(frozen=True, slots=True)
class IntakeSlicePolicy:
    """Filtering, masking, and slicing rules for incoming cell-pair telemetry."""

    micro_batch_size: int = 8
    min_cycle_ts: int | None = None
    max_cycle_ts: int | None = None
    canonical_sort: bool = True
    drop_out_of_window: bool = True
    pad_to_batch_multiple: bool = False


@dataclass(frozen=True, slots=True)
class MicroBatchSlice:
    """One micro-batch of cell-pair observations with explicit active mask."""

    batch_index: int
    shard_id: str
    samples: tuple[CellPairSample, ...]
    active_mask: tuple[bool, ...]

    @property
    def active_count(self) -> int:
        return sum(1 for flag in self.active_mask if flag)

    @property
    def masked_count(self) -> int:
        return len(self.active_mask) - self.active_count


@dataclass(frozen=True, slots=True)
class IntakeReport:
    """Summary of cell-pair intake, masking, window filtering, and slicing."""

    total_received: int
    retained_count: int
    active_count: int
    bypassed_or_padded_count: int
    window_filtered_count: int
    batch_count: int
    slices: tuple[MicroBatchSlice, ...]
    stack_ids: tuple[str, ...]
