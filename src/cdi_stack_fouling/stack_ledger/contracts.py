"""Contracts and domain exceptions for the CDI SQLite WAL stack ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class OptimisticLockError(RuntimeError):
    """Raised when a commit targets a stale active revision."""


class VersionNotFoundError(KeyError):
    """Raised when a requested model version or commit token does not exist."""


class CommitConflictError(ValueError):
    """Raised when an existing commit token is reused with a different payload digest."""


class RetractedCommitError(CommitConflictError):
    """Raised when a retracted (voided) commit token is replayed for a new receipt."""


class RetractedVersionError(CommitConflictError):
    """Raised when rollback targets a superseded/retracted version that contains a voided batch."""


@dataclass(frozen=True, slots=True)
class PolarModelVersion:
    """Pinned CDI polarization pressure-drop model version."""

    version_id: str
    revision: int
    parent_version_id: str | None
    weights: tuple[float, ...]
    bias: float
    scale_anchors: tuple[float, ...]
    is_active: bool
    status: str
    created_at: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        data["scale_anchors"] = list(self.scale_anchors)
        return data


@dataclass(frozen=True, slots=True)
class FoulingCheckpoint:
    """Numerical checkpoint linked to a committed model version."""

    checkpoint_id: str
    version_id: str
    commit_token: str
    weighted_loss: float
    grad_l2_norm: float
    effective_weight_sum: float
    active_cell_count: int
    payload_digest: str
    status: str
    created_at: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StackCommitRecord:
    """Idempotent stack batch commit log record."""

    commit_token: str
    stack_ids: tuple[str, ...]
    base_version_id: str
    resulting_version_id: str
    payload_digest: str
    status: str
    created_at: int


@dataclass(frozen=True, slots=True)
class QuarantinedCellRecord:
    """Isolated electrode cell-pair record stored for backwash and audit tracking."""

    version_id: str
    commit_token: str
    stack_id: str
    cell_pair_no: int
    reason_code: str
    severity_score: float
    polar_drop_kpa: float
    status: str
    recorded_at: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
