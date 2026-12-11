"""Standard-library ThreadingHTTPServer API for CDI stack fouling operations."""

from __future__ import annotations

import json
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from cdi_stack_fouling.cell_intake.service import CellIntakeService
from cdi_stack_fouling.electrode_agg.contracts import ReductionMode
from cdi_stack_fouling.flux_audit.service import FluxAuditService
from cdi_stack_fouling.foul_accum.service import FoulingAccumulator
from cdi_stack_fouling.stack_ledger.contracts import (
    CommitConflictError,
    OptimisticLockError,
    RetractedCommitError,
    RetractedVersionError,
    VersionNotFoundError,
)
from cdi_stack_fouling.stack_ledger.service import StackLedgerStore

ROUTES_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active version status"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/cdi/cycles", "summary": "Accumulate and commit CDI stack cycle"},
    {"method": "GET", "path": "/api/cdi/versions", "summary": "Inspect pinned model versions"},
    {"method": "POST", "path": "/api/cdi/rollback", "summary": "Rollback version or retract commit"},
    {"method": "GET", "path": "/api/cdi/audit", "summary": "Parity reconciliation and drift telemetry"},
)


class CdiHttpApplication:
    """Framework-free request dispatcher backing both unit tests and ThreadingHTTPServer."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.ledger = StackLedgerStore(db_path)
        self.intake = CellIntakeService()
        self.accumulator = FoulingAccumulator(self.ledger, intake=self.intake)
        self.audit = FluxAuditService(self.ledger)
        self._last_outcome = None

    def close(self) -> None:
        self.ledger.close()

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Route a request directly and return (status_code, json_payload)."""
        path = urlparse(raw_path).path.rstrip("/") or "/"
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                active = self.ledger.get_active_version()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "service": "cdi_stack_fouling",
                    "active_version_id": active.version_id,
                    "active_revision": active.revision,
                    "journal_mode": self.ledger.journal_mode(),
                }

            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(ROUTES_CATALOG)}

            if verb == "GET" and path == "/api/cdi/versions":
                versions = [v.to_dict() for v in self.ledger.list_versions()]
                active = self.ledger.get_active_version()
                return HTTPStatus.OK, {
                    "active_version_id": active.version_id,
                    "active_revision": active.revision,
                    "versions": versions,
                }

            if verb == "GET" and path == "/api/cdi/audit":
                summary = self.audit.build_audit_summary(latest_outcome=self._last_outcome)
                return HTTPStatus.OK, summary

            if verb == "POST" and path == "/api/cdi/cycles":
                payload = body or {}
                raw_samples = payload.get("samples")
                if not isinstance(raw_samples, list) or not raw_samples:
                    return HTTPStatus.BAD_REQUEST, {"error": "samples must be a non-empty list"}
                samples = self.intake.parse_samples(raw_samples)
                commit_token = str(payload.get("commit_token") or f"api-{uuid.uuid4().hex[:12]}")
                expected_rev = payload.get("expected_revision")
                micro_batch_size = payload.get("micro_batch_size")
                mode_raw = str(payload.get("mode", ReductionMode.MICRO_BATCH.value))
                mode = ReductionMode(mode_raw)

                outcome = self.accumulator.run_and_commit_cycle(
                    samples,
                    commit_token=commit_token,
                    expected_revision=int(expected_rev) if expected_rev is not None else None,
                    mode=mode,
                    micro_batch_size=int(micro_batch_size) if micro_batch_size is not None else None,
                )
                self._last_outcome = outcome
                return HTTPStatus.OK, {
                    "commit_token": commit_token,
                    "was_idempotent_replay": outcome.was_idempotent_replay,
                    "committed_version": outcome.committed_version.to_dict(),
                    "checkpoint": outcome.checkpoint.to_dict(),
                    "quarantined_count": outcome.quarantined_count,
                    "canonical_digest": outcome.state.gradient.canonical_digest,
                }

            if verb == "POST" and path == "/api/cdi/rollback":
                payload = body or {}
                retract_token = payload.get("retract_commit_token")
                target_version_id = payload.get("target_version_id")
                if retract_token:
                    restored, record = self.accumulator.retract_and_rebuild(str(retract_token))
                    self._last_outcome = None
                    return HTTPStatus.OK, {
                        "action": "retract_commit",
                        "retracted_commit_token": record.commit_token,
                        "status": record.status,
                        "active_version": restored.to_dict(),
                    }
                if target_version_id:
                    restored = self.ledger.rollback_to_version(str(target_version_id))
                    self._last_outcome = None
                    return HTTPStatus.OK, {
                        "action": "rollback_version",
                        "active_version": restored.to_dict(),
                    }
                return HTTPStatus.BAD_REQUEST, {
                    "error": "provide target_version_id or retract_commit_token"
                }

            return HTTPStatus.NOT_FOUND, {"error": f"route not found: {verb} {path}"}
        except OptimisticLockError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": "optimistic_lock_conflict"}
        except RetractedCommitError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": "retracted_commit_replay_denied"}
        except RetractedVersionError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": "retracted_version_restore_denied"}
        except CommitConflictError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": "commit_payload_conflict"}
        except VersionNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc), "code": "version_not_found"}
        except (KeyError, TypeError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "invalid_request"}


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 18489,
    db_path: str = ":memory:",
) -> tuple[ThreadingHTTPServer, CdiHttpApplication]:
    """Create a ThreadingHTTPServer bound to host:port using CdiHttpApplication."""
    app = CdiHttpApplication(db_path=db_path)

    class _CdiRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status_code))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status_code, payload = app.dispatch("GET", self.path)
            self._send_json(status_code, payload)

        def do_POST(self) -> None:  # noqa: N802
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_bytes = self.rfile.read(content_len) if content_len > 0 else b"{}"
            try:
                body = json.loads(raw_bytes.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid json: {exc}"})
                return
            status_code, payload = app.dispatch("POST", self.path, body)
            self._send_json(status_code, payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), _CdiRequestHandler)
    return server, app
