"""Command-line interface for CDI electrode stack fouling alignment engine."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

from cdi_stack_fouling.cdi_replay.service import CdiReplayVerifier
from cdi_stack_fouling.cell_intake.service import CellIntakeService
from cdi_stack_fouling.electrode_agg.contracts import ReductionMode
from cdi_stack_fouling.flux_audit.service import FluxAuditService
from cdi_stack_fouling.foul_accum.service import FoulingAccumulator
from cdi_stack_fouling.http_api import create_http_server
from cdi_stack_fouling.stack_ledger.service import StackLedgerStore


def run_demo_command(db_path: str = ":memory:") -> dict[str, Any]:
    """Execute a complete deterministic CDI stack micro-batch demo."""
    ledger = StackLedgerStore(db_path)
    try:
        intake = CellIntakeService()
        accumulator = FoulingAccumulator(ledger, intake=intake)
        audit = FluxAuditService(ledger)

        samples = intake.generate_synthetic_stack(
            "STACK-CDI-DEMO-01",
            cell_count=24,
            bypass_every=8,
        )
        full_state, _ = accumulator.accumulate_cycle(samples, mode=ReductionMode.FULL_STACK)
        outcome = accumulator.run_and_commit_cycle(
            samples,
            commit_token="demo-cycle-0001",
            mode=ReductionMode.MICRO_BATCH,
            micro_batch_size=6,
        )
        parity = audit.compare_gradients(full_state.gradient, outcome.state.gradient)
        summary = audit.build_audit_summary([parity], latest_outcome=outcome)

        return {
            "command": "demo",
            "committed_version": outcome.committed_version.to_dict(),
            "checkpoint": outcome.checkpoint.to_dict(),
            "parity_check": parity.to_dict(),
            "audit": summary,
        }
    finally:
        ledger.close()


def run_bench_command(items: int = 600, batches: int = 30) -> dict[str, Any]:
    """Execute streaming tracemalloc O(N) bounded-memory benchmark."""
    verifier = CdiReplayVerifier()
    report = verifier.run_memory_bench(items=items, batches=batches)
    return {"command": "bench", **report.to_dict()}


def run_fault_replay_command() -> dict[str, Any]:
    """Execute 5-mode numerical parity and concurrent rollback replay."""
    verifier = CdiReplayVerifier()
    summary = verifier.run_fault_replay()
    return {"command": "fault-replay", **summary.to_dict()}


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for demo, bench, fault-replay, and serve."""
    parser = argparse.ArgumentParser(
        prog="cdi-stack-fouling",
        description="CDI porous electrode stack fouling micro-batch gradient alignment CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_p = subparsers.add_parser("demo", help="Run deterministic CDI stack demo")
    demo_p.add_argument("--db", default=":memory:", help="SQLite database path")

    bench_p = subparsers.add_parser("bench", help="Run linear bounded-memory streaming bench")
    bench_p.add_argument("--items", type=int, default=600, help="Total cell observations")
    bench_p.add_argument("--batches", type=int, default=30, help="Number of streaming batches")

    subparsers.add_parser(
        "fault-replay",
        help="Verify 5-mode numerical parity and concurrent version rollback isolation",
    )

    serve_p = subparsers.add_parser("serve", help="Start HTTP API server")
    serve_p.add_argument("--host", default="127.0.0.1", help="Bind host")
    serve_p.add_argument("--port", type=int, default=18489, help="Bind port")
    serve_p.add_argument(
        "--db",
        default=os.environ.get("CDI_LEDGER_DB", ":memory:"),
        help="SQLite WAL ledger path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        result = run_demo_command(db_path=args.db)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["parity_check"]["within_tolerance"] else 1

    if args.command == "bench":
        result = run_bench_command(items=args.items, batches=args.batches)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["bounded_memory_ok"] else 1

    if args.command == "fault-replay":
        result = run_fault_replay_command()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["overall_passed"] else 1

    if args.command == "serve":
        server, app = create_http_server(host=args.host, port=args.port, db_path=args.db)
        try:
            print(
                json.dumps(
                    {
                        "event": "listening",
                        "host": args.host,
                        "port": server.server_address[1],
                        "db": args.db,
                    }
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            app.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
