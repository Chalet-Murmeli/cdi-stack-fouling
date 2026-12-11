"""Unit tests for CLI commands and standard-library HTTP API."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from cdi_stack_fouling.cell_intake import CellIntakeService
from cdi_stack_fouling.cli import (
    run_bench_command,
    run_demo_command,
    run_fault_replay_command,
)
from cdi_stack_fouling.http_api import CdiHttpApplication, create_http_server


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = CellIntakeService()

    def test_cli_demo_command_succeeds_with_exact_parity(self) -> None:
        result = run_demo_command()
        self.assertEqual(result["command"], "demo")
        self.assertTrue(result["parity_check"]["within_tolerance"])
        self.assertEqual(result["committed_version"]["revision"], 2)

    def test_cli_bench_and_fault_replay_commands(self) -> None:
        bench = run_bench_command(items=300, batches=15)
        self.assertEqual(bench["command"], "bench")
        self.assertTrue(bench["bounded_memory_ok"])

        replay = run_fault_replay_command()
        self.assertEqual(replay["command"], "fault-replay")
        self.assertTrue(replay["overall_passed"])

    def test_http_dispatch_healthz_routes_and_versions(self) -> None:
        app = CdiHttpApplication(":memory:")
        try:
            code, health = app.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["active_version_id"], "polar-v0001")

            code, routes = app.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/cdi/cycles", paths)
            self.assertIn("/api/cdi/rollback", paths)
            self.assertIn("/api/cdi/audit", paths)

            code, versions = app.dispatch("GET", "/api/cdi/versions")
            self.assertEqual(code, 200)
            self.assertEqual(len(versions["versions"]), 1)
        finally:
            app.close()

    def test_http_dispatch_cycle_commit_conflict_and_rollback(self) -> None:
        app = CdiHttpApplication(":memory:")
        try:
            samples = [
                item.to_dict()
                for item in self.intake.generate_synthetic_stack("STACK-API", cell_count=12)
            ]
            code, commit_res = app.dispatch(
                "POST",
                "/api/cdi/cycles",
                {"commit_token": "api-tok-1", "expected_revision": 1, "samples": samples},
            )
            self.assertEqual(code, 200)
            self.assertEqual(commit_res["committed_version"]["version_id"], "polar-v0002")

            # Stale revision triggers HTTP 409 Conflict
            code, err = app.dispatch(
                "POST",
                "/api/cdi/cycles",
                {"commit_token": "api-tok-stale", "expected_revision": 1, "samples": samples},
            )
            self.assertEqual(code, 409)
            self.assertEqual(err["code"], "optimistic_lock_conflict")

            # Rollback back to polar-v0001
            code, rb = app.dispatch(
                "POST",
                "/api/cdi/rollback",
                {"target_version_id": "polar-v0001"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(rb["active_version"]["version_id"], "polar-v0001")

            # Audit endpoint responds cleanly
            code, audit_res = app.dispatch("GET", "/api/cdi/audit")
            self.assertEqual(code, 200)
            self.assertIn("hold_decision", audit_res)
        finally:
            app.close()

    def test_http_dispatch_error_handling_for_bad_requests(self) -> None:
        app = CdiHttpApplication(":memory:")
        try:
            code, _ = app.dispatch("POST", "/api/cdi/cycles", {"samples": []})
            self.assertEqual(code, 400)

            code, _ = app.dispatch("POST", "/api/cdi/rollback", {})
            self.assertEqual(code, 400)

            code, _ = app.dispatch("GET", "/unknown/path")
            self.assertEqual(code, 404)
        finally:
            app.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server, app = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        thread.start()
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
                self.assertEqual(payload["service"], "cdi_stack_fouling")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            app.close()


if __name__ == "__main__":
    unittest.main()
