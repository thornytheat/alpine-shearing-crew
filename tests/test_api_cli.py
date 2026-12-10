"""Unit tests for HTTP API routing, localhost smoke server, and CLI subcommands."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import unittest
from urllib.request import urlopen

from alpine_shearing_crew.cli import run_cli
from alpine_shearing_crew.http_api import ShearingHTTPRouter, create_http_server
from alpine_shearing_crew.pipeline import AlpineShearingPipeline


def _sample_payload() -> dict:
    path = Path(__file__).resolve().parents[1] / "sample_data" / "altai_ridge_camps.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "batch_key": "api-batch-01",
        "cutoff_week": data["cutoff_week"],
        "micro_batch_size": 3,
        "records": data["records"],
    }


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = AlpineShearingPipeline(db_path=":memory:")
        self.router = ShearingHTTPRouter(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_healthz_and_routes_endpoints(self) -> None:
        status_h, body_h = self.router.dispatch("GET", "/healthz")
        self.assertEqual(status_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["epoch_id"], 0)

        status_r, body_r = self.router.dispatch("GET", "/routes")
        self.assertEqual(status_r, 200)
        paths = {route["path"] for route in body_r["routes"]}
        self.assertIn("/api/v1/shearing/commit", paths)
        self.assertIn("/api/v1/shearing/epochs", paths)
        self.assertIn("/api/v1/shearing/rollback", paths)
        self.assertIn("/api/v1/shearing/retract", paths)

    def test_commit_epochs_rollback_and_retract_http_flow(self) -> None:
        payload = _sample_payload()
        raw = json.dumps(payload).encode("utf-8")

        st_c, res_c = self.router.dispatch("POST", "/api/v1/shearing/commit", raw)
        self.assertEqual(st_c, 200)
        self.assertEqual(res_c["receipt"]["committed_epoch"], 1)
        self.assertIn("ALT-BLZ", res_c["quarantined_camps"])

        st_e, res_e = self.router.dispatch("GET", "/api/v1/shearing/epochs")
        self.assertEqual(st_e, 200)
        self.assertEqual(res_e["live_head"]["epoch_id"], 1)
        self.assertEqual(len(res_e["epochs"]), 2)

        st_rb, res_rb = self.router.dispatch(
            "POST",
            "/api/v1/shearing/rollback",
            json.dumps({"target_epoch": 0, "reason": "test_rb"}).encode("utf-8"),
        )
        self.assertEqual(st_rb, 200)
        self.assertEqual(res_rb["target_epoch"], 0)
        self.assertEqual(res_rb["new_fence_generation"], 2)

        # Commit again under new generation, then retract
        payload2 = dict(payload, batch_key="api-batch-02")
        st_c2, _ = self.router.dispatch(
            "POST", "/api/v1/shearing/commit", json.dumps(payload2).encode("utf-8")
        )
        self.assertEqual(st_c2, 200)

        st_ret, res_ret = self.router.dispatch(
            "POST",
            "/api/v1/shearing/retract",
            json.dumps({"batch_key": "api-batch-02", "camp_id": "ALT-N02"}).encode("utf-8"),
        )
        self.assertEqual(st_ret, 200)
        self.assertEqual(res_ret["restored_epoch"], 0)
        self.assertEqual(res_ret["new_fence_generation"], 3)

    def test_stale_epoch_and_bad_requests_return_409_and_400(self) -> None:
        payload = _sample_payload()
        payload["expected_epoch"] = 99
        st_conflict, _ = self.router.dispatch(
            "POST", "/api/v1/shearing/commit", json.dumps(payload).encode("utf-8")
        )
        self.assertEqual(st_conflict, 409)

        st_bad, _ = self.router.dispatch("POST", "/api/v1/shearing/commit", b"{not-json")
        self.assertEqual(st_bad, 400)

        st_nf, _ = self.router.dispatch("GET", "/nonexistent")
        self.assertEqual(st_nf, 404)

    def test_ephemeral_localhost_http_server_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_cli_demo_returns_zero_and_valid_diagnostics(self) -> None:
        code, payload = run_cli(["demo"])
        self.assertEqual(code, 0)
        self.assertIsNotNone(payload)
        self.assertTrue(payload["parity_summary"]["passed"])
        self.assertEqual(payload["ledger_head"]["epoch_id"], 1)

    def test_cli_bench_outputs_throughput_p95_and_peak_memory(self) -> None:
        code, payload = run_cli(["bench", "--items", "48", "--batches", "3"])
        self.assertEqual(code, 0)
        self.assertIsNotNone(payload)
        self.assertEqual(payload["total_records"], 144)
        self.assertGreater(payload["throughput_records_per_sec"], 0.0)
        self.assertGreaterEqual(payload["p95_ms"], 0.0)
        self.assertGreater(payload["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_passes_all_checks(self) -> None:
        code, payload = run_cli(["fault-replay"])
        self.assertEqual(code, 0)
        self.assertIsNotNone(payload)
        self.assertTrue(payload["overall_passed"])
        self.assertTrue(payload["parity"]["passed"])
        self.assertTrue(payload["fault_replay"]["all_passed"])
        self.assertTrue(payload["memory_probe"]["linear_bound_passed"])


if __name__ == "__main__":
    unittest.main()
