from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
import urllib.request

from eglass_size_sync.adhesion_audit.service import AdhesionAuditService
from eglass_size_sync.cli import run_cli
from eglass_size_sync.http_api import create_server


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmpdir.name) / "api_test.sqlite3")
        self.server = create_server(host="127.0.0.1", port=0, db_path=self.db_path)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.01},
            daemon=True,
        )
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.pipeline.close()
        self.thread.join(timeout=2)
        self.tmpdir.cleanup()

    def _http_json(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = None
        headers = {}
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_healthz_and_routes_endpoints(self) -> None:
        code, health = self._http_json("GET", "/healthz")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["journal_mode"].lower(), "wal")

        code_r, routes = self._http_json("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/fibermat/batches/align", paths)
        self.assertIn("/fibermat/checkpoints", paths)
        self.assertIn("/fibermat/shards/retract", paths)
        self.assertIn("/fibermat/rules", paths)

    def test_align_checkpoint_query_and_retract_end_to_end(self) -> None:
        samples = AdhesionAuditService.generate_synthetic_rolls(rolls=10, slots_per_roll=4, seed=1411)
        payload = {
            "checkpoint_id": "CKPT-HTTP-1",
            "batch_id": "BATCH-HTTP-01",
            "rule_version": "sizing-v2.4",
            "slice_size": 8,
            "expected_revision": 0,
            "samples": [s.to_dict() for s in samples],
        }
        code, aligned = self._http_json("POST", "/fibermat/batches/align", payload)
        self.assertEqual(code, 200)
        self.assertFalse(aligned["receipt"]["was_duplicate"])
        self.assertEqual(aligned["checkpoint"]["revision"], 1)

        # 重复幂等提交不重复计数
        code_dup, aligned_dup = self._http_json("POST", "/fibermat/batches/align", payload)
        self.assertEqual(code_dup, 200)
        self.assertTrue(aligned_dup["receipt"]["was_duplicate"])
        self.assertEqual(aligned_dup["checkpoint"]["valid_samples"], aligned["checkpoint"]["valid_samples"])

        # 查询全部检查点与单检查点分片台账
        code_list, all_ckpts = self._http_json("GET", "/fibermat/checkpoints")
        self.assertEqual(code_list, 200)
        self.assertEqual(len(all_ckpts["checkpoints"]), 1)

        code_one, detail = self._http_json("GET", "/fibermat/checkpoints?checkpoint_id=CKPT-HTTP-1")
        self.assertEqual(code_one, 200)
        self.assertGreaterEqual(len(detail["shards"]), 2)

        # 撤回迟到分片
        code_ret, retracted = self._http_json(
            "POST",
            "/fibermat/shards/retract",
            {
                "checkpoint_id": "CKPT-HTTP-1",
                "shard_id": "SH-CH-B2",
                "expected_revision": 1,
                "reason": "http_late_retract",
            },
        )
        self.assertEqual(code_ret, 200)
        self.assertEqual(retracted["new_revision"], 2)
        self.assertLess(
            retracted["snapshot"]["valid_samples"],
            aligned["checkpoint"]["valid_samples"],
        )

    def test_http_conflict_on_idempotency_and_optimistic_lock(self) -> None:
        samples = AdhesionAuditService.generate_synthetic_rolls(rolls=6, slots_per_roll=4, seed=55)
        self._http_json(
            "POST",
            "/fibermat/batches/align",
            {
                "checkpoint_id": "CKPT-CONF",
                "batch_id": "BATCH-C1",
                "samples": [s.to_dict() for s in samples],
            },
        )
        code_idem, _ = self._http_json(
            "POST",
            "/fibermat/batches/align",
            {
                "checkpoint_id": "CKPT-CONF",
                "batch_id": "BATCH-C1",
                "samples": [s.to_dict() for s in samples[:6]],
            },
        )
        self.assertEqual(code_idem, 409)

        code_lock, _ = self._http_json(
            "POST",
            "/fibermat/batches/align",
            {
                "checkpoint_id": "CKPT-CONF",
                "batch_id": "BATCH-C2",
                "expected_revision": 0,
                "samples": [s.to_dict() for s in samples[:4]],
            },
        )
        self.assertEqual(code_lock, 409)

    def test_http_rules_registration_and_optimistic_update(self) -> None:
        rule_body = {
            "rule_version": "sizing-v4.1",
            "expected_revision": 0,
            "spec": {
                "feature_means": [6.8, 21.0, 275.0, 192.0],
                "feature_stds": [0.9, 3.0, 25.0, 9.0],
                "ridge_lambda": 0.18,
                "learning_rate": 0.07,
                "grad_clip_norm": 2.2,
                "target_binder_wt_pct": 4.8,
                "init_weights": [0.45, -0.2, 0.29, -0.12],
                "init_bias": 4.75,
            },
        }
        code1, saved = self._http_json("POST", "/fibermat/rules", rule_body)
        self.assertEqual(code1, 200)
        self.assertEqual(saved["revision"], 1)

        code_conflict, _ = self._http_json("POST", "/fibermat/rules", rule_body)
        self.assertEqual(code_conflict, 409)

    def test_cli_demo_command(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["five_state_equivalence"]["passed"])
        self.assertEqual(data["retraction"]["new_revision"], 2)

    def test_cli_bench_command(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["bench", "--rolls", "80", "--slice-size", "20"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["rolls"], 80)
        self.assertTrue(data["equivalence_passed"])
        self.assertGreater(data["peak_kb"], 0.0)

    def test_cli_fault_replay_command(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["fault-replay"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["all_passed"])
        self.assertTrue(data["late_shard_rollback_exact"])


if __name__ == "__main__":
    unittest.main()
