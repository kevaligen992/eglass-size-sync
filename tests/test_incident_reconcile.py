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

from eglass_size_sync.cli import run_cli
from eglass_size_sync.http_api import create_server
from eglass_size_sync.mat_sampling.contracts import RawMatSample
from eglass_size_sync.pipeline import EglassSizeSyncPipeline
from eglass_size_sync.roving_store.contracts import (
    IdempotencyConflictError,
    ROLL_STATUS_RETRACTED,
    ROLL_STATUS_SUSPECTED,
)


def roll_samples(
    roll_index: int,
    roll_id: str,
    head: str,
    slots: int = 5,
    fault: bool = False,
) -> list[RawMatSample]:
    """构造卷级连贯的确定性采样：同一卷的槽位归属同一机头分片。"""
    out: list[RawMatSample] = []
    for slot in range(slots):
        if fault and slot == slots - 1:
            solids, speed, atomizer, oven_c, binder = 6.4, 24.0, 545.0, 270.0, 4.3
        else:
            solids = round(6.4 + 0.05 * slot, 5)
            speed = round(24.0 + 0.2 * slot, 5)
            atomizer = round(260.0 + 2.0 * slot, 5)
            oven_c = round(188.0 + 0.5 * slot, 5)
            binder = round(4.25 + 0.03 * slot, 5)
        out.append(
            RawMatSample(
                roll_id=roll_id, chopper_head=head, oven_zone="OV-Z1", slot_seq=slot,
                sample_ts_s=120.0 + roll_index * 10.0 + slot * 0.5,
                silane_solids_pct=solids, belt_speed_mpm=speed, atomizer_kpa=atomizer,
                oven_air_c=oven_c, binder_wt_pct=binder, basis_gsm=300.0,
                belt_occupied=True, is_pad=False, sample_weight=1.0,
                grade_code="standard_csm", shard_id=f"SH-{head}",
            )
        )
    return out


def all_samples(*groups: list[RawMatSample]) -> list[RawMatSample]:
    return [s for group in groups for s in group]


class TestRollScopedIncident(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmpdir.name) / "incident.sqlite3")
        self.pipe = EglassSizeSyncPipeline(db_path=self.db_path)
        self.rule = self.pipe.norm.get_rule("sizing-v2.4")
        self.ckpt = "CKPT-INC-TEST"

    def tearDown(self) -> None:
        if self.pipe is not None:
            self.pipe.close()
        self.tmpdir.cleanup()

    def _oracle(self, samples: list[RawMatSample]):
        return self.pipe._oracle_rerun(samples, self.rule)

    def test_roll_retraction_keeps_same_head_later_qualified_rolls(self) -> None:
        b1 = roll_samples(0, "RL-FAULT", "CH-A2", fault=True) + roll_samples(1, "RL-HEAD-A1", "CH-A1")
        r1 = self.pipe.align_batch(self.ckpt, "BATCH-001", b1, "sizing-v2.4", slice_size=8, expected_revision=0)
        b2 = (
            roll_samples(2, "RL-GOOD-2", "CH-A2")
            + roll_samples(3, "RL-GOOD-3", "CH-A2")
            + roll_samples(4, "RL-GOOD-4", "CH-A2")
        )
        r2 = self.pipe.align_batch(self.ckpt, "BATCH-002", b2, "sizing-v2.4", slice_size=8,
                                   expected_revision=r1.snapshot.revision)

        self.assertEqual(r2.snapshot.revision, 2)
        ret = self.pipe.retract_roll(
            self.ckpt, "RL-FAULT", expected_revision=r2.snapshot.revision,
            reason="first_roll_spray_fault",
        )

        entries = {e.roll_id: e for e in self.pipe.store.list_roll_entries(self.ckpt)}
        self.assertEqual(entries["RL-FAULT"].status, ROLL_STATUS_RETRACTED)
        for good in ("RL-GOOD-2", "RL-GOOD-3", "RL-GOOD-4"):
            self.assertEqual(entries[good].status, "active", f"{good} 不应被同机头首卷故障撤回误伤")
            self.assertGreater(entries[good].valid_count, 0)

        remaining = all_samples(b1, b2)
        remaining = [s for s in remaining if s.roll_id != "RL-FAULT"]
        oracle_stats, oracle_coeffs = self._oracle(remaining)
        self.assertEqual(ret.snapshot.canonical_xor_hex, oracle_stats.canonical_xor_hex)
        self.assertEqual(ret.snapshot.merged_stats.xtx_q, oracle_stats.xtx_q)
        self.assertEqual(ret.snapshot.merged_stats.xty_q, oracle_stats.xty_q)
        self.assertAlmostEqual(ret.snapshot.coefficients.bias, oracle_coeffs.bias, places=10)
        self.assertEqual(ret.new_revision, 3)
        self.assertIsNotNone(ret.statement)
        self.assertEqual(ret.statement.checkpoint_revision, ret.new_revision)
        self.assertEqual(ret.statement.canonical_xor_hex, ret.snapshot.canonical_xor_hex)

        detail = self.pipe.get_checkpoint_detail(self.ckpt)
        self.assertEqual(detail["checkpoint"]["revision"], 3)
        self.assertEqual(detail["statement"]["checkpoint_revision"], 3)

        # 重复撤回已撤回卷与分片路径语义一致：抛 KeyError（HTTP 映射 404）
        with self.assertRaises(KeyError):
            self.pipe.retract_roll(self.ckpt, "RL-FAULT", expected_revision=3)

    def test_suspect_rolls_stay_in_ledger_but_leave_statement(self) -> None:
        b1 = roll_samples(0, "RL-FAULT", "CH-A2", fault=True)
        b2 = roll_samples(2, "RL-GOOD", "CH-A2")
        b3 = roll_samples(5, "RL-SUSPECT-1", "CH-A2") + roll_samples(6, "RL-SUSPECT-2", "CH-A2") \
            + roll_samples(7, "RL-OTHER-HEAD", "CH-B1")
        r1 = self.pipe.align_batch(self.ckpt, "BATCH-001", b1, expected_revision=0)
        r2 = self.pipe.align_batch(self.ckpt, "BATCH-002", b2, expected_revision=r1.snapshot.revision)
        r3 = self.pipe.align_batch(self.ckpt, "BATCH-003", b3, expected_revision=r2.snapshot.revision)
        ret = self.pipe.retract_roll(self.ckpt, "RL-FAULT", expected_revision=r3.snapshot.revision)
        ledger_valid_after_retract = ret.snapshot.valid_samples

        m1 = self.pipe.mark_roll_suspect(self.ckpt, "RL-SUSPECT-1", expected_revision=ret.new_revision)
        m2 = self.pipe.mark_roll_suspect(self.ckpt, "RL-SUSPECT-2", expected_revision=m1.new_revision)

        # 疑似卷仍按时报数：台账合并样本数不因标记疑似而变化
        self.assertEqual(m2.snapshot.suspect_rolls, 2)
        self.assertEqual(m2.snapshot.valid_samples, ledger_valid_after_retract)
        self.assertEqual(m2.new_revision, ret.new_revision + 2)

        billable = [
            s for s in all_samples(b1, b2, b3)
            if s.roll_id not in ("RL-FAULT", "RL-SUSPECT-1", "RL-SUSPECT-2")
        ]
        oracle_stats, oracle_coeffs = self._oracle(billable)
        stmt = m2.statement
        self.assertIsNotNone(stmt)
        self.assertEqual(stmt.checkpoint_revision, m2.new_revision)
        self.assertEqual(stmt.canonical_xor_hex, oracle_stats.canonical_xor_hex)
        self.assertEqual(stmt.stats.xtx_q, oracle_stats.xtx_q)
        self.assertAlmostEqual(stmt.coefficients.bias, oracle_coeffs.bias, places=10)
        self.assertIn("RL-SUSPECT-1", stmt.excluded_roll_ids)
        self.assertIn("RL-SUSPECT-2", stmt.excluded_roll_ids)
        self.assertIn("RL-GOOD", stmt.included_roll_ids)
        self.assertNotIn("RL-SUSPECT-1", stmt.included_roll_ids)
        self.assertGreater(stmt.reconciliation["valid_samples"], 0)

        # 复核解除一卷后重新进入对账单
        cleared = self.pipe.clear_roll_suspect(self.ckpt, "RL-SUSPECT-1", expected_revision=m2.new_revision)
        self.assertIn("RL-SUSPECT-1", cleared.statement.included_roll_ids)
        self.assertIn("RL-SUSPECT-2", cleared.statement.excluded_roll_ids)

    def test_verification_history_and_statements_survive_reopen(self) -> None:
        samples = roll_samples(0, "RL-PERSIST", "CH-A1")
        res = self.pipe.align_batch(self.ckpt, "BATCH-HIST", samples, expected_revision=0)
        self.assertIsNotNone(res.verification_id)
        self.pipe.close()
        self.pipe = None

        pipe2 = EglassSizeSyncPipeline(db_path=self.db_path)
        try:
            verifs = pipe2.list_verifications(batch_id="BATCH-HIST")
            self.assertEqual(len(verifs), 1)
            self.assertEqual(verifs[0].verification_id, res.verification_id)
            self.assertGreater(verifs[0].reconciliation["valid_samples"], 0)
            self.assertEqual(pipe2.get_verification(res.verification_id).batch_id, "BATCH-HIST")

            statements = pipe2.list_statements(self.ckpt)
            self.assertEqual(len(statements), 1)
            self.assertEqual(statements[0].checkpoint_revision, 1)

            detail = pipe2.get_checkpoint_detail(self.ckpt)
            self.assertEqual(detail["checkpoint"]["revision"], 1)
            self.assertEqual(detail["statement"]["checkpoint_revision"], 1)
            self.assertEqual(len(detail["rolls"]), 1)
            self.assertIsNotNone(detail["latest_verification"])
        finally:
            pipe2.close()

    def test_original_batch_supplement_and_batch_recompute_equivalence(self) -> None:
        b1 = roll_samples(0, "RL-BASE-1", "CH-A2")
        r1 = self.pipe.align_batch(self.ckpt, "BATCH-SUP", b1, expected_revision=0)

        extra = roll_samples(9, "RL-SUP-1", "CH-A2") + roll_samples(10, "RL-SUP-2", "CH-A2")
        supp = self.pipe.supplement_batch(
            self.ckpt, "BATCH-SUP", extra, expected_revision=r1.snapshot.revision)
        self.assertTrue(supp.receipt.supplement)
        self.assertEqual(supp.receipt.supplement_seq, 1)
        self.assertEqual(supp.snapshot.revision, 2)
        entries = {e.roll_id: e.status for e in self.pipe.store.list_roll_entries(self.ckpt)}
        self.assertEqual(entries["RL-SUP-1"], "active")
        self.assertEqual(entries["RL-SUP-2"], "active")

        # 同载荷补报幂等；异载荷且未显式补报仍判冲突
        dup = self.pipe.align_batch(self.ckpt, "BATCH-SUP", extra)
        self.assertTrue(dup.receipt.was_duplicate)
        self.assertEqual(dup.snapshot.revision, 2)
        with self.assertRaises(IdempotencyConflictError):
            self.pipe.align_batch(self.ckpt, "BATCH-SUP", extra[:2])

        report = self.pipe.recompute_batch("BATCH-SUP", raw_verify=True)
        self.assertTrue(report.matched)
        self.assertTrue(report.stats_identical)
        self.assertEqual(report.stored_canonical_xor_hex, report.rerun_canonical_xor_hex)
        self.assertEqual(report.max_coeff_diff, 0.0)

        all_recalc = self.pipe.recalculate_batches(checkpoint_id=self.ckpt, raw_verify=True)
        self.assertTrue(all_recalc["all_matched"])
        self.assertEqual(all_recalc["batch_count"], 1)

        ckpt_recalc = self.pipe.recalculate_checkpoint(self.ckpt)
        self.assertEqual(ckpt_recalc["canonical_xor_hex"], supp.snapshot.canonical_xor_hex)
        self.assertLessEqual(ckpt_recalc["elapsed_ms"], 1000.0)

    def test_incident_replay_cli_all_checks_and_budget(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = run_cli(["incident-replay"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["all_passed"], msg=json.dumps(data["checks"], ensure_ascii=False))
        for key in (
            "roll_scoped_retract_keeps_same_head_good_rolls",
            "roll_retract_matches_valid_roll_rerun",
            "suspect_rolls_kept_in_ledger_excluded_from_statement",
            "verification_history_recoverable",
            "original_batch_supplement_accepted",
            "batch_recalc_matches_then_valid_rerun",
            "concurrent_supplement_retract_no_errors",
            "concurrent_ledger_statement_same_version",
            "recalc_within_2x_retract_time",
            "recalc_within_2x_retract_memory",
        ):
            self.assertTrue(data["checks"][key], msg=key)


class TestIncidentHttpConcurrency(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmpdir.name) / "incident_http.sqlite3")
        self.server = create_server(host="127.0.0.1", port=0, db_path=self.db_path)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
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
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def _roll_payload(self, roll_id: str, head: str = "CH-C1", slots: int = 4) -> list[dict]:
        return [s.to_dict() for s in roll_samples(1, roll_id, head, slots=slots)]

    def test_http_new_routes_suspect_statement_verification_recompute(self) -> None:
        ckpt = "CKPT-HTTP-INC"
        code, aligned = self._http_json("POST", "/fibermat/batches/align", {
            "checkpoint_id": ckpt, "batch_id": "B-HTTP-01", "rule_version": "sizing-v2.4",
            "expected_revision": 0,
            "samples": self._roll_payload("RL-H1", "CH-A2") + self._roll_payload("RL-H2", "CH-A2"),
        })
        self.assertEqual(code, 200, aligned)
        self.assertEqual(aligned["checkpoint"]["revision"], 1)
        self.assertIn("statement", aligned)
        self.assertEqual(aligned["statement"]["checkpoint_revision"], 1)

        code, marked = self._http_json("POST", "/fibermat/rolls/mark-suspect", {
            "checkpoint_id": ckpt, "roll_id": "RL-H1", "reason": "scope_unclear",
            "expected_revision": 1,
        })
        self.assertEqual(code, 200, marked)
        self.assertEqual(marked["new_revision"], 2)
        self.assertIn("RL-H1", marked["statement"]["suspect_roll_ids"])
        self.assertNotIn("RL-H1", marked["statement"]["included_roll_ids"])
        # 台账快照仍包含该卷样本数（标记疑似不撤回）
        self.assertEqual(marked["snapshot"]["suspect_rolls"], 1)

        code, detail = self._http_json("GET", f"/fibermat/checkpoints?checkpoint_id={ckpt}")
        self.assertEqual(code, 200)
        self.assertEqual(detail["checkpoint"]["revision"], 2)
        self.assertEqual(detail["statement"]["checkpoint_revision"], 2)
        self.assertTrue(any(r["roll_id"] == "RL-H1" and r["status"] == ROLL_STATUS_SUSPECTED for r in detail["rolls"]))

        code, verifs = self._http_json("GET", "/fibermat/verifications?batch_id=B-HTTP-01")
        self.assertEqual(code, 200)
        self.assertGreaterEqual(len(verifs["verifications"]), 1)
        self.assertIn("reconciliation", verifs["verifications"][0])

        code, stmts = self._http_json("GET", f"/fibermat/statements?checkpoint_id={ckpt}")
        self.assertEqual(code, 200)
        self.assertEqual([s["checkpoint_revision"] for s in stmts["statements"]], [1, 2])

        code, rec = self._http_json("POST", "/fibermat/batches/recompute", {"batch_id": "B-HTTP-01", "raw_verify": True})
        self.assertEqual(code, 200, rec)
        self.assertTrue(rec["recompute"]["matched"])

        # 错误映射
        code404, missing = self._http_json("POST", "/fibermat/rolls/retract", {
            "checkpoint_id": ckpt, "roll_id": "RL-NOPE",
        })
        self.assertEqual(code404, 404, missing)
        code400, bad = self._http_json("POST", "/fibermat/rolls/disposition", {
            "checkpoint_id": ckpt, "roll_id": "RL-H2",
        })
        self.assertEqual(code400, 400, bad)

    def test_http_concurrent_supplement_and_retract_agree_on_version(self) -> None:
        ckpt = "CKPT-CONC-HTTP"
        initial = []
        for i in range(8):
            initial.extend(self._roll_payload(f"CC-{i + 1:02d}", "CH-C1"))
        code, aligned = self._http_json("POST", "/fibermat/batches/align", {
            "checkpoint_id": ckpt, "batch_id": "B-CONC", "rule_version": "sizing-v2.4",
            "expected_revision": 0, "samples": initial,
        })
        self.assertEqual(code, 200, aligned)

        errors: list[str] = []
        mismatches: list[tuple[int, int]] = []
        stop_reader = threading.Event()

        def reader() -> None:
            while not stop_reader.is_set():
                code, detail = self._http_json("GET", f"/fibermat/checkpoints?checkpoint_id={ckpt}")
                if code == 200 and detail.get("statement"):
                    if detail["checkpoint"]["revision"] != detail["statement"]["checkpoint_revision"]:
                        mismatches.append((detail["checkpoint"]["revision"], detail["statement"]["checkpoint_revision"]))

        def supplement_worker(idx: int) -> None:
            try:
                payload = {
                    "checkpoint_id": ckpt, "batch_id": "B-CONC",
                    "rule_version": "sizing-v2.4",
                    "samples": self._roll_payload(f"CS-SUP-{idx}-A", "CH-C1", slots=3)
                             + self._roll_payload(f"CS-SUP-{idx}-B", "CH-C1", slots=3),
                }
                code, body = self._http_json("POST", "/fibermat/batches/supplement", payload)
                if code != 200:
                    errors.append(f"supplement-{idx}: {code} {body}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"supplement-{idx}: {exc!r}")

        def retract_worker(idx: int) -> None:
            try:
                code, body = self._http_json("POST", "/fibermat/rolls/retract", {
                    "checkpoint_id": ckpt, "roll_id": f"CC-{idx + 1:02d}", "reason": "http_concurrency",
                })
                if code != 200:
                    errors.append(f"retract-{idx}: {code} {body}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"retract-{idx}: {exc!r}")

        reader_thread = threading.Thread(target=reader, daemon=True)
        workers = [threading.Thread(target=supplement_worker, args=(i,)) for i in range(4)]
        workers += [threading.Thread(target=retract_worker, args=(i,)) for i in range(4)]
        reader_thread.start()
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=30)
        stop_reader.set()
        reader_thread.join(timeout=5)

        self.assertEqual(errors, [], msg="; ".join(errors))
        self.assertEqual(mismatches, [])

        code, detail = self._http_json("GET", f"/fibermat/checkpoints?checkpoint_id={ckpt}")
        self.assertEqual(code, 200, detail)
        self.assertEqual(detail["checkpoint"]["revision"], 9)
        self.assertEqual(detail["statement"]["checkpoint_revision"], 9)
        self.assertEqual(len(detail["rolls"]), 16)
        self.assertEqual(sum(1 for r in detail["rolls"] if r["status"] == ROLL_STATUS_RETRACTED), 4)


if __name__ == "__main__":
    unittest.main()
