from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from eglass_size_sync.binder_norm.contracts import NormRuleSpec
from eglass_size_sync.coat_accum.contracts import VersionLockError
from eglass_size_sync.mat_sampling.contracts import RawMatSample
from eglass_size_sync.pipeline import EglassSizeSyncPipeline
from eglass_size_sync.roving_store.contracts import IdempotencyConflictError, OptimisticLockError

ROUTE_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "服务存活与 SQLite WAL 状态检查"},
    {"method": "GET", "path": "/routes", "summary": "列出全部浸润剂固着量聚合 API 路由"},
    {"method": "POST", "path": "/fibermat/batches/align", "summary": "提交短切毡施胶批次并完成分片聚合与检查点落盘（支持 supplement 原批号补报）"},
    {"method": "POST", "path": "/fibermat/batches/supplement", "summary": "以原始批号补报迟到/漏报卷，追加卷级台账并推进同版检查点"},
    {"method": "POST", "path": "/fibermat/batches/recompute", "summary": "按当时有效卷重算批次/检查点并返回等价性与耗时内存报告"},
    {"method": "GET", "path": "/fibermat/checkpoints", "summary": "查询全部检查点或按 checkpoint_id 查询台账、卷台账与同版对账单详情"},
    {"method": "POST", "path": "/fibermat/shards/retract", "summary": "撤回迟到或异常短切机头分片并重算回滚快照（可按 batch_id 限定）"},
    {"method": "POST", "path": "/fibermat/rolls/retract", "summary": "按卷撤回故障样本，仅移除目标卷，保留同一机头后续合格卷"},
    {"method": "POST", "path": "/fibermat/rolls/disposition", "summary": "设置卷处置状态（suspected/cleared/active/retracted），台账与对账单同版提交"},
    {"method": "POST", "path": "/fibermat/rolls/mark-suspect", "summary": "标记疑似坏卷：仍计入台账报数但排除出对账单"},
    {"method": "POST", "path": "/fibermat/rolls/clear", "summary": "复核合格解除疑似，重新纳入对账单"},
    {"method": "GET", "path": "/fibermat/verifications", "summary": "回查批次各次核验（残差对账/重算）结果"},
    {"method": "GET", "path": "/fibermat/statements", "summary": "查询检查点各修订版对账单（口径排除疑似/撤回卷）"},
    {"method": "POST", "path": "/fibermat/rules", "summary": "注册或乐观锁更新施胶工艺特征缩放与岭回归规则版本"},
)


class EglassHTTPServer(ThreadingHTTPServer):
    """绑定 EglassSizeSyncPipeline 实例的多线程标准库 HTTP 服务。"""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], pipeline: EglassSizeSyncPipeline) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, EglassRequestHandler)


class EglassRequestHandler(BaseHTTPRequestHandler):
    """无碱玻纤短切毡浸润剂固着量聚合 HTTP 处理器。"""

    server: EglassHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        parsed = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path, query = parsed.path, parse_qs(parsed.query)
        try:
            self._route_get(path, query)
        except (IdempotencyConflictError, OptimisticLockError) as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except (ValueError, VersionLockError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def _route_get(self, path: str, query: dict[str, list[str]]) -> None:
        if path == "/healthz":
            self._send_json(HTTPStatus.OK, {"status": "ok", "service": "eglass_size_sync", "journal_mode": self.server.pipeline.store.journal_mode(), "rules": self.server.pipeline.norm.list_rule_versions()})
            return
        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_MANIFEST)})
            return
        if path == "/fibermat/checkpoints":
            ckpt_ids = query.get("checkpoint_id")
            if ckpt_ids:
                detail = self.server.pipeline.get_checkpoint_detail(ckpt_ids[0])
                if detail is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Checkpoint not found: {ckpt_ids[0]}"})
                    return
                self._send_json(HTTPStatus.OK, detail)
                return
            self._send_json(HTTPStatus.OK, {"checkpoints": [c.to_summary_dict() for c in self.server.pipeline.store.list_checkpoints()]})
            return
        if path == "/fibermat/verifications":
            verification_id = query.get("verification_id", [None])[0]
            if verification_id:
                record = self.server.pipeline.get_verification(verification_id)
                if record is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Verification not found: {verification_id}"})
                    return
                self._send_json(HTTPStatus.OK, {"verification": record.to_dict()})
                return
            batch_id = query.get("batch_id", [None])[0]
            checkpoint_id = query.get("checkpoint_id", [None])[0]
            records = self.server.pipeline.list_verifications(batch_id=batch_id, checkpoint_id=checkpoint_id)
            self._send_json(HTTPStatus.OK, {"verifications": [r.to_dict() for r in records]})
            return
        if path == "/fibermat/statements":
            checkpoint_id = query.get("checkpoint_id", [None])[0]
            if not checkpoint_id:
                raise ValueError("checkpoint_id query parameter is required")
            revision_raw = query.get("revision", [None])[0]
            revision = int(revision_raw) if revision_raw is not None else None
            if revision is not None:
                statement = self.server.pipeline.get_statement(checkpoint_id, revision)
                if statement is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {
                        "error": f"Statement not found: {checkpoint_id}@r{revision}"})
                    return
                self._send_json(HTTPStatus.OK, {"statement": statement.to_dict()})
                return
            statements = self.server.pipeline.list_statements(checkpoint_id)
            latest = statements[-1].to_dict() if statements else None
            self._send_json(HTTPStatus.OK, {"checkpoint_id": checkpoint_id, "statements": [s.to_dict() for s in statements], "latest": latest})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"})
            return
        try:
            if path == "/fibermat/batches/align":
                self._handle_align(body)
            elif path == "/fibermat/batches/supplement":
                self._handle_align(body, force_supplement=True)
            elif path == "/fibermat/batches/recompute":
                self._handle_recompute(body)
            elif path == "/fibermat/shards/retract":
                self._handle_retract(body)
            elif path == "/fibermat/rolls/retract":
                self._handle_roll_retract(body)
            elif path == "/fibermat/rolls/disposition":
                self._handle_roll_disposition(body)
            elif path == "/fibermat/rolls/mark-suspect":
                self._handle_roll_disposition(body, forced_status="suspected")
            elif path == "/fibermat/rolls/clear":
                self._handle_roll_disposition(body, forced_status="cleared")
            elif path == "/fibermat/rules":
                self._handle_upsert_rule(body)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except (IdempotencyConflictError, OptimisticLockError) as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except (ValueError, VersionLockError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    def _handle_align(self, body: dict[str, Any], force_supplement: bool = False) -> None:
        ckpt_id = str(body.get("checkpoint_id", "")).strip()
        batch_id = str(body.get("batch_id", "")).strip()
        raw_samples = body.get("samples")
        if not ckpt_id or not batch_id or not isinstance(raw_samples, list):
            raise ValueError("checkpoint_id, batch_id and samples[] are required")
        samples = [RawMatSample.from_dict(item) for item in raw_samples]
        exp_rev = int(body["expected_revision"]) if body.get("expected_revision") is not None else None
        supplement = force_supplement or bool(body.get("supplement", False)) or bool(body.get("is_supplement", False))
        resp = self.server.pipeline.align_batch(
            ckpt_id, batch_id, samples, str(body["rule_version"]) if body.get("rule_version") else None,
            int(body.get("slice_size", 16)), exp_rev, supplement=supplement,
        )
        self._send_json(HTTPStatus.OK, resp.to_dict())

    def _handle_recompute(self, body: dict[str, Any]) -> None:
        raw_verify = bool(body.get("raw_verify", True))
        batch_id = body.get("batch_id")
        if batch_id:
            report = self.server.pipeline.recompute_batch(str(batch_id), raw_verify=raw_verify)
            self._send_json(HTTPStatus.OK, {"recompute": report.to_dict()})
            return
        checkpoint_id = str(body["checkpoint_id"]) if body.get("checkpoint_id") else None
        if body.get("scope") == "checkpoint_view" or (checkpoint_id and body.get("scope") == "checkpoint"):
            report = self.server.pipeline.recalculate_checkpoint(checkpoint_id)
            self._send_json(HTTPStatus.OK, {"recompute": report})
            return
        result = self.server.pipeline.recalculate_batches(checkpoint_id=checkpoint_id, raw_verify=raw_verify)
        self._send_json(HTTPStatus.OK, result)

    def _handle_retract(self, body: dict[str, Any]) -> None:
        ckpt_id = str(body.get("checkpoint_id", "")).strip()
        shard_id = str(body.get("shard_id", "")).strip()
        if not ckpt_id or not shard_id:
            raise ValueError("checkpoint_id and shard_id are required")
        exp_rev = int(body["expected_revision"]) if body.get("expected_revision") is not None else None
        batch_id = str(body["batch_id"]).strip() if body.get("batch_id") else None
        res = self.server.pipeline.retract_shard(
            ckpt_id, shard_id, exp_rev, str(body.get("reason", "late_chopper_retraction")), batch_id)
        self._send_json(HTTPStatus.OK, res.to_dict())

    def _handle_roll_retract(self, body: dict[str, Any]) -> None:
        ckpt_id = str(body.get("checkpoint_id", "")).strip()
        roll_id = str(body.get("roll_id", "")).strip()
        if not ckpt_id or not roll_id:
            raise ValueError("checkpoint_id and roll_id are required")
        exp_rev = int(body["expected_revision"]) if body.get("expected_revision") is not None else None
        batch_id = str(body["batch_id"]).strip() if body.get("batch_id") else None
        res = self.server.pipeline.retract_roll(
            ckpt_id, roll_id, exp_rev, str(body.get("reason", "roll_spray_fault_retraction")), batch_id)
        self._send_json(HTTPStatus.OK, res.to_dict())

    def _handle_roll_disposition(self, body: dict[str, Any], forced_status: str | None = None) -> None:
        ckpt_id = str(body.get("checkpoint_id", "")).strip()
        roll_id = str(body.get("roll_id", "")).strip()
        if not ckpt_id or not roll_id:
            raise ValueError("checkpoint_id and roll_id are required")
        status = forced_status or str(body.get("status", "")).strip()
        action = str(body.get("action", "")).strip()
        action_status = {
            "mark_suspected": "suspected", "mark_suspect": "suspected", "quarantine": "suspected",
            "clear_suspected": "cleared", "clear": "cleared", "release": "cleared",
            "restore_active": "active", "retract_roll": "retracted", "retract": "retracted",
        }
        if not status and action:
            status = action_status.get(action, "")
        if not status:
            raise ValueError("status (suspected/cleared/active/retracted) or action is required")
        exp_rev = int(body["expected_revision"]) if body.get("expected_revision") is not None else None
        batch_id = str(body["batch_id"]).strip() if body.get("batch_id") else None
        reason = str(body.get("reason", f"roll_disposition_{status}"))
        if status == "retracted":
            res = self.server.pipeline.retract_roll(ckpt_id, roll_id, exp_rev, reason, batch_id)
        else:
            res = self.server.pipeline.set_roll_disposition(ckpt_id, roll_id, status, exp_rev, reason, batch_id)
        self._send_json(HTTPStatus.OK, res.to_dict())

    def _handle_upsert_rule(self, body: dict[str, Any]) -> None:
        rule_version = str(body.get("rule_version", "")).strip()
        if not rule_version:
            raise ValueError("rule_version is required")
        spec_payload = body["spec"] if isinstance(body.get("spec"), dict) else body
        exp_rev = int(body["expected_revision"]) if body.get("expected_revision") is not None else None
        saved = self.server.pipeline.register_rule(NormRuleSpec.from_dict(rule_version, spec_payload), expected_revision=exp_rev)
        self._send_json(HTTPStatus.OK, saved.to_dict())


def create_server(host: str = "127.0.0.1", port: int = 8080, db_path: str = ":memory:") -> EglassHTTPServer:
    return EglassHTTPServer((host, port), EglassSizeSyncPipeline(db_path=db_path))
