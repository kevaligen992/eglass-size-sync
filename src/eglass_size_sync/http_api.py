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
    {"method": "POST", "path": "/fibermat/batches/align", "summary": "提交短切毡施胶批次并完成分片聚合与检查点落盘"},
    {"method": "GET", "path": "/fibermat/checkpoints", "summary": "查询全部检查点或按 checkpoint_id 查询单检查点快照"},
    {"method": "POST", "path": "/fibermat/shards/retract", "summary": "撤回迟到或异常短切机头分片并重算回滚快照"},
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
        if path == "/healthz":
            self._send_json(HTTPStatus.OK, {"status": "ok", "service": "eglass_size_sync", "journal_mode": self.server.pipeline.store.journal_mode(), "rules": self.server.pipeline.norm.list_rule_versions()})
            return
        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_MANIFEST)})
            return
        if path == "/fibermat/checkpoints":
            ckpt_ids = query.get("checkpoint_id")
            if ckpt_ids:
                snap = self.server.pipeline.store.get_checkpoint(ckpt_ids[0])
                if snap is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Checkpoint not found: {ckpt_ids[0]}"})
                    return
                shards = self.server.pipeline.store.list_shard_entries(ckpt_ids[0])
                self._send_json(HTTPStatus.OK, {
                    "checkpoint": snap.to_summary_dict(),
                    "shards": [{"shard_id": s.shard_id, "batch_id": s.batch_id, "status": s.status, "valid_count": s.valid_count, "retracted_at": s.retracted_at} for s in shards],
                })
                return
            self._send_json(HTTPStatus.OK, {"checkpoints": [c.to_summary_dict() for c in self.server.pipeline.store.list_checkpoints()]})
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
            elif path == "/fibermat/shards/retract":
                self._handle_retract(body)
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

    def _handle_align(self, body: dict[str, Any]) -> None:
        ckpt_id = str(body.get("checkpoint_id", "")).strip()
        batch_id = str(body.get("batch_id", "")).strip()
        raw_samples = body.get("samples")
        if not ckpt_id or not batch_id or not isinstance(raw_samples, list):
            raise ValueError("checkpoint_id, batch_id and samples[] are required")
        samples = [RawMatSample.from_dict(item) for item in raw_samples]
        exp_rev = int(body["expected_revision"]) if body.get("expected_revision") is not None else None
        resp = self.server.pipeline.align_batch(
            ckpt_id, batch_id, samples, str(body["rule_version"]) if body.get("rule_version") else None, int(body.get("slice_size", 16)), exp_rev
        )
        self._send_json(HTTPStatus.OK, resp.to_dict())

    def _handle_retract(self, body: dict[str, Any]) -> None:
        ckpt_id = str(body.get("checkpoint_id", "")).strip()
        shard_id = str(body.get("shard_id", "")).strip()
        if not ckpt_id or not shard_id:
            raise ValueError("checkpoint_id and shard_id are required")
        exp_rev = int(body["expected_revision"]) if body.get("expected_revision") is not None else None
        res = self.server.pipeline.retract_shard(ckpt_id, shard_id, exp_rev, str(body.get("reason", "late_chopper_retraction")))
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
