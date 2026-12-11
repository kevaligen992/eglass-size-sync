from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from typing import Sequence

from eglass_size_sync.http_api import create_server
from eglass_size_sync.pipeline import EglassSizeSyncPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eglass-size-sync",
        description="无碱玻纤短切毡浸润剂固着量微批分片聚合与批不变计算 CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="运行端到端施胶批次对齐、五态对拍与迟到撤回演示")
    p_demo.add_argument("--db", default=":memory:", help="SQLite 状态库路径（默认 :memory:）")

    p_bench = sub.add_parser("bench", help="运行线性吞吐、P95 延迟与 tracemalloc 峰值内存基准")
    p_bench.add_argument("--rolls", type=int, default=400, help="生成玻纤毡卷数（每卷 5 槽位）")
    p_bench.add_argument("--slice-size", type=int, default=32, help="微批切分大小")
    p_bench.add_argument("--rule", default=None, help="指定施胶规则版本")

    p_fault = sub.add_parser("fault-replay", help="回放空网带掩码、大偏移抵消、幂等冲突、乐观锁与撤回故障场景")
    p_fault.add_argument("--db", default=":memory:", help="SQLite 状态库路径（默认 :memory:）")

    p_serve = sub.add_parser("serve", help="启动标准库多线程 HTTP API 服务")
    p_serve.add_argument("--host", default="0.0.0.0", help="监听主机地址")
    p_serve.add_argument("--port", type=int, default=8080, help="监听端口")
    p_serve.add_argument(
        "--db",
        default=os.environ.get("EGLASS_DB_PATH", ":memory:"),
        help="SQLite WAL 持久化路径",
    )
    return parser


def _print_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        pipe = EglassSizeSyncPipeline(db_path=args.db)
        try:
            _print_json(pipe.run_demo())
        finally:
            pipe.close()
        return 0

    if args.command == "bench":
        pipe = EglassSizeSyncPipeline(db_path=":memory:")
        try:
            report = pipe.run_bench(
                rolls=args.rolls,
                slice_size=args.slice_size,
                rule_version=args.rule,
            )
            _print_json(report.to_dict())
            return 0 if report.equivalence_passed else 2
        finally:
            pipe.close()

    if args.command == "fault-replay":
        pipe = EglassSizeSyncPipeline(db_path=args.db)
        try:
            result = pipe.run_fault_replay()
            _print_json(result)
            return 0 if result["all_passed"] else 2
        finally:
            pipe.close()

    if args.command == "serve":
        server = create_server(host=args.host, port=args.port, db_path=args.db)

        def _handle_stop(signum: int, _frame: object) -> None:
            raise KeyboardInterrupt(f"Received signal {signum}")

        signal.signal(signal.SIGTERM, _handle_stop)
        try:
            print(
                json.dumps(
                    {
                        "event": "server_started",
                        "host": args.host,
                        "port": args.port,
                        "db": args.db,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            server.server_close()
            server.pipeline.close()
        return 0

    parser.error(f"Unsupported command: {args.command}")
    return 2


def main() -> None:
    sys.exit(run_cli())
