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

    p_incident = sub.add_parser(
        "incident-replay",
        help="回放首卷喷雾故障卷级撤回、疑似坏卷对账单隔离、旧批次核验回查、原批号补报与并发同版一致性",
    )
    p_incident.add_argument("--db", default=":memory:", help="SQLite 状态库路径（默认 :memory:）")

    p_recalc = sub.add_parser("recalc", help="按当时有效卷重算批次/检查点并输出等价性与耗时内存报告")
    p_recalc.add_argument("--db", default=":memory:", help="SQLite 状态库路径（默认 :memory:）")
    p_recalc.add_argument("--checkpoint", default=None, help="仅重算指定检查点；缺省重算全部检查点的批次")
    p_recalc.add_argument("--batch", default=None, help="仅重算指定批次（输出单批次报告）")
    p_recalc.add_argument("--raw-verify", action="store_true", help="对持久化采样做全链重跑逐整数对拍（较慢）")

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

    if args.command == "incident-replay":
        pipe = EglassSizeSyncPipeline(db_path=args.db)
        try:
            result = pipe.run_incident_replay()
            _print_json(result)
            return 0 if result["all_passed"] else 2
        finally:
            pipe.close()

    if args.command == "recalc":
        pipe = EglassSizeSyncPipeline(db_path=args.db)
        try:
            if args.batch:
                report = pipe.recompute_batch(args.batch, raw_verify=args.raw_verify)
                _print_json({"recompute": report.to_dict()})
                return 0 if report.matched else 2
            result = pipe.recalculate_batches(checkpoint_id=args.checkpoint, raw_verify=args.raw_verify)
            _print_json(result)
            return 0 if result["all_matched"] else 2
        except KeyError as exc:
            _print_json({"error": str(exc)})
            return 1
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
