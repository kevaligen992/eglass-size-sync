from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Sequence

from eglass_size_sync.binder_norm.contracts import NormRuleSpec
from eglass_size_sync.chopper_sum.contracts import ShardSufficientStats
from eglass_size_sync.chopper_sum.service import ChopperSumService
from eglass_size_sync.coat_accum.contracts import AlignmentCoefficients, CoatAccumState
from eglass_size_sync.coat_accum.service import CoatAccumService

from .contracts import (
    BatchReceipt, CheckpointSnapshot, IdempotencyConflictError,
    OptimisticLockError, RetractionResult, RuleRecord, ShardLedgerEntry,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sizing_rules (rule_version TEXT PRIMARY KEY, revision INTEGER NOT NULL, spec_json TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS batch_receipts (batch_id TEXT PRIMARY KEY, payload_digest TEXT NOT NULL, checkpoint_id TEXT NOT NULL, rule_version TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS shard_ledger (checkpoint_id TEXT NOT NULL, shard_id TEXT NOT NULL, batch_id TEXT NOT NULL, rule_version TEXT NOT NULL, status TEXT NOT NULL, stats_json TEXT NOT NULL, created_at TEXT NOT NULL, retracted_at TEXT, PRIMARY KEY (checkpoint_id, shard_id, batch_id));
CREATE TABLE IF NOT EXISTS checkpoints (checkpoint_id TEXT PRIMARY KEY, rule_version TEXT NOT NULL, revision INTEGER NOT NULL, active_shards INTEGER NOT NULL, retracted_shards INTEGER NOT NULL, valid_samples INTEGER NOT NULL, canonical_xor_hex TEXT NOT NULL, merged_stats_json TEXT NOT NULL, coefficients_json TEXT NOT NULL, accum_state_json TEXT NOT NULL, updated_at TEXT NOT NULL);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RovingStoreService:
    """SQLite WAL 持久化检查点、规则版本、幂等去重、乐观锁与迟到分片撤回服务。"""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.executescript(SCHEMA_SQL)
        self._chopper_sum = ChopperSumService()
        self._coat_accum = CoatAccumService()

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]) if row else "unknown"

    def close(self) -> None:
        self._conn.close()

    def upsert_rule(self, rule: NormRuleSpec, expected_revision: int | None = None) -> RuleRecord:
        now = _utc_now()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            row = self._conn.execute("SELECT revision FROM sizing_rules WHERE rule_version=?", (rule.rule_version,)).fetchone()
            cur = int(row["revision"]) if row else 0
            if expected_revision is not None and cur != expected_revision:
                raise OptimisticLockError(f"Rule {rule.rule_version} expected revision {expected_revision}, actual {cur}")
            new_rev = cur + 1
            spec_json = json.dumps(rule.to_dict(), ensure_ascii=False, sort_keys=True)
            self._conn.execute(
                "INSERT INTO sizing_rules (rule_version,revision,spec_json,updated_at) VALUES (?,?,?,?) "
                "ON CONFLICT(rule_version) DO UPDATE SET revision=excluded.revision,spec_json=excluded.spec_json,updated_at=excluded.updated_at",
                (rule.rule_version, new_rev, spec_json, now),
            )
            self._conn.execute("COMMIT")
            return RuleRecord(rule.rule_version, new_rev, rule, now)
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def get_rule(self, rule_version: str) -> RuleRecord | None:
        r = self._conn.execute("SELECT rule_version,revision,spec_json,updated_at FROM sizing_rules WHERE rule_version=?", (rule_version,)).fetchone()
        return RuleRecord(str(r["rule_version"]), int(r["revision"]), NormRuleSpec.from_dict(str(r["rule_version"]), json.loads(r["spec_json"])), str(r["updated_at"])) if r else None

    def list_rules(self) -> list[RuleRecord]:
        rows = self._conn.execute("SELECT rule_version,revision,spec_json,updated_at FROM sizing_rules ORDER BY rule_version").fetchall()
        return [RuleRecord(str(r["rule_version"]), int(r["revision"]), NormRuleSpec.from_dict(str(r["rule_version"]), json.loads(r["spec_json"])), str(r["updated_at"])) for r in rows]

    def _row_to_snapshot(self, row: sqlite3.Row) -> CheckpointSnapshot:
        return CheckpointSnapshot(
            str(row["checkpoint_id"]), str(row["rule_version"]), int(row["revision"]),
            int(row["active_shards"]), int(row["retracted_shards"]), int(row["valid_samples"]),
            str(row["canonical_xor_hex"]), ShardSufficientStats.from_dict(json.loads(row["merged_stats_json"])),
            AlignmentCoefficients.from_dict(json.loads(row["coefficients_json"])),
            CoatAccumState.from_dict(json.loads(row["accum_state_json"])), str(row["updated_at"]),
        )

    def _recompute_checkpoint_in_tx(self, checkpoint_id: str, rule: NormRuleSpec, new_rev: int, now: str) -> CheckpointSnapshot:
        rows = self._conn.execute(
            "SELECT status, stats_json FROM shard_ledger WHERE checkpoint_id = ? ORDER BY shard_id, batch_id",
            (checkpoint_id,),
        ).fetchall()
        active_stats = [ShardSufficientStats.from_dict(json.loads(r["stats_json"])) for r in rows if r["status"] == "active"]
        retracted_count = len(rows) - len(active_stats)
        if active_stats:
            merged = self._chopper_sum.merge_shards(active_stats, merged_shard_id=f"CKPT-{checkpoint_id}")
            accum_state, _ = self._coat_accum.step_over_shards(active_stats, rule)
        else:
            merged = self._chopper_sum.empty_stats(rule.rule_version, f"CKPT-{checkpoint_id}")
            accum_state = self._coat_accum.init_state(rule)
        coeffs = self._coat_accum.solve_ridge_closed_form(merged, rule)

        self._conn.execute(
            "INSERT INTO checkpoints VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(checkpoint_id) DO UPDATE SET "
            "rule_version=excluded.rule_version,revision=excluded.revision,active_shards=excluded.active_shards,"
            "retracted_shards=excluded.retracted_shards,valid_samples=excluded.valid_samples,canonical_xor_hex=excluded.canonical_xor_hex,"
            "merged_stats_json=excluded.merged_stats_json,coefficients_json=excluded.coefficients_json,accum_state_json=excluded.accum_state_json,updated_at=excluded.updated_at",
            (checkpoint_id, rule.rule_version, new_rev, len(active_stats), retracted_count, merged.valid_count, merged.canonical_xor_hex, json.dumps(merged.to_dict(), sort_keys=True), json.dumps(coeffs.to_dict(), sort_keys=True), json.dumps(accum_state.to_dict(), sort_keys=True), now),
        )
        return CheckpointSnapshot(checkpoint_id, rule.rule_version, new_rev, len(active_stats), retracted_count, merged.valid_count, merged.canonical_xor_hex, merged, coeffs, accum_state, now)

    def commit_batch_checkpoint(
        self, checkpoint_id: str, batch_id: str, payload_digest: str, rule: NormRuleSpec,
        shard_stats_list: Sequence[ShardSufficientStats], expected_revision: int | None = None,
    ) -> tuple[CheckpointSnapshot, BatchReceipt]:
        now = _utc_now()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            rec_row = self._conn.execute("SELECT batch_id, payload_digest, checkpoint_id, rule_version, created_at FROM batch_receipts WHERE batch_id = ?", (batch_id,)).fetchone()
            if rec_row is not None:
                if str(rec_row["payload_digest"]) != payload_digest:
                    raise IdempotencyConflictError(f"Batch {batch_id} digest conflict: {rec_row['payload_digest']} != {payload_digest}")
                snap_row = self._conn.execute("SELECT * FROM checkpoints WHERE checkpoint_id = ?", (str(rec_row["checkpoint_id"]),)).fetchone()
                self._conn.execute("COMMIT")
                return self._row_to_snapshot(snap_row), BatchReceipt(batch_id, payload_digest, str(rec_row["checkpoint_id"]), str(rec_row["rule_version"]), True, str(rec_row["created_at"]))

            ckpt = self._conn.execute("SELECT rule_version, revision FROM checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)).fetchone()
            cur_rev = int(ckpt["revision"]) if ckpt else 0
            if expected_revision is not None and cur_rev != expected_revision:
                raise OptimisticLockError(f"Checkpoint {checkpoint_id} expected revision {expected_revision}, actual {cur_rev}")
            if ckpt is not None and str(ckpt["rule_version"]) != rule.rule_version:
                raise ValueError(f"Checkpoint {checkpoint_id} locked to {ckpt['rule_version']}, got {rule.rule_version}")

            for sh in shard_stats_list:
                if sh.rule_version != rule.rule_version:
                    raise ValueError(f"Shard {sh.shard_id} rule {sh.rule_version} != {rule.rule_version}")
                self._conn.execute(
                    "INSERT INTO shard_ledger (checkpoint_id, shard_id, batch_id, rule_version, status, stats_json, created_at) VALUES (?, ?, ?, ?, 'active', ?, ?)",
                    (checkpoint_id, sh.shard_id, batch_id, rule.rule_version, json.dumps(sh.to_dict(), sort_keys=True), now),
                )

            snapshot = self._recompute_checkpoint_in_tx(checkpoint_id, rule, cur_rev + 1, now)
            self._conn.execute(
                "INSERT INTO batch_receipts (batch_id, payload_digest, checkpoint_id, rule_version, created_at) VALUES (?, ?, ?, ?, ?)",
                (batch_id, payload_digest, checkpoint_id, rule.rule_version, now),
            )
            self._conn.execute("COMMIT")
            return snapshot, BatchReceipt(batch_id, payload_digest, checkpoint_id, rule.rule_version, False, now)
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def retract_shard(
        self, checkpoint_id: str, shard_id: str, rule: NormRuleSpec,
        expected_revision: int | None = None, reason: str = "late_chopper_retraction",
    ) -> RetractionResult:
        now = _utc_now()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            ckpt = self._conn.execute("SELECT rule_version, revision FROM checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)).fetchone()
            if ckpt is None:
                raise KeyError(f"Checkpoint not found: {checkpoint_id}")
            cur_rev = int(ckpt["revision"])
            if expected_revision is not None and cur_rev != expected_revision:
                raise OptimisticLockError(f"Checkpoint {checkpoint_id} expected revision {expected_revision}, actual {cur_rev}")
            if str(ckpt["rule_version"]) != rule.rule_version:
                raise ValueError(f"Rule mismatch on retraction: {ckpt['rule_version']} != {rule.rule_version}")
            cur = self._conn.execute(
                "UPDATE shard_ledger SET status='retracted', retracted_at=? WHERE checkpoint_id=? AND shard_id=? AND status='active'",
                (now, checkpoint_id, shard_id),
            )
            if cur.rowcount == 0:
                raise KeyError(f"No active shard {shard_id} in checkpoint {checkpoint_id}")
            snapshot = self._recompute_checkpoint_in_tx(checkpoint_id, rule, cur_rev + 1, now)
            self._conn.execute("COMMIT")
            return RetractionResult(checkpoint_id, shard_id, cur.rowcount, cur_rev, snapshot.revision, reason, snapshot)
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def get_checkpoint(self, checkpoint_id: str) -> CheckpointSnapshot | None:
        row = self._conn.execute("SELECT * FROM checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)).fetchone()
        return self._row_to_snapshot(row) if row else None

    def list_checkpoints(self) -> list[CheckpointSnapshot]:
        return [self._row_to_snapshot(r) for r in self._conn.execute("SELECT * FROM checkpoints ORDER BY checkpoint_id").fetchall()]

    def list_shard_entries(self, checkpoint_id: str) -> list[ShardLedgerEntry]:
        rows = self._conn.execute("SELECT * FROM shard_ledger WHERE checkpoint_id=? ORDER BY shard_id,batch_id", (checkpoint_id,)).fetchall()
        return [
            ShardLedgerEntry(
                str(r["checkpoint_id"]), str(r["shard_id"]), str(r["batch_id"]), str(r["rule_version"]), str(r["status"]),
                int(json.loads(r["stats_json"])["valid_count"]), str(json.loads(r["stats_json"])["canonical_xor_hex"]),
                str(r["created_at"]), str(r["retracted_at"]) if r["retracted_at"] else None,
            )
            for r in rows
        ]
