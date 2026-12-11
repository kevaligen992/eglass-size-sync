from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Iterator, Sequence

from eglass_size_sync.binder_norm.contracts import NormRuleSpec
from eglass_size_sync.chopper_sum.contracts import ShardSufficientStats
from eglass_size_sync.chopper_sum.service import ChopperSumService
from eglass_size_sync.coat_accum.contracts import AlignmentCoefficients, CoatAccumState
from eglass_size_sync.coat_accum.service import CoatAccumService

from .contracts import (
    BatchRecomputeReport,
    BatchVerificationRecord,
    CheckpointSnapshot,
    IdempotencyConflictError,
    OptimisticLockError,
    RetractionResult,
    RollLedgerEntry,
    ROLL_STATUS_ACTIVE,
    ROLL_STATUS_CLEARED,
    ROLL_STATUS_RETRACTED,
    ROLL_STATUS_SUSPECTED,
    RuleRecord,
    BatchReceipt,
    ShardLedgerEntry,
    StatementRecord,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sizing_rules (rule_version TEXT PRIMARY KEY, revision INTEGER NOT NULL, spec_json TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS batch_receipts (batch_id TEXT PRIMARY KEY, payload_digest TEXT NOT NULL, checkpoint_id TEXT NOT NULL, rule_version TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS shard_ledger (checkpoint_id TEXT NOT NULL, shard_id TEXT NOT NULL, batch_id TEXT NOT NULL, rule_version TEXT NOT NULL, status TEXT NOT NULL, stats_json TEXT NOT NULL, created_at TEXT NOT NULL, retracted_at TEXT, PRIMARY KEY (checkpoint_id, shard_id, batch_id));
CREATE TABLE IF NOT EXISTS checkpoints (checkpoint_id TEXT PRIMARY KEY, rule_version TEXT NOT NULL, revision INTEGER NOT NULL, active_shards INTEGER NOT NULL, retracted_shards INTEGER NOT NULL, valid_samples INTEGER NOT NULL, canonical_xor_hex TEXT NOT NULL, merged_stats_json TEXT NOT NULL, coefficients_json TEXT NOT NULL, accum_state_json TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS roll_ledger (
  checkpoint_id TEXT NOT NULL,
  roll_id TEXT NOT NULL,
  batch_id TEXT NOT NULL,
  chopper_head TEXT NOT NULL DEFAULT '',
  shard_id TEXT NOT NULL,
  rule_version TEXT NOT NULL,
  status TEXT NOT NULL,
  stats_json TEXT NOT NULL,
  samples_json TEXT NOT NULL DEFAULT '[]',
  valid_count INTEGER NOT NULL DEFAULT 0,
  sample_count INTEGER NOT NULL DEFAULT 0,
  reason TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  retracted_at TEXT,
  PRIMARY KEY (checkpoint_id, roll_id, batch_id)
);
CREATE TABLE IF NOT EXISTS roll_dispositions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  checkpoint_id TEXT NOT NULL,
  roll_id TEXT NOT NULL,
  batch_id TEXT,
  from_status TEXT,
  to_status TEXT NOT NULL,
  reason TEXT,
  revision INTEGER NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_verifications (
  verification_id TEXT PRIMARY KEY,
  batch_id TEXT NOT NULL,
  checkpoint_id TEXT NOT NULL,
  revision INTEGER NOT NULL,
  rule_version TEXT NOT NULL,
  payload_digest TEXT NOT NULL,
  reconciliation_json TEXT NOT NULL,
  recompute_json TEXT,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reconciliation_statements (
  statement_id TEXT PRIMARY KEY,
  checkpoint_id TEXT NOT NULL,
  checkpoint_revision INTEGER NOT NULL,
  rule_version TEXT NOT NULL,
  scope TEXT NOT NULL,
  valid_samples INTEGER NOT NULL DEFAULT 0,
  canonical_xor_hex TEXT NOT NULL DEFAULT '',
  included_roll_ids_json TEXT NOT NULL,
  excluded_roll_ids_json TEXT NOT NULL,
  suspect_roll_ids_json TEXT NOT NULL DEFAULT '[]',
  retracted_roll_ids_json TEXT NOT NULL DEFAULT '[]',
  stats_json TEXT NOT NULL,
  coefficients_json TEXT NOT NULL,
  reconciliation_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE(checkpoint_id, checkpoint_revision)
);
CREATE TABLE IF NOT EXISTS batch_supplements (
  batch_id TEXT NOT NULL,
  supplement_seq INTEGER NOT NULL,
  payload_digest TEXT NOT NULL,
  checkpoint_id TEXT NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY (batch_id, supplement_seq)
);
CREATE INDEX IF NOT EXISTS idx_roll_ledger_batch ON roll_ledger(batch_id);
CREATE INDEX IF NOT EXISTS idx_verifications_batch ON batch_verifications(batch_id);
CREATE INDEX IF NOT EXISTS idx_statements_checkpoint ON reconciliation_statements(checkpoint_id, checkpoint_revision);
"""

CHECKPOINT_NEW_COLUMNS = (
    ("active_rolls", "INTEGER NOT NULL DEFAULT 0"),
    ("retracted_rolls", "INTEGER NOT NULL DEFAULT 0"),
    ("suspect_rolls", "INTEGER NOT NULL DEFAULT 0"),
    ("cleared_rolls", "INTEGER NOT NULL DEFAULT 0"),
    ("statement_revision", "INTEGER"),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RovingStoreService:
    """SQLite WAL 持久化检查点、规则版本、幂等去重、乐观锁与迟到撤回服务。"""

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
        self._migrate_checkpoint_columns()
        self._migrate_statement_columns()
        # 单连接被多线程 HTTP 服务共享：用可重入锁把整段事务串行化，
        # 保证补报与撤回并发时台账与对账单在同一事务内落到同一修订版。
        self._lock = threading.RLock()
        self._chopper_sum = ChopperSumService()
        self._coat_accum = CoatAccumService()

    def _migrate_checkpoint_columns(self) -> None:
        existing = {str(row["name"]) for row in self._conn.execute("PRAGMA table_info(checkpoints)").fetchall()}
        for name, decl in CHECKPOINT_NEW_COLUMNS:
            if name not in existing:
                self._conn.execute(f"ALTER TABLE checkpoints ADD COLUMN {name} {decl}")

    def _migrate_statement_columns(self) -> None:
        existing = {str(row["name"]) for row in self._conn.execute("PRAGMA table_info(reconciliation_statements)").fetchall()}
        for name, decl in (("valid_samples", "INTEGER NOT NULL DEFAULT 0"),
                           ("canonical_xor_hex", "TEXT NOT NULL DEFAULT ''")):
            if name not in existing:
                self._conn.execute(f"ALTER TABLE reconciliation_statements ADD COLUMN {name} {decl}")

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @contextmanager
    def transaction(self) -> Iterator["RovingStoreService"]:
        """在同一把锁与同一个 BEGIN IMMEDIATE 事务内执行编排回调。"""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]) if row else "unknown"

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ rules

    def upsert_rule(self, rule: NormRuleSpec, expected_revision: int | None = None) -> RuleRecord:
        now = _utc_now()
        with self._lock:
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
        with self._lock:
            r = self._conn.execute("SELECT rule_version,revision,spec_json,updated_at FROM sizing_rules WHERE rule_version=?", (rule_version,)).fetchone()
            return RuleRecord(str(r["rule_version"]), int(r["revision"]), NormRuleSpec.from_dict(str(r["rule_version"]), json.loads(r["spec_json"])), str(r["updated_at"])) if r else None

    def list_rules(self) -> list[RuleRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT rule_version,revision,spec_json,updated_at FROM sizing_rules ORDER BY rule_version").fetchall()
            return [RuleRecord(str(r["rule_version"]), int(r["revision"]), NormRuleSpec.from_dict(str(r["rule_version"]), json.loads(r["spec_json"])), str(r["updated_at"])) for r in rows]

    # ------------------------------------------------------------- snapshots

    def _row_to_snapshot(self, row: sqlite3.Row) -> CheckpointSnapshot:
        keys = row.keys()
        return CheckpointSnapshot(
            str(row["checkpoint_id"]), str(row["rule_version"]), int(row["revision"]),
            int(row["active_shards"]), int(row["retracted_shards"]), int(row["valid_samples"]),
            str(row["canonical_xor_hex"]), ShardSufficientStats.from_dict(json.loads(row["merged_stats_json"])),
            AlignmentCoefficients.from_dict(json.loads(row["coefficients_json"])),
            CoatAccumState.from_dict(json.loads(row["accum_state_json"])), str(row["updated_at"]),
            int(row["active_rolls"]) if "active_rolls" in keys else 0,
            int(row["retracted_rolls"]) if "retracted_rolls" in keys else 0,
            int(row["suspect_rolls"]) if "suspect_rolls" in keys else 0,
            int(row["cleared_rolls"]) if "cleared_rolls" in keys else 0,
            int(row["statement_revision"]) if "statement_revision" in keys and row["statement_revision"] is not None else None,
        )

    def _roll_status_counts(self, checkpoint_id: str) -> dict[str, int]:
        counts = {ROLL_STATUS_ACTIVE: 0, ROLL_STATUS_SUSPECTED: 0, ROLL_STATUS_CLEARED: 0, ROLL_STATUS_RETRACTED: 0}
        for r in self._conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM roll_ledger WHERE checkpoint_id=? GROUP BY status",
            (checkpoint_id,),
        ).fetchall():
            counts[str(r["status"])] = int(r["cnt"])
        return counts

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
        roll_counts = self._roll_status_counts(checkpoint_id)
        active_rolls = roll_counts[ROLL_STATUS_ACTIVE] + roll_counts[ROLL_STATUS_SUSPECTED] + roll_counts[ROLL_STATUS_CLEARED]

        self._conn.execute(
            "INSERT INTO checkpoints (checkpoint_id,rule_version,revision,active_shards,retracted_shards,valid_samples,"
            "canonical_xor_hex,merged_stats_json,coefficients_json,accum_state_json,updated_at,"
            "active_rolls,retracted_rolls,suspect_rolls,cleared_rolls) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(checkpoint_id) DO UPDATE SET "
            "rule_version=excluded.rule_version,revision=excluded.revision,active_shards=excluded.active_shards,"
            "retracted_shards=excluded.retracted_shards,valid_samples=excluded.valid_samples,canonical_xor_hex=excluded.canonical_xor_hex,"
            "merged_stats_json=excluded.merged_stats_json,coefficients_json=excluded.coefficients_json,"
            "accum_state_json=excluded.accum_state_json,updated_at=excluded.updated_at,"
            "active_rolls=excluded.active_rolls,retracted_rolls=excluded.retracted_rolls,"
            "suspect_rolls=excluded.suspect_rolls,cleared_rolls=excluded.cleared_rolls",
            (checkpoint_id, rule.rule_version, new_rev, len(active_stats), retracted_count, merged.valid_count, merged.canonical_xor_hex,
             json.dumps(merged.to_dict(), sort_keys=True), json.dumps(coeffs.to_dict(), sort_keys=True),
             json.dumps(accum_state.to_dict(), sort_keys=True), now, active_rolls, roll_counts[ROLL_STATUS_RETRACTED],
             roll_counts[ROLL_STATUS_SUSPECTED], roll_counts[ROLL_STATUS_CLEARED]),
        )
        return CheckpointSnapshot(
            checkpoint_id, rule.rule_version, new_rev, len(active_stats), retracted_count, merged.valid_count,
            merged.canonical_xor_hex, merged, coeffs, accum_state, now,
            active_rolls=active_rolls, retracted_rolls=roll_counts[ROLL_STATUS_RETRACTED],
            suspect_rolls=roll_counts[ROLL_STATUS_SUSPECTED], cleared_rolls=roll_counts[ROLL_STATUS_CLEARED],
        )

    def rebuild_checkpoint_snapshot(self, checkpoint_id: str, rule: NormRuleSpec) -> CheckpointSnapshot:
        """只读重算入口（不推进修订号）：与撤回使用同一分片合并核心，供批次/检查点重算预算路径调用。"""
        with self._lock:
            row = self._conn.execute("SELECT revision FROM checkpoints WHERE checkpoint_id=?", (checkpoint_id,)).fetchone()
            if row is None:
                raise KeyError(f"Checkpoint not found: {checkpoint_id}")
            return self._recompute_checkpoint_in_tx(checkpoint_id, rule, int(row["revision"]), _utc_now())

    def tx_replace_batch_shard_rows(
        self, checkpoint_id: str, batch_id: str, rule_version: str,
        shard_stats_list: Sequence[ShardSufficientStats], now: str,
    ) -> None:
        """卷级撤回后，用该批次剩余有效卷的全链重算结果整体替换该批次的分片台账行。"""
        self._conn.execute(
            "DELETE FROM shard_ledger WHERE checkpoint_id=? AND batch_id=?", (checkpoint_id, batch_id)
        )
        for sh in shard_stats_list:
            if sh.rule_version != rule_version:
                raise ValueError(f"Shard {sh.shard_id} rule {sh.rule_version} != {rule_version}")
            self._conn.execute(
                "INSERT INTO shard_ledger (checkpoint_id, shard_id, batch_id, rule_version, status, stats_json, created_at) "
                "VALUES (?, ?, ?, ?, 'active', ?, ?)",
                (checkpoint_id, sh.shard_id, batch_id, rule_version, json.dumps(sh.to_dict(), sort_keys=True), now),
            )

    def tx_set_checkpoint_statement_revision(self, checkpoint_id: str, revision: int) -> None:
        self._conn.execute(
            "UPDATE checkpoints SET statement_revision=? WHERE checkpoint_id=?", (revision, checkpoint_id)
        )

    def tx_batch_roll_sample_dicts(self, checkpoint_id: str, batch_id: str, exclude_statuses: Sequence[str]) -> list[dict[str, Any]]:
        placeholders = ",".join("?" for _ in exclude_statuses)
        rows = self._conn.execute(
            f"SELECT samples_json FROM roll_ledger WHERE checkpoint_id=? AND batch_id=? AND status NOT IN ({placeholders}) "
            "ORDER BY roll_id,batch_id",
            (checkpoint_id, batch_id, *exclude_statuses),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.extend(json.loads(r["samples_json"]))
        return out

    def tx_batch_roll_ids(self, checkpoint_id: str, batch_id: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT roll_id FROM roll_ledger WHERE checkpoint_id=? AND batch_id=? ORDER BY roll_id",
            (checkpoint_id, batch_id),
        ).fetchall()
        return [str(r["roll_id"]) for r in rows]

    def tx_find_roll_batch(self, checkpoint_id: str, roll_id: str) -> str | None:
        row = self._conn.execute(
            "SELECT batch_id FROM roll_ledger WHERE checkpoint_id=? AND roll_id=? LIMIT 1",
            (checkpoint_id, roll_id),
        ).fetchone()
        return str(row["batch_id"]) if row else None

    def commit_batch_checkpoint(
        self, checkpoint_id: str, batch_id: str, payload_digest: str, rule: NormRuleSpec,
        shard_stats_list: Sequence[ShardSufficientStats], expected_revision: int | None = None,
    ) -> tuple[CheckpointSnapshot, BatchReceipt]:
        now = _utc_now()
        with self._lock:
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
        batch_id: str | None = None,
    ) -> RetractionResult:
        now = _utc_now()
        with self._lock:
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
                if batch_id is None:
                    cur = self._conn.execute(
                        "UPDATE shard_ledger SET status='retracted', retracted_at=? WHERE checkpoint_id=? AND shard_id=? AND status='active'",
                        (now, checkpoint_id, shard_id),
                    )
                else:
                    cur = self._conn.execute(
                        "UPDATE shard_ledger SET status='retracted', retracted_at=? WHERE checkpoint_id=? AND shard_id=? AND batch_id=? AND status='active'",
                        (now, checkpoint_id, shard_id, batch_id),
                    )
                if cur.rowcount == 0:
                    scope = f"shard {shard_id} batch {batch_id}" if batch_id else f"active shard {shard_id}"
                    raise KeyError(f"No active {scope} in checkpoint {checkpoint_id}")
                snapshot = self._recompute_checkpoint_in_tx(checkpoint_id, rule, cur_rev + 1, now)
                self._conn.execute("COMMIT")
                return RetractionResult(checkpoint_id, shard_id, cur.rowcount, cur_rev, snapshot.revision, reason, snapshot)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_checkpoint(self, checkpoint_id: str) -> CheckpointSnapshot | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM checkpoints WHERE checkpoint_id = ?", (checkpoint_id,)).fetchone()
            return self._row_to_snapshot(row) if row else None

    def list_checkpoints(self) -> list[CheckpointSnapshot]:
        with self._lock:
            return [self._row_to_snapshot(r) for r in self._conn.execute("SELECT * FROM checkpoints ORDER BY checkpoint_id").fetchall()]

    def list_shard_entries(self, checkpoint_id: str) -> list[ShardLedgerEntry]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM shard_ledger WHERE checkpoint_id=? ORDER BY shard_id,batch_id", (checkpoint_id,)).fetchall()
            return [
                ShardLedgerEntry(
                    str(r["checkpoint_id"]), str(r["shard_id"]), str(r["batch_id"]), str(r["rule_version"]), str(r["status"]),
                    int(json.loads(r["stats_json"])["valid_count"]), str(json.loads(r["stats_json"])["canonical_xor_hex"]),
                    str(r["created_at"]), str(r["retracted_at"]) if r["retracted_at"] else None,
                )
                for r in rows
            ]

    # ------------------------------------------------------------ roll ledger

    def list_roll_entries(self, checkpoint_id: str) -> list[RollLedgerEntry]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM roll_ledger WHERE checkpoint_id=? ORDER BY roll_id,batch_id", (checkpoint_id,)
            ).fetchall()
            return [self._row_to_roll_entry(r) for r in rows]

    @staticmethod
    def _row_to_roll_entry(r: sqlite3.Row) -> RollLedgerEntry:
        return RollLedgerEntry(
            str(r["checkpoint_id"]), str(r["roll_id"]), str(r["batch_id"]), str(r["chopper_head"]), str(r["shard_id"]),
            str(r["rule_version"]), str(r["status"]), int(r["valid_count"]), int(r["sample_count"]),
            str(json.loads(r["stats_json"])["canonical_xor_hex"]), str(r["created_at"]), str(r["updated_at"]),
            str(r["retracted_at"]) if r["retracted_at"] else None, str(r["reason"]) if r["reason"] else None,
        )

    def load_roll_sample_dicts(self, checkpoint_id: str, statuses: Sequence[str] | None = None) -> list[dict[str, Any]]:
        """按处置口径流式读取卷级持久化原始采样（用于同版对账单重算）。"""
        sql = "SELECT samples_json FROM roll_ledger WHERE checkpoint_id=?"
        params: list[Any] = [checkpoint_id]
        if statuses is not None:
            placeholders = ",".join("?" for _ in statuses)
            sql += f" AND status IN ({placeholders})"
            params.extend(statuses)
        sql += " ORDER BY roll_id,batch_id"
        out: list[dict[str, Any]] = []
        with self._lock:
            for r in self._conn.execute(sql, params):
                out.extend(json.loads(r["samples_json"]))
        return out

    def list_batch_ids(self, checkpoint_id: str | None = None) -> list[str]:
        with self._lock:
            if checkpoint_id is None:
                rows = self._conn.execute("SELECT DISTINCT batch_id FROM roll_ledger ORDER BY batch_id").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT DISTINCT batch_id FROM roll_ledger WHERE checkpoint_id=? ORDER BY batch_id", (checkpoint_id,)
                ).fetchall()
            return [str(r["batch_id"]) for r in rows]

    def roll_stats_for_batch(self, batch_id: str) -> list[ShardSufficientStats]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT stats_json FROM roll_ledger WHERE batch_id=? ORDER BY roll_id,batch_id", (batch_id,)
            ).fetchall()
            return [ShardSufficientStats.from_dict(json.loads(r["stats_json"])) for r in rows]

    def roll_sample_dicts_for_batch(self, batch_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT samples_json FROM roll_ledger WHERE batch_id=? ORDER BY roll_id,batch_id", (batch_id,)
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                out.extend(json.loads(r["samples_json"]))
            return out

    def get_checkpoint_revision(self, checkpoint_id: str) -> tuple[str, int] | None:
        with self._lock:
            row = self._conn.execute("SELECT rule_version,revision FROM checkpoints WHERE checkpoint_id=?", (checkpoint_id,)).fetchone()
            return (str(row["rule_version"]), int(row["revision"])) if row else None

    # ------------------------------------------------- tx helpers (in tx)

    def tx_get_checkpoint(self, checkpoint_id: str) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT rule_version,revision FROM checkpoints WHERE checkpoint_id=?", (checkpoint_id,)
        ).fetchone()

    def tx_get_receipt(self, batch_id: str) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT batch_id,payload_digest,checkpoint_id,rule_version,created_at FROM batch_receipts WHERE batch_id=?",
            (batch_id,),
        ).fetchone()

    def tx_supplement_digests(self, batch_id: str) -> list[str]:
        return [str(r["payload_digest"]) for r in self._conn.execute(
            "SELECT payload_digest FROM batch_supplements WHERE batch_id=? ORDER BY supplement_seq", (batch_id,)
        ).fetchall()]

    def tx_next_supplement_seq(self, batch_id: str) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(supplement_seq),0)+1 AS next_seq FROM batch_supplements WHERE batch_id=?", (batch_id,)
        ).fetchone()
        return int(row["next_seq"])

    def tx_insert_receipt(self, batch_id: str, payload_digest: str, checkpoint_id: str, rule_version: str, now: str) -> None:
        self._conn.execute(
            "INSERT INTO batch_receipts (batch_id,payload_digest,checkpoint_id,rule_version,created_at) VALUES (?,?,?,?,?)",
            (batch_id, payload_digest, checkpoint_id, rule_version, now),
        )

    def tx_insert_supplement(self, batch_id: str, seq: int, payload_digest: str, checkpoint_id: str, now: str) -> None:
        self._conn.execute(
            "INSERT INTO batch_supplements (batch_id,supplement_seq,payload_digest,checkpoint_id,created_at) VALUES (?,?,?,?,?)",
            (batch_id, seq, payload_digest, checkpoint_id, now),
        )

    def tx_insert_shard_rows(self, checkpoint_id: str, batch_id: str, rule_version: str,
                             shard_stats_list: Sequence[ShardSufficientStats], now: str) -> None:
        for sh in shard_stats_list:
            if sh.rule_version != rule_version:
                raise ValueError(f"Shard {sh.shard_id} rule {sh.rule_version} != {rule_version}")
            self._conn.execute(
                "INSERT INTO shard_ledger (checkpoint_id, shard_id, batch_id, rule_version, status, stats_json, created_at) "
                "VALUES (?, ?, ?, ?, 'active', ?, ?)",
                (checkpoint_id, sh.shard_id, batch_id, rule_version, json.dumps(sh.to_dict(), sort_keys=True), now),
            )

    def tx_upsert_shard_rows(self, checkpoint_id: str, batch_id: str, rule_version: str,
                             shard_stats_list: Sequence[ShardSufficientStats], now: str) -> None:
        """同原批号补报/并发补报时，把新分片统计精确合并进既有 (检查点,分片,批号) 台账行。"""
        for sh in shard_stats_list:
            if sh.rule_version != rule_version:
                raise ValueError(f"Shard {sh.shard_id} rule {sh.rule_version} != {rule.rule_version}")
            existing = self._conn.execute(
                "SELECT stats_json,status FROM shard_ledger WHERE checkpoint_id=? AND shard_id=? AND batch_id=?",
                (checkpoint_id, sh.shard_id, batch_id),
            ).fetchone()
            if existing is None:
                self._conn.execute(
                    "INSERT INTO shard_ledger (checkpoint_id, shard_id, batch_id, rule_version, status, stats_json, created_at) "
                    "VALUES (?, ?, ?, ?, 'active', ?, ?)",
                    (checkpoint_id, sh.shard_id, batch_id, rule_version, json.dumps(sh.to_dict(), sort_keys=True), now),
                )
                continue
            old_stats = ShardSufficientStats.from_dict(json.loads(str(existing["stats_json"])))
            merged = self._chopper_sum.merge_shards([old_stats, sh], merged_shard_id=sh.shard_id)
            self._conn.execute(
                "UPDATE shard_ledger SET stats_json=? WHERE checkpoint_id=? AND shard_id=? AND batch_id=?",
                (json.dumps(merged.to_dict(), sort_keys=True), checkpoint_id, sh.shard_id, batch_id),
            )

    def tx_upsert_roll_record(
        self, checkpoint_id: str, batch_id: str, roll_id: str, chopper_head: str, shard_id: str,
        rule_version: str, stats: ShardSufficientStats, sample_dicts: Sequence[dict[str, Any]], now: str,
        status: str = ROLL_STATUS_ACTIVE, reason: str | None = None,
    ) -> None:
        """插入卷级台账项；同一 (检查点,卷,批号) 补报到达时精确合并统计量与采样。"""
        existing = self._conn.execute(
            "SELECT stats_json,samples_json,created_at,status FROM roll_ledger WHERE checkpoint_id=? AND roll_id=? AND batch_id=?",
            (checkpoint_id, roll_id, batch_id),
        ).fetchone()
        stats_json = json.dumps(stats.to_dict(), sort_keys=True)
        samples_json = json.dumps(list(sample_dicts), ensure_ascii=False, sort_keys=True)
        if existing is not None:
            old_stats = ShardSufficientStats.from_dict(json.loads(existing["stats_json"]))
            merged_stats = self._chopper_sum.merge_shards([old_stats, stats], merged_shard_id=stats.shard_id)
            old_samples = json.loads(existing["samples_json"])
            merged_samples = old_samples + list(sample_dicts)
            stats_json = json.dumps(merged_stats.to_dict(), sort_keys=True)
            samples_json = json.dumps(merged_samples, ensure_ascii=False, sort_keys=True)
            self._conn.execute(
                "UPDATE roll_ledger SET chopper_head=?,shard_id=?,rule_version=?,status=?,stats_json=?,samples_json=?,"
                "valid_count=?,sample_count=?,reason=COALESCE(?,reason),updated_at=? "
                "WHERE checkpoint_id=? AND roll_id=? AND batch_id=?",
                (chopper_head, shard_id, rule_version, str(existing["status"]), stats_json, samples_json,
                 merged_stats.valid_count, len(merged_samples), reason, now, checkpoint_id, roll_id, batch_id),
            )
            return
        self._conn.execute(
            "INSERT INTO roll_ledger (checkpoint_id,roll_id,batch_id,chopper_head,shard_id,rule_version,status,"
            "stats_json,samples_json,valid_count,sample_count,reason,created_at,updated_at,retracted_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (checkpoint_id, roll_id, batch_id, chopper_head, shard_id, rule_version, status, stats_json, samples_json,
             stats.valid_count, len(sample_dicts), reason, now, now, None),
        )

    def tx_apply_roll_status(
        self, checkpoint_id: str, roll_id: str, new_status: str, now: str,
        reason: str | None, batch_id: str | None = None,
    ) -> tuple[int, list[str]]:
        if new_status not in (ROLL_STATUS_ACTIVE, ROLL_STATUS_SUSPECTED, ROLL_STATUS_CLEARED, ROLL_STATUS_RETRACTED):
            raise ValueError(f"Unknown roll status: {new_status}")
        if batch_id is None:
            rows = self._conn.execute(
                "SELECT batch_id,status FROM roll_ledger WHERE checkpoint_id=? AND roll_id=?",
                (checkpoint_id, roll_id),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT batch_id,status FROM roll_ledger WHERE checkpoint_id=? AND roll_id=? AND batch_id=?",
                (checkpoint_id, roll_id, batch_id),
            ).fetchall()
        if not rows:
            scope = f"roll {roll_id} batch {batch_id}" if batch_id else f"roll {roll_id}"
            raise KeyError(f"No ledger {scope} in checkpoint {checkpoint_id}")
        old_statuses = sorted({str(r["status"]) for r in rows})
        batch_clause = " AND batch_id=?" if batch_id is not None else ""
        batch_params: tuple[Any, ...] = (batch_id,) if batch_id is not None else ()
        if new_status == ROLL_STATUS_RETRACTED:
            cur = self._conn.execute(
                "UPDATE roll_ledger SET status='retracted',retracted_at=?,reason=COALESCE(?,reason),updated_at=? "
                f"WHERE checkpoint_id=? AND roll_id=? AND status<> 'retracted'{batch_clause}",
                (now, reason, now, checkpoint_id, roll_id, *batch_params),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Roll {roll_id} has no active ledger entry to retract in checkpoint {checkpoint_id}")
        else:
            cur = self._conn.execute(
                "UPDATE roll_ledger SET status=?,reason=COALESCE(?,reason),updated_at=? "
                f"WHERE checkpoint_id=? AND roll_id=?{batch_clause}",
                (new_status, reason, now, checkpoint_id, roll_id, *batch_params),
            )
        return int(cur.rowcount), old_statuses

    def tx_insert_disposition(
        self, checkpoint_id: str, roll_id: str, batch_id: str | None, from_status: str,
        to_status: str, reason: str | None, revision: int, now: str,
    ) -> None:
        self._conn.execute(
            "INSERT INTO roll_dispositions (checkpoint_id,roll_id,batch_id,from_status,to_status,reason,revision,created_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (checkpoint_id, roll_id, batch_id, from_status, to_status, reason, revision, now),
        )

    def tx_upsert_statement(self, statement: StatementRecord) -> None:
        self._conn.execute(
            "INSERT INTO reconciliation_statements (statement_id,checkpoint_id,checkpoint_revision,rule_version,scope,"
            "valid_samples,canonical_xor_hex,included_roll_ids_json,excluded_roll_ids_json,"
            "suspect_roll_ids_json,retracted_roll_ids_json,stats_json,coefficients_json,"
            "reconciliation_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(checkpoint_id,checkpoint_revision) DO UPDATE SET "
            "statement_id=excluded.statement_id,rule_version=excluded.rule_version,scope=excluded.scope,"
            "valid_samples=excluded.valid_samples,canonical_xor_hex=excluded.canonical_xor_hex,"
            "included_roll_ids_json=excluded.included_roll_ids_json,excluded_roll_ids_json=excluded.excluded_roll_ids_json,"
            "suspect_roll_ids_json=excluded.suspect_roll_ids_json,retracted_roll_ids_json=excluded.retracted_roll_ids_json,"
            "stats_json=excluded.stats_json,coefficients_json=excluded.coefficients_json,"
            "reconciliation_json=excluded.reconciliation_json,created_at=excluded.created_at",
            (statement.statement_id, statement.checkpoint_id, statement.checkpoint_revision, statement.rule_version,
             statement.scope, statement.valid_samples, statement.canonical_xor_hex,
             json.dumps(list(statement.included_roll_ids), ensure_ascii=False, sort_keys=True),
             json.dumps(list(statement.excluded_roll_ids), ensure_ascii=False, sort_keys=True),
             json.dumps(list(statement.suspect_roll_ids), ensure_ascii=False, sort_keys=True),
             json.dumps(list(statement.retracted_roll_ids), ensure_ascii=False, sort_keys=True),
             json.dumps(statement.stats.to_dict() if statement.stats is not None else {}, sort_keys=True),
             json.dumps(statement.coefficients.to_dict(), sort_keys=True),
             json.dumps(statement.reconciliation or {}, ensure_ascii=False, sort_keys=True),
             statement.created_at),
        )

    def tx_insert_verification(self, verification: BatchVerificationRecord) -> None:
        self._conn.execute(
            "INSERT INTO batch_verifications (verification_id,batch_id,checkpoint_id,revision,rule_version,payload_digest,"
            "reconciliation_json,recompute_json,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (verification.verification_id, verification.batch_id, verification.checkpoint_id, verification.revision,
             verification.rule_version, verification.payload_digest,
             json.dumps(verification.reconciliation, ensure_ascii=False, sort_keys=True),
             json.dumps(verification.recompute, ensure_ascii=False, sort_keys=True) if verification.recompute is not None else None,
             verification.created_at),
        )

    def save_verification_recompute(self, batch_id: str, report: BatchRecomputeReport) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "UPDATE batch_verifications SET recompute_json=? WHERE batch_id=? "
                    "AND revision=(SELECT MAX(revision) FROM batch_verifications WHERE batch_id=?)",
                    (json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True), batch_id, batch_id),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------- queries

    def list_verifications(self, batch_id: str | None = None, checkpoint_id: str | None = None) -> list[BatchVerificationRecord]:
        sql = "SELECT * FROM batch_verifications WHERE 1=1"
        params: list[Any] = []
        if batch_id is not None:
            sql += " AND batch_id=?"
            params.append(batch_id)
        if checkpoint_id is not None:
            sql += " AND checkpoint_id=?"
            params.append(checkpoint_id)
        sql += " ORDER BY revision, created_at"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_verification(r) for r in rows]

    def get_verification(self, verification_id: str) -> BatchVerificationRecord | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM batch_verifications WHERE verification_id=?", (verification_id,)).fetchone()
        return self._row_to_verification(r) if r else None

    @staticmethod
    def _row_to_verification(r: sqlite3.Row) -> BatchVerificationRecord:
        return BatchVerificationRecord(
            verification_id=str(r["verification_id"]), batch_id=str(r["batch_id"]), checkpoint_id=str(r["checkpoint_id"]),
            revision=int(r["revision"]), rule_version=str(r["rule_version"]), payload_digest=str(r["payload_digest"]),
            reconciliation=json.loads(r["reconciliation_json"]), created_at=str(r["created_at"]),
            recompute=json.loads(r["recompute_json"]) if r["recompute_json"] else None,
        )

    def list_statements(self, checkpoint_id: str) -> list[StatementRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM reconciliation_statements WHERE checkpoint_id=? ORDER BY checkpoint_revision", (checkpoint_id,)
            ).fetchall()
        return [StatementRecord.from_row(r) for r in rows]

    def get_statement(self, checkpoint_id: str, revision: int | None = None) -> StatementRecord | None:
        with self._lock:
            if revision is None:
                r = self._conn.execute(
                    "SELECT * FROM reconciliation_statements WHERE checkpoint_id=? ORDER BY checkpoint_revision DESC LIMIT 1",
                    (checkpoint_id,),
                ).fetchone()
            else:
                r = self._conn.execute(
                    "SELECT * FROM reconciliation_statements WHERE checkpoint_id=? AND checkpoint_revision=?",
                    (checkpoint_id, revision),
                ).fetchone()
        return StatementRecord.from_row(r) if r else None

    def get_checkpoint_detail(self, checkpoint_id: str) -> dict[str, Any] | None:
        """单次一致性读取：检查点快照与其同版对账单、卷台账在同一把锁下读出。"""
        with self._lock:
            row = self._conn.execute("SELECT * FROM checkpoints WHERE checkpoint_id=?", (checkpoint_id,)).fetchone()
            if row is None:
                return None
            snapshot = self._row_to_snapshot(row)
            stmt_row = self._conn.execute(
                "SELECT * FROM reconciliation_statements WHERE checkpoint_id=? AND checkpoint_revision=?",
                (checkpoint_id, snapshot.revision),
            ).fetchone()
            roll_rows = self._conn.execute(
                "SELECT * FROM roll_ledger WHERE checkpoint_id=? ORDER BY roll_id,batch_id", (checkpoint_id,)
            ).fetchall()
            shard_rows = self._conn.execute(
                "SELECT * FROM shard_ledger WHERE checkpoint_id=? ORDER BY shard_id,batch_id", (checkpoint_id,)
            ).fetchall()
            verif_row = self._conn.execute(
                "SELECT * FROM batch_verifications WHERE checkpoint_id=? ORDER BY revision DESC LIMIT 1", (checkpoint_id,)
            ).fetchone()
        statement = StatementRecord.from_row(stmt_row) if stmt_row is not None else None
        return {
            "checkpoint": snapshot.to_summary_dict(),
            "statement": statement.to_dict() if statement is not None else None,
            "rolls": [self._row_to_roll_entry(r).to_dict() for r in roll_rows],
            "shards": [
                {
                    "shard_id": str(r["shard_id"]), "batch_id": str(r["batch_id"]), "status": str(r["status"]),
                    "valid_count": int(json.loads(r["stats_json"])["valid_count"]),
                    "retracted_at": str(r["retracted_at"]) if r["retracted_at"] else None,
                }
                for r in shard_rows
            ],
            "latest_verification": self._row_to_verification(verif_row).to_dict() if verif_row is not None else None,
        }
