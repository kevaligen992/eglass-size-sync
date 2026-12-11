from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from eglass_size_sync.binder_norm.contracts import NormRuleSpec
from eglass_size_sync.chopper_sum.contracts import ShardSufficientStats
from eglass_size_sync.coat_accum.contracts import AlignmentCoefficients, CoatAccumState


# 卷级处置状态机：
# active     —— 已报数且纳入台账与对账单的正常卷
# suspected  —— 故障范围未核清的疑似坏卷：仍计入台账报数，但排除出对账单
# cleared    —— 复核合格：与 active 同等纳入对账单
# retracted  —— 确认故障并撤回：从台账合并中剔除
ROLL_STATUS_ACTIVE = "active"
ROLL_STATUS_SUSPECTED = "suspected"
ROLL_STATUS_CLEARED = "cleared"
ROLL_STATUS_RETRACTED = "retracted"

# 台账（报数）口径：除撤回外的全部卷（含疑似卷）
LEDGER_ROLL_STATUSES: tuple[str, ...] = (
    ROLL_STATUS_ACTIVE, ROLL_STATUS_SUSPECTED, ROLL_STATUS_CLEARED,
)
# 对账单口径：仅已确认有效卷（排除疑似与撤回）
BILLABLE_ROLL_STATUSES: tuple[str, ...] = (ROLL_STATUS_ACTIVE, ROLL_STATUS_CLEARED)

ROLL_DISPOSITION_ACTIONS = {
    ROLL_STATUS_ACTIVE: "restore_active",
    ROLL_STATUS_SUSPECTED: "mark_suspected",
    ROLL_STATUS_CLEARED: "clear_suspected",
    ROLL_STATUS_RETRACTED: "retract_roll",
}


class OptimisticLockError(RuntimeError):
    """检查点或施胶规则乐观锁版本号冲突异常。"""


class IdempotencyConflictError(ValueError):
    """同批次号重复提交但载荷摘要不一致引发的幂等冲突异常。"""


@dataclass(frozen=True)
class RuleRecord:
    """持久化后的施胶规则版本记录。"""

    rule_version: str
    revision: int
    spec: NormRuleSpec
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {"rule_version": self.rule_version, "revision": self.revision, "spec": self.spec.to_dict(), "updated_at": self.updated_at}


@dataclass(frozen=True)
class BatchReceipt:
    """批次幂等去重回执。"""

    batch_id: str
    payload_digest: str
    checkpoint_id: str
    rule_version: str
    was_duplicate: bool
    created_at: str
    supplement: bool = False
    supplement_seq: int = 0


@dataclass(frozen=True)
class ShardLedgerEntry:
    """检查点内单个短切机头分片台账项。"""

    checkpoint_id: str
    shard_id: str
    batch_id: str
    rule_version: str
    status: str
    valid_count: int
    canonical_xor_hex: str
    created_at: str
    retracted_at: str | None = None


@dataclass(frozen=True)
class CheckpointSnapshot:
    """持久化检查点快照，包含分片合并统计量、对齐系数与累积器状态。"""

    checkpoint_id: str
    rule_version: str
    revision: int
    active_shards: int
    retracted_shards: int
    valid_samples: int
    canonical_xor_hex: str
    merged_stats: ShardSufficientStats
    coefficients: AlignmentCoefficients
    accum_state: CoatAccumState
    updated_at: str
    active_rolls: int = 0
    retracted_rolls: int = 0
    suspect_rolls: int = 0
    cleared_rolls: int = 0
    statement_revision: int | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id, "rule_version": self.rule_version, "revision": self.revision,
            "active_shards": self.active_shards, "retracted_shards": self.retracted_shards, "valid_samples": self.valid_samples,
            "active_rolls": self.active_rolls, "retracted_rolls": self.retracted_rolls,
            "suspect_rolls": self.suspect_rolls, "cleared_rolls": self.cleared_rolls,
            "statement_revision": self.statement_revision,
            "canonical_xor_hex": self.canonical_xor_hex, "target_mean": round(self.merged_stats.target_moment.mean(), 10),
            "target_std": round(self.merged_stats.target_moment.std(), 10), "coefficients": self.coefficients.to_dict(),
            "step_count": self.accum_state.step_count, "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class RetractionResult:
    """迟到机头分片撤回与快照重算回滚结果。"""

    checkpoint_id: str
    retracted_shard_id: str
    retracted_entries: int
    previous_revision: int
    new_revision: int
    reason: str
    snapshot: CheckpointSnapshot

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id, "retracted_shard_id": self.retracted_shard_id,
            "retracted_entries": self.retracted_entries, "previous_revision": self.previous_revision,
            "new_revision": self.new_revision, "reason": self.reason, "snapshot": self.snapshot.to_summary_dict(),
        }


@dataclass(frozen=True)
class RollLedgerEntry:
    """检查点内单个玻纤毡卷的卷级台账项（卷是撤回/疑似隔离的最小粒度）。"""

    checkpoint_id: str
    roll_id: str
    batch_id: str
    chopper_head: str
    shard_id: str
    rule_version: str
    status: str
    valid_count: int
    sample_count: int
    canonical_xor_hex: str
    created_at: str
    updated_at: str
    retracted_at: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id, "roll_id": self.roll_id, "batch_id": self.batch_id,
            "chopper_head": self.chopper_head, "shard_id": self.shard_id, "rule_version": self.rule_version,
            "status": self.status, "valid_count": self.valid_count, "sample_count": self.sample_count,
            "canonical_xor_hex": self.canonical_xor_hex, "created_at": self.created_at, "updated_at": self.updated_at,
            "retracted_at": self.retracted_at, "reason": self.reason,
        }


@dataclass(frozen=True)
class StatementRecord:
    """与检查点修订同版提交的浸润剂固着量对账单（口径可排除疑似坏卷）。"""

    statement_id: str
    checkpoint_id: str
    checkpoint_revision: int
    rule_version: str
    scope: str
    included_roll_ids: tuple[str, ...]
    excluded_roll_ids: tuple[str, ...]
    suspect_roll_ids: tuple[str, ...]
    retracted_roll_ids: tuple[str, ...]
    valid_samples: int
    canonical_xor_hex: str
    coefficients: AlignmentCoefficients
    reconciliation: dict[str, Any] | None
    created_at: str
    stats: ShardSufficientStats | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "statement_id": self.statement_id,
            "checkpoint_id": self.checkpoint_id,
            "checkpoint_revision": self.checkpoint_revision,
            "revision": self.checkpoint_revision,
            "rule_version": self.rule_version,
            "scope": self.scope,
            "included_roll_ids": list(self.included_roll_ids),
            "excluded_roll_ids": list(self.excluded_roll_ids),
            "suspect_roll_ids": list(self.suspect_roll_ids),
            "retracted_roll_ids": list(self.retracted_roll_ids),
            "valid_samples": self.valid_samples,
            "canonical_xor_hex": self.canonical_xor_hex,
            "coefficients": self.coefficients.to_dict(),
            "reconciliation": self.reconciliation,
            "stats": self.stats.to_dict() if self.stats is not None else None,
            "created_at": self.created_at,
        }

    @classmethod
    def from_row(cls, row: Any, reconciliation: dict[str, Any] | None = None) -> "StatementRecord":
        keys = row.keys()
        stats = ShardSufficientStats.from_dict(json.loads(row["stats_json"])) if "stats_json" in keys and row["stats_json"] else None
        return cls(
            statement_id=str(row["statement_id"]),
            checkpoint_id=str(row["checkpoint_id"]),
            checkpoint_revision=int(row["checkpoint_revision"]),
            rule_version=str(row["rule_version"]),
            scope=str(row["scope"]),
            included_roll_ids=tuple(json.loads(row["included_roll_ids_json"])),
            excluded_roll_ids=tuple(json.loads(row["excluded_roll_ids_json"])),
            suspect_roll_ids=tuple(json.loads(row["suspect_roll_ids_json"])) if "suspect_roll_ids_json" in keys else (),
            retracted_roll_ids=tuple(json.loads(row["retracted_roll_ids_json"])) if "retracted_roll_ids_json" in keys else (),
            valid_samples=int(row["valid_samples"]),
            canonical_xor_hex=str(row["canonical_xor_hex"]),
            coefficients=AlignmentCoefficients.from_dict(json.loads(row["coefficients_json"])),
            reconciliation=reconciliation if reconciliation is not None else json.loads(row["reconciliation_json"]),
            created_at=str(row["created_at"]),
            stats=stats,
        )


@dataclass(frozen=True)
class BatchVerificationRecord:
    """批次提交当时的核验（残差对账）结果持久化记录，供旧批次回查。"""

    verification_id: str
    batch_id: str
    checkpoint_id: str
    revision: int
    rule_version: str
    payload_digest: str
    reconciliation: dict[str, Any]
    created_at: str
    recompute: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "verification_id": self.verification_id,
            "batch_id": self.batch_id,
            "checkpoint_id": self.checkpoint_id,
            "revision": self.revision,
            "rule_version": self.rule_version,
            "payload_digest": self.payload_digest,
            "reconciliation": self.reconciliation,
            "recompute": self.recompute,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class BatchRecomputeReport:
    """单批次按当时有效卷重算的等价性与耗时/内存报告。"""

    batch_id: str
    checkpoint_id: str
    matched: bool
    raw_verified: bool
    roll_count: int
    sample_count: int
    valid_count: int
    stored_canonical_xor_hex: str
    rerun_canonical_xor_hex: str
    stats_identical: bool
    elapsed_ms: float
    peak_kb: float
    max_coeff_diff: float = 0.0
    detail: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "checkpoint_id": self.checkpoint_id,
            "matched": self.matched,
            "raw_verified": self.raw_verified,
            "roll_count": self.roll_count,
            "sample_count": self.sample_count,
            "valid_count": self.valid_count,
            "stored_canonical_xor_hex": self.stored_canonical_xor_hex,
            "rerun_canonical_xor_hex": self.rerun_canonical_xor_hex,
            "stats_identical": self.stats_identical,
            "max_coeff_diff": round(self.max_coeff_diff, 12),
            "elapsed_ms": round(self.elapsed_ms, 4),
            "peak_kb": round(self.peak_kb, 2),
            "detail": self.detail or {},
        }


@dataclass(frozen=True)
class RollMutationResult:
    """卷级处置（撤回/疑似隔离/解除）后的台账与同版对账单结果。"""

    checkpoint_id: str
    roll_id: str
    action: str
    previous_revision: int
    new_revision: int
    reason: str
    snapshot: CheckpointSnapshot
    statement: StatementRecord | None
    affected_rolls: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "roll_id": self.roll_id,
            "action": self.action,
            "affected_rolls": self.affected_rolls,
            "previous_revision": self.previous_revision,
            "new_revision": self.new_revision,
            "reason": self.reason,
            "snapshot": self.snapshot.to_summary_dict(),
            "statement": self.statement.to_dict() if self.statement is not None else None,
        }
