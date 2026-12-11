from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from eglass_size_sync.binder_norm.contracts import NormRuleSpec
from eglass_size_sync.chopper_sum.contracts import ShardSufficientStats
from eglass_size_sync.coat_accum.contracts import AlignmentCoefficients, CoatAccumState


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

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id, "rule_version": self.rule_version, "revision": self.revision,
            "active_shards": self.active_shards, "retracted_shards": self.retracted_shards, "valid_samples": self.valid_samples,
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
