from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any, Sequence

from eglass_size_sync.adhesion_audit.contracts import BenchmarkReport, ResidualReconciliation
from eglass_size_sync.adhesion_audit.service import AdhesionAuditService
from eglass_size_sync.binder_norm.contracts import NormRuleSpec, NormalizationReport
from eglass_size_sync.binder_norm.service import BinderNormService
from eglass_size_sync.chopper_sum.service import ChopperSumService
from eglass_size_sync.coat_accum.contracts import VersionLockError
from eglass_size_sync.coat_accum.service import CoatAccumService
from eglass_size_sync.mat_sampling.contracts import DryingWindow, RawMatSample, SamplingSummary
from eglass_size_sync.mat_sampling.service import MatSamplingService
from eglass_size_sync.oven_filter.contracts import OvenFilterReport
from eglass_size_sync.oven_filter.service import OvenFilterService
from eglass_size_sync.roving_store.contracts import (
    BILLABLE_ROLL_STATUSES,
    BatchRecomputeReport,
    BatchReceipt,
    BatchVerificationRecord,
    CheckpointSnapshot,
    IdempotencyConflictError,
    OptimisticLockError,
    RetractionResult,
    RollMutationResult,
    ROLL_DISPOSITION_ACTIONS,
    ROLL_STATUS_ACTIVE,
    ROLL_STATUS_CLEARED,
    ROLL_STATUS_RETRACTED,
    ROLL_STATUS_SUSPECTED,
    RuleRecord,
    StatementRecord,
)
from eglass_size_sync.roving_store.service import RovingStoreService


def _default_config_dir() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parents[2], Path.cwd()):
        cfg = parent / "config"
        if (cfg / "sizing_profile.json").is_file() and (cfg / "dryer_bounds.json").is_file():
            return cfg
    return here.parents[2] / "config"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class AlignmentBatchResponse:
    """单次短切毡批次对齐与检查点持久化汇总结果。"""

    snapshot: CheckpointSnapshot
    receipt: BatchReceipt
    sampling: SamplingSummary
    normalization: NormalizationReport
    filtering: OvenFilterReport
    reconciliation: ResidualReconciliation
    verification_id: str | None = None
    statement: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint": self.snapshot.to_summary_dict(),
            "receipt": {
                "batch_id": self.receipt.batch_id,
                "payload_digest": self.receipt.payload_digest,
                "was_duplicate": self.receipt.was_duplicate,
                "created_at": self.receipt.created_at,
                "supplement": self.receipt.supplement,
                "supplement_seq": self.receipt.supplement_seq,
            },
            "sampling": {
                "total_slots": self.sampling.total_slots,
                "valid_slots": self.sampling.valid_slots,
                "empty_belt_slots": self.sampling.empty_belt_slots,
                "pad_slots": self.sampling.pad_slots,
                "out_of_window_slots": self.sampling.out_of_window_slots,
                "zero_weight_slots": self.sampling.zero_weight_slots,
                "slice_count": self.sampling.slice_count,
            },
            "normalization": {
                "rule_version": self.normalization.rule_version,
                "valid_records": self.normalization.valid_records,
                "sentinel_hits": self.normalization.sentinel_hits,
                "extreme_scale_hits": self.normalization.extreme_scale_hits,
                "zero_var_features": list(self.normalization.zero_var_features),
            },
            "filtering": {
                "accepted_count": self.filtering.accepted_count,
                "marine_preserved_count": self.filtering.marine_preserved_count,
                "downweighted_count": self.filtering.downweighted_count,
                "isolated_count": self.filtering.isolated_count,
                "flagged_shards": list(self.filtering.flagged_shards),
            },
            "reconciliation": self.reconciliation.to_dict(),
            "verification_id": self.verification_id,
            "statement": self.statement,
        }


class EglassSizeSyncPipeline:
    """无碱玻纤短切毡浸润剂固着量微批分片聚合与持久化端到端编排器。"""

    def __init__(self, db_path: str | Path = ":memory:", config_dir: str | Path | None = None) -> None:
        cfg_root = Path(config_dir) if config_dir else _default_config_dir()
        profile_path, bounds_path = cfg_root / "sizing_profile.json", cfg_root / "dryer_bounds.json"
        self.sampling = MatSamplingService.from_bounds_file(bounds_path) if bounds_path.is_file() else MatSamplingService()
        self.norm = BinderNormService.from_profile_file(profile_path) if profile_path.is_file() else BinderNormService()
        self.oven_filter = OvenFilterService.from_bounds_file(bounds_path) if bounds_path.is_file() else OvenFilterService()
        self.chopper_sum = ChopperSumService()
        self.coat_accum = CoatAccumService()
        self.store = RovingStoreService(db_path=db_path)
        self.audit = AdhesionAuditService(self.sampling, self.norm, self.oven_filter, self.chopper_sum, self.coat_accum)
        self._sync_initial_rules()

    def _sync_initial_rules(self) -> None:
        for ver in self.norm.list_rule_versions():
            if self.store.get_rule(ver) is None:
                self.store.upsert_rule(self.norm.get_rule(ver))
        for rec in self.store.list_rules():
            self.norm.register_rule(rec.spec)

    def close(self) -> None:
        self.store.close()

    def register_rule(self, rule: NormRuleSpec, expected_revision: int | None = None) -> RuleRecord:
        saved = self.store.upsert_rule(rule, expected_revision=expected_revision)
        self.norm.register_rule(rule)
        return saved

    @staticmethod
    def compute_payload_digest(checkpoint_id: str, rule_version: str, samples: Sequence[RawMatSample]) -> str:
        canonical = sorted((s.sort_tuple(), s.to_dict()) for s in samples)
        body = json.dumps({"checkpoint_id": checkpoint_id, "rule_version": rule_version, "samples": [c[1] for c in canonical]}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(body.encode("utf-8")).hexdigest()[:32]

    # ------------------------------------------------------------- processing

    def _prepare_alignment(
        self, samples: Sequence[RawMatSample], rule: NormRuleSpec, slice_size: int, window: DryingWindow | None
    ) -> dict[str, Any]:
        masked, s_sum = self.sampling.ingest_and_mask(samples, window=window, canonicalize=True)
        sharded_slices = self.sampling.split_by_shard(masked, max(1, slice_size), rule.rule_version)
        slice_total = sum(len(v) for v in sharded_slices.values())
        s_sum = SamplingSummary(
            s_sum.total_slots, s_sum.valid_slots, s_sum.empty_belt_slots, s_sum.pad_slots,
            s_sum.out_of_window_slots, s_sum.zero_weight_slots, slice_total,
        )

        vectors, norm_report = self.norm.transform_records(masked, rule.rule_version)
        filtered, filter_report = self.oven_filter.filter_batch(vectors)

        by_shard: dict[str, list] = {}
        for item in filtered:
            by_shard.setdefault(item.vector.shard_id, []).append(item)
        shard_stats = [self.chopper_sum.aggregate_filtered(by_shard[k], rule.rule_version, k) for k in sorted(by_shard)]

        # 卷级分组：masked / vectors / filtered 三者逐槽位一一对应且同序。
        roll_items: dict[str, list] = {}
        roll_head: dict[str, str] = {}
        roll_shard: dict[str, str] = {}
        for rec, item in zip(masked, filtered):
            rid = rec.sample.roll_id
            roll_items.setdefault(rid, []).append(item)
            roll_head.setdefault(rid, rec.sample.chopper_head)
            roll_shard.setdefault(rid, rec.sample.shard_id)

        input_by_roll: dict[str, list[RawMatSample]] = {}
        for sample in samples:
            input_by_roll.setdefault(sample.roll_id, []).append(sample)

        roll_records: list[dict[str, Any]] = []
        for rid in sorted(roll_items):
            stats = self.chopper_sum.aggregate_filtered(roll_items[rid], rule.rule_version, roll_shard[rid])
            roll_samples = sorted(input_by_roll.get(rid, []), key=lambda s: s.sort_tuple())
            roll_records.append({
                "roll_id": rid,
                "chopper_head": roll_head[rid],
                "shard_id": roll_shard[rid],
                "stats": stats,
                "sample_dicts": [s.to_dict() for s in roll_samples],
            })
        return {
            "masked": masked, "summary": s_sum, "norm_report": norm_report, "filter_report": filter_report,
            "filtered": filtered, "shard_stats": shard_stats, "roll_records": roll_records,
        }

    def _aggregate_shard_rows(self, samples: Sequence[RawMatSample], rule: NormRuleSpec) -> list[Any]:
        """对一批原始采样执行完整确定性链路并按机头分片归约（卷级撤回后重建分片台账用）。"""
        masked, _ = self.sampling.ingest_and_mask(list(samples), canonicalize=True)
        vectors, _ = self.norm.transform_records(masked, rule.rule_version)
        filtered, _ = self.oven_filter.filter_batch(vectors)
        by_shard: dict[str, list] = {}
        for item in filtered:
            by_shard.setdefault(item.vector.shard_id, []).append(item)
        return [self.chopper_sum.aggregate_filtered(by_shard[k], rule.rule_version, k) for k in sorted(by_shard)]

    def _build_statement_record(
        self, store: RovingStoreService, checkpoint_id: str, rule: NormRuleSpec, revision: int, now: str
    ) -> StatementRecord:
        """按对账单口径（活跃+复核合格卷，排除疑似与撤回）从持久化采样完整重跑并出账。"""
        sample_dicts = store.load_roll_sample_dicts(checkpoint_id, statuses=BILLABLE_ROLL_STATUSES)
        samples = [RawMatSample.from_dict(item) for item in sample_dicts]
        if samples:
            masked, _ = self.sampling.ingest_and_mask(samples, canonicalize=True)
            vectors, _ = self.norm.transform_records(masked, rule.rule_version)
            filtered, _ = self.oven_filter.filter_batch(vectors)
            billable_stats = self.chopper_sum.aggregate_filtered(filtered, rule.rule_version, f"STMT-{checkpoint_id}")
            billable_coeffs = self.coat_accum.solve_ridge_closed_form(billable_stats, rule)
            reconciliation = self.audit.reconcile_residuals(filtered, rule, billable_coeffs).to_dict()
        else:
            billable_stats = self.chopper_sum.empty_stats(rule.rule_version, f"STMT-{checkpoint_id}")
            billable_coeffs = self.coat_accum.solve_ridge_closed_form(billable_stats, rule)
            reconciliation = self.audit.reconcile_residuals([], rule, billable_coeffs).to_dict()
        entries = store.list_roll_entries(checkpoint_id)
        included = tuple(sorted({e.roll_id for e in entries if e.status in BILLABLE_ROLL_STATUSES}))
        suspects = tuple(sorted({e.roll_id for e in entries if e.status == ROLL_STATUS_SUSPECTED}))
        retracted = tuple(sorted({e.roll_id for e in entries if e.status == ROLL_STATUS_RETRACTED}))
        excluded = tuple(sorted(set(suspects) | set(retracted)))
        return StatementRecord(
            statement_id=f"STMT-{checkpoint_id}-R{revision}",
            checkpoint_id=checkpoint_id,
            checkpoint_revision=revision,
            rule_version=rule.rule_version,
            scope="billable_active_and_cleared_excluding_suspect_and_retracted",
            included_roll_ids=included,
            excluded_roll_ids=excluded,
            suspect_roll_ids=suspects,
            retracted_roll_ids=retracted,
            valid_samples=billable_stats.valid_count,
            canonical_xor_hex=billable_stats.canonical_xor_hex,
            coefficients=billable_coeffs,
            reconciliation=reconciliation,
            created_at=now,
            stats=billable_stats,
        )

    # ------------------------------------------------------------- alignment

    def align_batch(
        self,
        checkpoint_id: str,
        batch_id: str,
        samples: Sequence[RawMatSample],
        rule_version: str | None = None,
        slice_size: int = 16,
        expected_revision: int | None = None,
        window: DryingWindow | None = None,
        supplement: bool = False,
    ) -> AlignmentBatchResponse:
        rule = self.norm.get_rule(rule_version)
        payload_digest = self.compute_payload_digest(checkpoint_id, rule.rule_version, samples)
        prepared = self._prepare_alignment(samples, rule, slice_size, window)

        response: AlignmentBatchResponse | None = None
        with self.store.transaction() as tx:
            rec_row = tx.tx_get_receipt(batch_id)
            duplicate = False
            supplement_seq = 0
            if rec_row is not None:
                stored_digest = str(rec_row["payload_digest"])
                supplement_digests = tx.tx_supplement_digests(batch_id)
                if stored_digest == payload_digest or payload_digest in supplement_digests:
                    snap_row = tx._conn.execute(
                        "SELECT * FROM checkpoints WHERE checkpoint_id=?", (str(rec_row["checkpoint_id"]),)
                    ).fetchone()
                    snapshot = tx._row_to_snapshot(snap_row)
                    receipt = BatchReceipt(
                        batch_id, payload_digest, str(rec_row["checkpoint_id"]),
                        str(rec_row["rule_version"]), True, str(rec_row["created_at"]),
                    )
                    recon = self.audit.reconcile_residuals(prepared["filtered"], rule, snapshot.coefficients)
                    vrow = tx._conn.execute(
                        "SELECT verification_id FROM batch_verifications WHERE batch_id=? ORDER BY revision DESC LIMIT 1",
                        (batch_id,),
                    ).fetchone()
                    statement = tx.get_statement(str(rec_row["checkpoint_id"]), snapshot.revision)
                    response = AlignmentBatchResponse(
                        snapshot, receipt, prepared["summary"], prepared["norm_report"],
                        prepared["filter_report"], recon,
                        verification_id=str(vrow["verification_id"]) if vrow is not None else None,
                        statement=statement.to_dict() if statement is not None else None,
                    )
                    duplicate = True
                elif supplement:
                    supplement_seq = tx.tx_next_supplement_seq(batch_id)
                else:
                    raise IdempotencyConflictError(
                        f"Batch {batch_id} digest conflict: {stored_digest} != {payload_digest}"
                        "（原批号补报需显式 supplement=True）"
                    )

            if not duplicate and response is None:
                now = _utc_now()
                ckpt = tx.tx_get_checkpoint(checkpoint_id)
                cur_rev = int(ckpt["revision"]) if ckpt else 0
                if expected_revision is not None and cur_rev != expected_revision:
                    raise OptimisticLockError(
                        f"Checkpoint {checkpoint_id} expected revision {expected_revision}, actual {cur_rev}")
                if ckpt is not None and str(ckpt["rule_version"]) != rule.rule_version:
                    raise ValueError(f"Checkpoint {checkpoint_id} locked to {ckpt['rule_version']}, got {rule.rule_version}")

                if rec_row is None:
                    tx.tx_insert_receipt(batch_id, payload_digest, checkpoint_id, rule.rule_version, now)
                    receipt = BatchReceipt(batch_id, payload_digest, checkpoint_id, rule.rule_version, False, now)
                else:
                    # 原批号补报：保留原始回执，追加补报摘要与卷级台账，不判冲突、不去重。
                    tx.tx_insert_supplement(batch_id, supplement_seq, payload_digest, checkpoint_id, now)
                    receipt = BatchReceipt(
                        batch_id, payload_digest, str(rec_row["checkpoint_id"]), rule.rule_version,
                        False, now, supplement=True, supplement_seq=supplement_seq,
                    )

                tx.tx_upsert_shard_rows(checkpoint_id, batch_id, rule.rule_version, prepared["shard_stats"], now)
                for rec in prepared["roll_records"]:
                    tx.tx_upsert_roll_record(
                        checkpoint_id, batch_id, rec["roll_id"], rec["chopper_head"], rec["shard_id"],
                        rule.rule_version, rec["stats"], rec["sample_dicts"], now,
                    )

                snapshot = tx._recompute_checkpoint_in_tx(checkpoint_id, rule, cur_rev + 1, now)
                recon = self.audit.reconcile_residuals(prepared["filtered"], rule, snapshot.coefficients)
                statement = self._build_statement_record(tx, checkpoint_id, rule, snapshot.revision, now)
                tx.tx_upsert_statement(statement)
                tx.tx_set_checkpoint_statement_revision(checkpoint_id, snapshot.revision)
                snapshot = tx._row_to_snapshot(
                    tx._conn.execute("SELECT * FROM checkpoints WHERE checkpoint_id=?", (checkpoint_id,)).fetchone()
                )

                verification_id = f"VER-{batch_id}-R{snapshot.revision}-{payload_digest[:10]}"
                verification = BatchVerificationRecord(
                    verification_id=verification_id, batch_id=batch_id, checkpoint_id=checkpoint_id,
                    revision=snapshot.revision, rule_version=rule.rule_version, payload_digest=payload_digest,
                    reconciliation=recon.to_dict(), created_at=now,
                )
                tx.tx_insert_verification(verification)
                response = AlignmentBatchResponse(
                    snapshot, receipt, prepared["summary"], prepared["norm_report"],
                    prepared["filter_report"], recon,
                    verification_id=verification_id, statement=statement.to_dict(),
                )
        assert response is not None
        return response

    def supplement_batch(
        self,
        checkpoint_id: str,
        batch_id: str,
        samples: Sequence[RawMatSample],
        rule_version: str | None = None,
        slice_size: int = 16,
        expected_revision: int | None = None,
        window: DryingWindow | None = None,
    ) -> AlignmentBatchResponse:
        """以原始批号补报迟到/漏报卷：追加台账并推进同一检查点版本。"""
        return self.align_batch(
            checkpoint_id, batch_id, samples, rule_version=rule_version, slice_size=slice_size,
            expected_revision=expected_revision, window=window, supplement=True,
        )

    def retract_shard(
        self, checkpoint_id: str, shard_id: str, expected_revision: int | None = None,
        reason: str = "late_chopper_retraction", batch_id: str | None = None,
    ) -> RetractionResult:
        ckpt = self.store.get_checkpoint(checkpoint_id)
        if ckpt is None:
            raise KeyError(f"Checkpoint not found: {checkpoint_id}")
        return self.store.retract_shard(
            checkpoint_id, shard_id, self.norm.get_rule(ckpt.rule_version), expected_revision, reason, batch_id)

    # ------------------------------------------------------- roll disposition

    def _apply_roll_status_atomic(
        self,
        checkpoint_id: str,
        roll_id: str,
        new_status: str,
        expected_revision: int | None,
        reason: str,
        batch_id: str | None,
    ) -> RollMutationResult:
        """卷级处置原子提交：状态变更 →（撤回时）重建该批次分片台账 → 重算检查点 → 同版对账单 → 处置历史。"""
        now = _utc_now()
        action_name = ROLL_DISPOSITION_ACTIONS.get(new_status, new_status)
        with self.store.transaction() as tx:
            ckpt = tx.tx_get_checkpoint(checkpoint_id)
            if ckpt is None:
                raise KeyError(f"Checkpoint not found: {checkpoint_id}")
            cur_rev = int(ckpt["revision"])
            if expected_revision is not None and cur_rev != expected_revision:
                raise OptimisticLockError(
                    f"Checkpoint {checkpoint_id} expected revision {expected_revision}, actual {cur_rev}")
            rule = self.norm.get_rule(str(ckpt["rule_version"]))
            if str(ckpt["rule_version"]) != rule.rule_version:
                raise ValueError(
                    f"Rule mismatch on roll mutation: {ckpt['rule_version']} != {rule.rule_version}")

            affected, old_statuses = tx.tx_apply_roll_status(
                checkpoint_id, roll_id, new_status, now, reason, batch_id)
            target_batch = batch_id or tx.tx_find_roll_batch(checkpoint_id, roll_id)
            was_retracted = ROLL_STATUS_RETRACTED in old_statuses
            # 撤回或从撤回态恢复都会改变台账口径：用该批次当前未撤回卷重建分片行，
            # 保证检查点（分片合并）与对账单（卷采样重跑）始终同源同版。
            if new_status == ROLL_STATUS_RETRACTED or was_retracted:
                if target_batch is not None:
                    sample_dicts = tx.tx_batch_roll_sample_dicts(
                        checkpoint_id, target_batch, [ROLL_STATUS_RETRACTED])
                    remaining_samples = [RawMatSample.from_dict(item) for item in sample_dicts]
                    rebuilt_shards = self._aggregate_shard_rows(remaining_samples, rule)
                    tx.tx_replace_batch_shard_rows(
                        checkpoint_id, target_batch, rule.rule_version, rebuilt_shards, now)

            snapshot = tx._recompute_checkpoint_in_tx(checkpoint_id, rule, cur_rev + 1, now)
            statement = self._build_statement_record(tx, checkpoint_id, rule, snapshot.revision, now)
            tx.tx_upsert_statement(statement)
            tx.tx_set_checkpoint_statement_revision(checkpoint_id, snapshot.revision)
            tx.tx_insert_disposition(
                checkpoint_id, roll_id, target_batch, ",".join(old_statuses) or ROLL_STATUS_ACTIVE,
                new_status, reason, snapshot.revision, now)
            snapshot = tx._row_to_snapshot(
                tx._conn.execute("SELECT * FROM checkpoints WHERE checkpoint_id=?", (checkpoint_id,)).fetchone()
            )
            return RollMutationResult(
                checkpoint_id=checkpoint_id, roll_id=roll_id, action=action_name,
                previous_revision=cur_rev, new_revision=snapshot.revision, reason=reason,
                snapshot=snapshot, statement=statement, affected_rolls=affected,
            )

    def retract_roll(
        self,
        checkpoint_id: str,
        roll_id: str,
        expected_revision: int | None = None,
        reason: str = "roll_spray_fault_retraction",
        batch_id: str | None = None,
    ) -> RollMutationResult:
        """按卷撤回故障样本：只剔除该卷，同一机头后续合格卷保留在台账中。"""
        return self._apply_roll_status_atomic(
            checkpoint_id, roll_id, ROLL_STATUS_RETRACTED, expected_revision, reason, batch_id)

    def set_roll_disposition(
        self,
        checkpoint_id: str,
        roll_id: str,
        status: str,
        expected_revision: int | None = None,
        reason: str = "manual_roll_disposition",
        batch_id: str | None = None,
    ) -> RollMutationResult:
        """设置卷处置状态（suspected/cleared/active），台账与对账单同版提交。"""
        if status not in (ROLL_STATUS_ACTIVE, ROLL_STATUS_SUSPECTED, ROLL_STATUS_CLEARED, ROLL_STATUS_RETRACTED):
            raise ValueError(f"Unsupported roll status: {status}")
        return self._apply_roll_status_atomic(
            checkpoint_id, roll_id, status, expected_revision, reason, batch_id)

    def mark_roll_suspect(
        self, checkpoint_id: str, roll_id: str, expected_revision: int | None = None,
        reason: str = "fault_scope_unclear_suspect_quarantine",
    ) -> RollMutationResult:
        """标记疑似坏卷：仍计入台账报数，但从对账单口径剔除。"""
        return self.set_roll_disposition(
            checkpoint_id, roll_id, ROLL_STATUS_SUSPECTED, expected_revision, reason)

    def clear_roll_suspect(
        self, checkpoint_id: str, roll_id: str, expected_revision: int | None = None,
        reason: str = "fault_scope_cleared_roll_qualified",
    ) -> RollMutationResult:
        """复核合格后解除疑似：重新纳入对账单。"""
        return self.set_roll_disposition(
            checkpoint_id, roll_id, ROLL_STATUS_CLEARED, expected_revision, reason)

    # ------------------------------------------------------------- queries

    def get_checkpoint_detail(self, checkpoint_id: str) -> dict[str, Any] | None:
        return self.store.get_checkpoint_detail(checkpoint_id)

    def list_verifications(self, batch_id: str | None = None, checkpoint_id: str | None = None) -> list[BatchVerificationRecord]:
        return self.store.list_verifications(batch_id=batch_id, checkpoint_id=checkpoint_id)

    def get_verification(self, verification_id: str) -> BatchVerificationRecord | None:
        return self.store.get_verification(verification_id)

    def list_statements(self, checkpoint_id: str) -> list[StatementRecord]:
        return self.store.list_statements(checkpoint_id)

    def get_statement(self, checkpoint_id: str, revision: int | None = None) -> StatementRecord | None:
        return self.store.get_statement(checkpoint_id, revision)

    # ------------------------------------------------------------ recompute

    @staticmethod
    def _measured(fn: Any) -> tuple[Any, float, float]:
        tracing_started = not tracemalloc.is_tracing()
        if tracing_started:
            tracemalloc.start()
        tracemalloc.reset_peak()
        t0 = time.perf_counter()
        result = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if tracing_started:
            tracemalloc.stop()
        return result, elapsed_ms, peak_bytes / 1024.0

    def recompute_batch(self, batch_id: str, raw_verify: bool = True) -> BatchRecomputeReport:
        """重算单个批次：默认合并卷级定点充分统计量；raw_verify=True 时再用持久化采样全链重跑对拍。

        重算结果与“仅用当时有效卷重跑”严格一致：卷级统计正是同一批槽位经同一
        掩码/缩放/裁决/定点归约的分区结果，整数累加满足结合律。
        """
        verifications = self.store.list_verifications(batch_id=batch_id)
        checkpoint_id = verifications[-1].checkpoint_id if verifications else ""
        rule_version = verifications[-1].rule_version if verifications else self.norm.default_version
        rule = self.norm.get_rule(rule_version)
        stored_stats = self.store.roll_stats_for_batch(batch_id)
        if not stored_stats:
            raise KeyError(f"No roll ledger for batch {batch_id}")
        entry_counts = {
            e.batch_id: e.sample_count for e in (self.store.list_roll_entries(checkpoint_id) if checkpoint_id else [])
        }
        sample_count = entry_counts.get(batch_id, 0)

        def work() -> tuple[Any, Any]:
            merged = self.chopper_sum.merge_shards(stored_stats, merged_shard_id=f"RECOMPUTE-{batch_id}")
            raw_stats = None
            if raw_verify:
                dicts = self.store.roll_sample_dicts_for_batch(batch_id)
                samples = [RawMatSample.from_dict(item) for item in dicts]
                masked, _ = self.sampling.ingest_and_mask(samples, canonicalize=True)
                vectors, _ = self.norm.transform_records(masked, rule.rule_version)
                filtered, _ = self.oven_filter.filter_batch(vectors)
                raw_stats = self.chopper_sum.aggregate_filtered(filtered, rule.rule_version, f"RAW-{batch_id}")
            return merged, raw_stats

        # 批次重算热路径不自行开启 tracemalloc，避免度量本身把耗时放大到预算之外；
        # 仅当外部基准已在追踪内存时顺带记录峰值。
        t0 = time.perf_counter()
        merged, raw_stats = work()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak_kb = 0.0
        if tracemalloc.is_tracing():
            _, peak_bytes = tracemalloc.get_traced_memory()
            peak_kb = peak_bytes / 1024.0
        if raw_stats is not None:
            stats_identical = (
                raw_stats.valid_count == merged.valid_count
                and raw_stats.weight_q == merged.weight_q
                and raw_stats.xtx_q == merged.xtx_q
                and raw_stats.xty_q == merged.xty_q
                and raw_stats.target_moment == merged.target_moment
                and raw_stats.feature_moments == merged.feature_moments
                and raw_stats.canonical_xor_hex == merged.canonical_xor_hex
            )
            rerun_digest = raw_stats.canonical_xor_hex
            coeff_stored = self.coat_accum.solve_ridge_closed_form(merged, rule)
            coeff_raw = self.coat_accum.solve_ridge_closed_form(raw_stats, rule)
            max_coeff_diff = max(
                abs(a - b) for a, b in zip(coeff_stored.weights, coeff_raw.weights)
            )
            max_coeff_diff = max(max_coeff_diff, abs(coeff_stored.bias - coeff_raw.bias))
            sample_count = len(self.store.roll_sample_dicts_for_batch(batch_id))
        else:
            stats_identical = True
            rerun_digest = merged.canonical_xor_hex
            max_coeff_diff = 0.0

        report = BatchRecomputeReport(
            batch_id=batch_id, checkpoint_id=checkpoint_id, matched=stats_identical,
            raw_verified=raw_verify, roll_count=len(stored_stats), sample_count=sample_count,
            valid_count=merged.valid_count, stored_canonical_xor_hex=merged.canonical_xor_hex,
            rerun_canonical_xor_hex=rerun_digest, stats_identical=stats_identical,
            elapsed_ms=elapsed_ms, peak_kb=peak_kb, max_coeff_diff=max_coeff_diff,
            detail={"rule_version": rule.rule_version},
        )
        self.store.save_verification_recompute(batch_id, report)
        return report

    def recalculate_batches(
        self, checkpoint_id: str | None = None, raw_verify: bool = False
    ) -> dict[str, Any]:
        """逐批次重算（流式合并卷级统计，单遍扫描，耗时/内存与撤回重算同阶）。"""
        batch_ids = self.store.list_batch_ids(checkpoint_id)
        reports = [self.recompute_batch(batch_id, raw_verify=raw_verify) for batch_id in batch_ids]
        total_ms = sum(r.elapsed_ms for r in reports)
        peak_kb = max((r.peak_kb for r in reports), default=0.0)
        return {
            "checkpoint_id": checkpoint_id,
            "batch_count": len(reports),
            "all_matched": all(r.matched for r in reports),
            "total_elapsed_ms": round(total_ms, 4),
            "max_peak_kb": round(peak_kb, 2),
            "reports": [r.to_dict() for r in reports],
        }

    def recalculate_checkpoint(self, checkpoint_id: str) -> dict[str, Any]:
        """检查点级重算：与撤回共用同一分片定点合并核心，返回台账签名与卷处置计数。"""
        snapshot = self.store.get_checkpoint(checkpoint_id)
        if snapshot is None:
            raise KeyError(f"Checkpoint not found: {checkpoint_id}")
        rule = self.norm.get_rule(snapshot.rule_version)

        def work() -> CheckpointSnapshot:
            return self.store.rebuild_checkpoint_snapshot(checkpoint_id, rule)

        rebuilt, elapsed_ms, peak_kb = self._measured(work)
        return {
            "checkpoint_id": checkpoint_id,
            "revision": snapshot.revision,
            "canonical_xor_hex": rebuilt.canonical_xor_hex,
            "valid_samples": rebuilt.valid_samples,
            "active_shards": rebuilt.active_shards,
            "retracted_shards": rebuilt.retracted_shards,
            "active_rolls": rebuilt.active_rolls,
            "retracted_rolls": rebuilt.retracted_rolls,
            "suspect_rolls": rebuilt.suspect_rolls,
            "cleared_rolls": rebuilt.cleared_rolls,
            "elapsed_ms": round(elapsed_ms, 4),
            "peak_kb": round(peak_kb, 2),
        }

    # ------------------------------------------------------------- demos

    def run_demo(self) -> dict[str, Any]:
        samples = self.audit.generate_synthetic_rolls(rolls=24, slots_per_roll=5, seed=1411)
        res = self.align_batch("CKPT-LINE-A", "BATCH-DEMO-001", samples, self.norm.default_version, slice_size=12)
        eq = self.audit.verify_five_state_equivalence(samples, self.norm.default_version, slice_size=11)
        retracted = self.retract_shard("CKPT-LINE-A", "SH-CH-B2", res.snapshot.revision, "demo_late_chopper_head_retract")
        return {
            "alignment": res.to_dict(),
            "five_state_equivalence": {
                "passed": eq.passed,
                "digest_identical": eq.digest_identical,
                "max_moment_diff": eq.max_moment_diff,
                "max_coeff_diff": eq.max_coeff_diff,
                "max_step_diff": eq.max_step_diff,
            },
            "retraction": retracted.to_dict(),
        }

    def run_bench(self, rolls: int = 400, slice_size: int = 32, rule_version: str | None = None) -> BenchmarkReport:
        return self.audit.run_benchmark(rolls=rolls, slice_size=slice_size, rule_version=rule_version)

    def run_fault_replay(self) -> dict[str, Any]:
        base = self.audit.generate_synthetic_rolls(rolls=16, slots_per_roll=4, seed=2026)
        padded = self.sampling.append_belt_padding(base, pad_count=10, pad_value=-77.0)
        eq_base = self.audit.verify_five_state_equivalence(base, slice_size=5)
        eq_pad = self.audit.verify_five_state_equivalence(padded, slice_size=5)
        pad_ok = eq_base.outcomes[0].canonical_xor_hex == eq_pad.outcomes[0].canonical_xor_hex and eq_base.outcomes[0].closed_weights == eq_pad.outcomes[0].closed_weights

        # 使用 1e9 + delta 检验锚点平移二阶矩与精确去偏置序列的方差一致性
        shifted = [1e9 + i * 1e-4 for i in range(1, 21)]
        exact_offsets = [v - 1e9 for v in shifted]
        offset_var_err = abs(self.chopper_sum.reduce_scalar_series(shifted).variance() - self.chopper_sum.reduce_scalar_series(exact_offsets).variance())

        first = self.align_batch("CKPT-FAULT", "BATCH-FLT-01", base, expected_revision=0)
        dup = self.align_batch("CKPT-FAULT", "BATCH-FLT-01", base)
        conflict_ok = lock_ok = ver_ok = False
        try:
            self.align_batch("CKPT-FAULT", "BATCH-FLT-01", base[:8])
        except IdempotencyConflictError:
            conflict_ok = True
        try:
            self.align_batch("CKPT-FAULT", "BATCH-FLT-02", base[:4], expected_revision=0)
        except OptimisticLockError:
            lock_ok = True
        try:
            self.coat_accum.accumulate_shard(self.coat_accum.init_state(self.norm.get_rule("sizing-v2.4")), self.chopper_sum.empty_stats("sizing-v3.0", "SH-V30"))
        except VersionLockError:
            ver_ok = True

        ret = self.retract_shard("CKPT-FAULT", "SH-CH-A2", first.snapshot.revision, "fault_replay_nozzle_retract")
        rem_eq = self.audit.verify_five_state_equivalence([s for s in base if s.shard_id != "SH-CH-A2"], slice_size=7)
        rollback_ok = ret.snapshot.canonical_xor_hex == rem_eq.outcomes[0].canonical_xor_hex and abs(ret.snapshot.coefficients.bias - rem_eq.outcomes[0].closed_bias) <= 1e-12

        checks = [eq_base.passed, eq_pad.passed, pad_ok, offset_var_err <= 1e-18, dup.receipt.was_duplicate, conflict_ok, lock_ok, ver_ok, rollback_ok]
        return {
            "five_state_passed": eq_base.passed and eq_pad.passed,
            "padding_mask_invariant": pad_ok,
            "large_offset_variance_error": offset_var_err,
            "idempotent_replay_marked": dup.receipt.was_duplicate,
            "idempotency_conflict_blocked": conflict_ok,
            "optimistic_lock_blocked": lock_ok,
            "version_lock_blocked": ver_ok,
            "late_shard_rollback_exact": rollback_ok,
            "all_passed": all(checks),
        }

    # ----------------------------------------------------- incident replay

    @staticmethod
    def _incident_roll(roll_index: int, roll_id: str, head: str, slots: int = 5, fault: bool = False) -> list[RawMatSample]:
        samples: list[RawMatSample] = []
        for slot in range(slots):
            if fault and slot == slots - 1:
                solids, speed, atomizer, oven, binder = 6.4, 24.0, 545.0, 270.0, 4.3
            else:
                solids = round(6.4 + 0.05 * slot, 5)
                speed = round(24.0 + 0.2 * slot, 5)
                atomizer = round(260.0 + 2.0 * slot, 5)
                oven = round(188.0 + 0.5 * slot, 5)
                binder = round(4.25 + 0.03 * slot, 5)
            samples.append(RawMatSample(
                roll_id=roll_id, chopper_head=head, oven_zone="OV-Z1", slot_seq=slot,
                sample_ts_s=120.0 + roll_index * 10.0 + slot * 0.5,
                silane_solids_pct=solids, belt_speed_mpm=speed, atomizer_kpa=atomizer,
                oven_air_c=oven, binder_wt_pct=binder, basis_gsm=300.0,
                belt_occupied=True, is_pad=False, sample_weight=1.0,
                grade_code="standard_csm", shard_id=f"SH-{head}",
            ))
        return samples

    def _oracle_rerun(self, samples: Sequence[RawMatSample], rule: NormRuleSpec) -> tuple[Any, Any]:
        masked, _ = self.sampling.ingest_and_mask(list(samples), canonicalize=True)
        vectors, _ = self.norm.transform_records(masked, rule.rule_version)
        filtered, _ = self.oven_filter.filter_batch(vectors)
        stats = self.chopper_sum.aggregate_filtered(filtered, rule.rule_version, "INCIDENT-ORACLE")
        coeffs = self.coat_accum.solve_ridge_closed_form(stats, rule)
        return stats, coeffs

    def run_incident_replay(self) -> dict[str, Any]:
        """端到端回放“首卷喷雾故障撤回误伤同机头合格卷”事件及五项新保障。"""
        import threading

        rule = self.norm.get_rule("sizing-v2.4")
        ckpt = "CKPT-INCIDENT"
        checks: dict[str, bool] = {}
        details: dict[str, Any] = {}

        # 1) 三个批次：首卷故障 / 同机头后续合格卷按时报数 / 故障范围未清的疑似卷
        b1 = self._incident_roll(0, "RL-INC-001", "CH-A2", fault=True) + self._incident_roll(1, "RL-INC-000", "CH-A1")
        r1 = self.align_batch(ckpt, "BATCH-INC-001", b1, "sizing-v2.4", slice_size=8, expected_revision=0)
        b2 = (self._incident_roll(2, "RL-INC-002", "CH-A2") + self._incident_roll(3, "RL-INC-003", "CH-A2")
              + self._incident_roll(4, "RL-INC-004", "CH-A2"))
        r2 = self.align_batch(ckpt, "BATCH-INC-002", b2, "sizing-v2.4", slice_size=8, expected_revision=r1.snapshot.revision)
        b3 = (self._incident_roll(5, "RL-INC-005", "CH-A2") + self._incident_roll(6, "RL-INC-006", "CH-A2")
              + self._incident_roll(7, "RL-INC-007", "CH-B1"))
        r3 = self.align_batch(ckpt, "BATCH-INC-003", b3, "sizing-v2.4", slice_size=8, expected_revision=r2.snapshot.revision)
        rev_before = r3.snapshot.revision
        checks["three_batches_committed"] = (r1.snapshot.revision == 1 and r2.snapshot.revision == 2 and r3.snapshot.revision == 3)

        # 2) 旧批次核验结果可回查
        verifs_b1 = self.list_verifications(batch_id="BATCH-INC-001")
        verifs_all = self.list_verifications(checkpoint_id=ckpt)
        checks["verification_history_recoverable"] = (
            len(verifs_b1) == 1 and verifs_b1[0].reconciliation["valid_samples"] > 0
            and len(verifs_all) == 3 and r1.verification_id is not None
        )
        details["verification_ids"] = [v.verification_id for v in verifs_all]

        # 3) 仅撤回首卷：同机头后来合格卷必须保留，且与“仅用其余有效卷重跑”位级一致
        all_samples = b1 + b2 + b3
        keep_after_retract = [s for s in all_samples if s.roll_id != "RL-INC-001"]
        oracle_retract_stats, oracle_retract_coeffs = self._oracle_rerun(keep_after_retract, rule)
        ret = self.retract_roll(ckpt, "RL-INC-001", expected_revision=rev_before,
                                reason="first_roll_spray_fault_roll_scoped")
        entries = {e.roll_id: e for e in self.store.list_roll_entries(ckpt)}
        same_head_kept = all(entries[f"RL-INC-00{i}"].status == "active" for i in (2, 3, 4))
        retract_exact = (
            ret.snapshot.canonical_xor_hex == oracle_retract_stats.canonical_xor_hex
            and ret.snapshot.merged_stats.xtx_q == oracle_retract_stats.xtx_q
            and abs(ret.snapshot.coefficients.bias - oracle_retract_coeffs.bias) <= 1e-12
        )
        checks["roll_scoped_retract_keeps_same_head_good_rolls"] = same_head_kept
        checks["roll_retract_matches_valid_roll_rerun"] = retract_exact
        checks["retracted_roll_only"] = entries["RL-INC-001"].status == "retracted" and ret.affected_rolls == 1
        details["after_retract_revision"] = ret.new_revision
        details["after_retract_valid_samples"] = ret.snapshot.valid_samples
        details["oracle_retract_valid_samples"] = oracle_retract_stats.valid_count

        # 4) 疑似卷：台账仍报数，对账单剔除
        m5 = self.mark_roll_suspect(ckpt, "RL-INC-005", expected_revision=ret.new_revision,
                                     reason="fault_scope_unclear_same_head_window")
        m6 = self.mark_roll_suspect(ckpt, "RL-INC-006", expected_revision=m5.new_revision,
                                    reason="fault_scope_unclear_same_head_window")
        rev_suspect = m6.new_revision
        ledger_valid_with_suspects = m6.snapshot.valid_samples
        oracle_billable_samples = [
            s for s in all_samples
            if s.roll_id not in ("RL-INC-001", "RL-INC-005", "RL-INC-006")
        ]
        oracle_bill_stats, oracle_bill_coeffs = self._oracle_rerun(oracle_billable_samples, rule)
        stmt = m6.statement
        suspect_ok = (
            m6.snapshot.suspect_rolls == 2
            and ledger_valid_with_suspects == ret.snapshot.valid_samples  # 疑似卷仍在台账
            and stmt is not None and stmt.checkpoint_revision == rev_suspect
            and stmt.canonical_xor_hex == oracle_bill_stats.canonical_xor_hex
            and stmt.stats is not None and stmt.stats.xtx_q == oracle_bill_stats.xtx_q
            and abs(stmt.coefficients.bias - oracle_bill_coeffs.bias) <= 1e-12
            and "RL-INC-005" in stmt.excluded_roll_ids and "RL-INC-006" in stmt.excluded_roll_ids
            and "RL-INC-002" in stmt.included_roll_ids
        )
        checks["suspect_rolls_kept_in_ledger_excluded_from_statement"] = suspect_ok
        details["statement_after_suspect"] = stmt.to_dict() if stmt else None

        # 5) 复核解除一卷： cleared 重新进入对账单
        clear5 = self.clear_roll_suspect(ckpt, "RL-INC-005", expected_revision=rev_suspect)
        stmt_clear = clear5.statement
        checks["cleared_roll_rejoins_statement"] = (
            stmt_clear is not None and "RL-INC-005" in stmt_clear.included_roll_ids
            and "RL-INC-006" in stmt_clear.excluded_roll_ids
            and clear5.new_revision == rev_suspect + 1
        )

        # 6) 原批号补报 + 同载荷幂等 + 异载荷非补报冲突
        supp_samples = self._incident_roll(8, "RL-INC-008", "CH-A2") + self._incident_roll(9, "RL-INC-009", "CH-A2")
        supp = self.supplement_batch(ckpt, "BATCH-INC-002", supp_samples, "sizing-v2.4", slice_size=8,
                                    expected_revision=clear5.new_revision)
        supp_dup = self.align_batch(ckpt, "BATCH-INC-002", supp_samples, "sizing-v2.4", slice_size=8)
        conflict_after_supp = False
        try:
            self.align_batch(ckpt, "BATCH-INC-002", supp_samples[:2], "sizing-v2.4", slice_size=8)
        except IdempotencyConflictError:
            conflict_after_supp = True
        supp_entries = {e.roll_id: e for e in self.store.list_roll_entries(ckpt)}
        checks["original_batch_supplement_accepted"] = (
            supp.receipt.supplement and supp.receipt.supplement_seq == 1
            and supp.snapshot.revision == clear5.new_revision + 1
            and supp_entries["RL-INC-008"].status == "active" and supp_entries["RL-INC-009"].status == "active"
            and supp_dup.receipt.was_duplicate and supp_dup.snapshot.revision == supp.snapshot.revision
            and conflict_after_supp
        )
        details["supplement_revision"] = supp.snapshot.revision

        # 7) 各批次重算与仅用当时有效卷重跑一致（含后来被撤回/疑似的卷，批次口径不变）
        recalc_all = self.recalculate_batches(checkpoint_id=ckpt, raw_verify=True)
        checks["batch_recalc_matches_then_valid_rerun"] = bool(recalc_all["all_matched"])
        details["batch_recalc"] = recalc_all

        # 8) 补报与撤回并发：台账与对账单始终同版
        conc_ckpt = "CKPT-CONC"
        init_rolls: list[RawMatSample] = []
        for i in range(8):
            init_rolls.extend(self._incident_roll(100 + i, f"CC-{i + 1:02d}", "CH-C1", slots=4))
        conc0 = self.align_batch(conc_ckpt, "B-CONC-INIT", init_rolls, "sizing-v2.4", slice_size=8, expected_revision=0)
        conc_errors: list[tuple[str, int, str]] = []
        version_mismatches: list[tuple[int, int]] = []
        reader_stop = threading.Event()
        read_count = 0

        def reader() -> None:
            nonlocal read_count
            while not reader_stop.is_set():
                detail = self.get_checkpoint_detail(conc_ckpt)
                if detail is not None and detail["statement"] is not None:
                    if detail["checkpoint"]["revision"] != detail["statement"]["checkpoint_revision"]:
                        version_mismatches.append(
                            (detail["checkpoint"]["revision"], detail["statement"]["checkpoint_revision"]))
                read_count += 1

        def supplement_worker(idx: int) -> None:
            try:
                extra = (self._incident_roll(200 + idx, f"CS-SUP-{idx}-A", "CH-C1", slots=3)
                         + self._incident_roll(210 + idx, f"CS-SUP-{idx}-B", "CH-C1", slots=3))
                self.align_batch(conc_ckpt, "B-CONC-INIT", extra, "sizing-v2.4", slice_size=8, supplement=True)
            except Exception as exc:  # noqa: BLE001 - 回放需收集全部并发错误
                conc_errors.append(("supplement", idx, repr(exc)))

        def retract_worker(idx: int) -> None:
            try:
                self.retract_roll(conc_ckpt, f"CC-{idx + 1:02d}", reason="concurrent_retract")
            except Exception as exc:  # noqa: BLE001
                conc_errors.append(("retract", idx, repr(exc)))

        reader_thread = threading.Thread(target=reader, daemon=True)
        workers = [threading.Thread(target=supplement_worker, args=(i,)) for i in range(4)]
        workers += [threading.Thread(target=retract_worker, args=(i,)) for i in range(4)]
        reader_thread.start()
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=30)
        reader_stop.set()
        reader_thread.join(timeout=5)

        conc_detail = self.get_checkpoint_detail(conc_ckpt)
        assert conc_detail is not None
        final_rev = conc_detail["checkpoint"]["revision"]
        final_stmt_rev = conc_detail["statement"]["checkpoint_revision"] if conc_detail["statement"] else None
        conc_rolls = conc_detail["rolls"]
        conc_retracted = sum(1 for r in conc_rolls if r["status"] == "retracted")
        checks["concurrent_supplement_retract_no_errors"] = not conc_errors
        checks["concurrent_ledger_statement_same_version"] = (
            not version_mismatches and final_rev == 9 and final_stmt_rev == final_rev
            and conc_retracted == 4 and len(conc_rolls) == 16
        )
        details["concurrency"] = {
            "errors": conc_errors, "version_mismatches": version_mismatches, "reader_reads": read_count,
            "final_revision": final_rev, "final_statement_revision": final_stmt_rev,
            "roll_rows": len(conc_rolls), "retracted_rolls": conc_retracted,
        }

        # 9) 性能预算：同等批量下重算耗时/峰值内存 <= 原撤回路径的 2 倍
        budget = self._measure_recalc_budget()
        details["performance_budget"] = budget
        checks["recalc_within_2x_retract_time"] = budget["time_ratio"] <= 2.0
        checks["recalc_within_2x_retract_memory"] = budget["memory_ratio"] <= 2.0

        all_passed = all(checks.values())
        return {"all_passed": all_passed, "checks": checks, "details": details}

    def _measure_recalc_budget(self) -> dict[str, Any]:
        """构造两份同规模检查点：重算视图 vs 原始分片撤回重算，比较耗时与 tracemalloc 峰值。"""
        rule = self.norm.get_rule("sizing-v2.4")
        rolls = self.audit.generate_synthetic_rolls(rolls=120, slots_per_roll=5, seed=2611)
        by_roll: dict[str, list[RawMatSample]] = {}
        for sample in rolls:
            by_roll.setdefault(sample.roll_id, []).append(sample)
        roll_ids = sorted(by_roll)
        groups = [roll_ids[i:i + 10] for i in range(0, len(roll_ids), 10)]

        rec_ckpt, base_ckpt = "CKPT-BUD-REC", "CKPT-BUD-BASE"
        for idx, group in enumerate(groups):
            group_samples = [s for rid in group for s in by_roll[rid]]
            self.align_batch(rec_ckpt, f"B-BUD-R-{idx:02d}", group_samples, "sizing-v2.4", slice_size=16)
            self.align_batch(base_ckpt, f"B-BUD-B-{idx:02d}", group_samples, "sizing-v2.4", slice_size=16)

        base_detail = self.store.get_checkpoint_detail(base_ckpt)
        base_shard = next(s["shard_id"] for s in (base_detail or {}).get("shards", []) if s["status"] == "active")

        rec_result = self._measured(lambda: self.store.rebuild_checkpoint_snapshot(rec_ckpt, rule))
        rec_ms, rec_kb = rec_result[1], rec_result[2]
        base_result = self._measured(
            lambda: self.store.retract_shard(base_ckpt, base_shard, rule, reason="budget_original_retract"))
        base_ms, base_kb = base_result[1], base_result[2]
        return {
            "rolls": len(roll_ids), "batches": len(groups), "samples": len(rolls),
            "recalc_ms": round(rec_ms, 4), "retract_ms": round(base_ms, 4),
            "recalc_peak_kb": round(rec_kb, 2), "retract_peak_kb": round(base_kb, 2),
            "time_ratio": round(rec_ms / base_ms, 4) if base_ms > 0 else 0.0,
            "memory_ratio": round(rec_kb / base_kb, 4) if base_kb > 0 else 0.0,
        }
