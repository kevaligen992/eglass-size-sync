from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from eglass_size_sync.binder_norm.contracts import NormRuleSpec
from eglass_size_sync.binder_norm.service import BinderNormService
from eglass_size_sync.chopper_sum.service import ChopperSumService
from eglass_size_sync.coat_accum.contracts import AlignmentCoefficients
from eglass_size_sync.coat_accum.service import CoatAccumService
from eglass_size_sync.mat_sampling.contracts import DryingWindow, RawMatSample
from eglass_size_sync.mat_sampling.service import MatSamplingService
from eglass_size_sync.oven_filter.contracts import FilteredMatVector
from eglass_size_sync.oven_filter.service import OvenFilterService

from .contracts import BenchmarkReport, FiveStateEquivalenceReport, ModeOutcome, ResidualReconciliation


class AdhesionAuditService:
    """浸润剂固着量批前/批后残差对账、五态等价对拍验证与吞吐/P95/内存基准服务。"""

    def __init__(
        self, sampling_svc: MatSamplingService, norm_svc: BinderNormService,
        filter_svc: OvenFilterService, sum_svc: ChopperSumService, accum_svc: CoatAccumService,
    ) -> None:
        self._sampling = sampling_svc
        self._norm = norm_svc
        self._filter = filter_svc
        self._sum = sum_svc
        self._accum = accum_svc

    def reconcile_residuals(
        self, filtered: Sequence[FilteredMatVector], rule: NormRuleSpec, post_coeffs: AlignmentCoefficients
    ) -> ResidualReconciliation:
        pre = AlignmentCoefficients(rule.rule_version, rule.init_weights, rule.init_bias, rule.ridge_lambda, 0, "")
        total_w = pre_abs = post_abs = pre_sq = post_sq = max_post = 0.0
        valid_n = 0
        for item in filtered:
            if not item.is_included:
                continue
            w, y = item.adjudicated_weight, item.vector.target_binder
            ep = abs(pre.predict(item.vector.features) - y)
            ea = abs(post_coeffs.predict(item.vector.features) - y)
            valid_n += 1
            total_w += w
            pre_abs += w * ep
            post_abs += w * ea
            pre_sq += w * ep * ep
            post_sq += w * ea * ea
            max_post = max(max_post, ea)
        if total_w <= 0.0:
            return ResidualReconciliation(rule.rule_version, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        pre_rmse = math.sqrt(pre_sq / total_w)
        post_rmse = math.sqrt(post_sq / total_w)
        return ResidualReconciliation(
            rule.rule_version, valid_n, total_w, pre_abs / total_w, post_abs / total_w,
            pre_rmse, post_rmse, pre_rmse - post_rmse, max_post,
        )

    def _run_mode(
        self, mode_name: str, sample_groups: Sequence[Sequence[RawMatSample]], rule: NormRuleSpec, window: DryingWindow | None = None
    ) -> ModeOutcome:
        shard_stats = []
        for idx, group in enumerate(sample_groups):
            masked, _ = self._sampling.ingest_and_mask(group, window=window, canonicalize=False)
            vectors, _ = self._norm.transform_records(masked, rule_version=rule.rule_version)
            filtered, _ = self._filter.filter_batch(vectors)
            shard_stats.append(self._sum.aggregate_filtered(filtered, rule.rule_version, f"{mode_name}-{idx:03d}"))

        merged = self._sum.merge_shards(shard_stats, f"{mode_name}-MERGED") if shard_stats else self._sum.empty_stats(rule.rule_version, f"{mode_name}-EMPTY")
        closed = self._accum.solve_ridge_closed_form(merged, rule)
        stepped, _ = self._accum.step_over_shards(shard_stats, rule)
        return ModeOutcome(
            mode_name, merged.valid_count, merged.canonical_xor_hex,
            merged.target_moment.mean(), merged.target_moment.variance(),
            closed.weights, closed.bias, stepped.weights, stepped.bias,
        )

    def verify_five_state_equivalence(
        self, samples: Sequence[RawMatSample], rule_version: str | None = None,
        slice_size: int = 7, shuffle_seed: int = 1411, window: DryingWindow | None = None,
    ) -> FiveStateEquivalenceReport:
        rule = self._norm.get_rule(rule_version)
        raw_list = list(samples)
        sz = max(1, slice_size)
        shuffled = list(raw_list)
        random.Random(shuffle_seed).shuffle(shuffled)
        by_shard: dict[str, list[RawMatSample]] = {}
        for item in raw_list:
            by_shard.setdefault(item.shard_id, []).append(item)

        outcomes = (
            self._run_mode("single_record", [[s] for s in raw_list], rule, window),
            self._run_mode("micro_batch", [raw_list[i : i + sz] for i in range(0, len(raw_list), sz)], rule, window),
            self._run_mode("full_batch", [raw_list], rule, window),
            self._run_mode("shuffled_order", [shuffled[i : i + sz + 2] for i in range(0, len(shuffled), sz + 2)], rule, window),
            self._run_mode("sharded_split", [by_shard[k] for k in sorted(by_shard)], rule, window),
        )
        ref = outcomes[0]
        digest_ok = all(o.canonical_xor_hex == ref.canonical_xor_hex and o.valid_count == ref.valid_count for o in outcomes[1:])
        max_moment = max(
            (max(abs(o.target_mean - ref.target_mean), abs(o.target_variance - ref.target_variance)) for o in outcomes[1:]),
            default=0.0,
        )
        max_coeff = max(
            (max(abs(o.closed_bias - ref.closed_bias), *(abs(a - b) for a, b in zip(o.closed_weights, ref.closed_weights))) for o in outcomes[1:]),
            default=0.0,
        )
        max_step = max(
            (max(abs(o.stepped_bias - ref.stepped_bias), *(abs(a - b) for a, b in zip(o.stepped_weights, ref.stepped_weights))) for o in outcomes[1:]),
            default=0.0,
        )
        passed = digest_ok and max_moment <= 1e-12 and max_coeff <= 1e-12 and max_step <= 1e-12
        return FiveStateEquivalenceReport(rule.rule_version, passed, digest_ok, max_moment, max_coeff, max_step, outcomes)

    @staticmethod
    def generate_synthetic_rolls(
        rolls: int = 120, slots_per_roll: int = 6, seed: int = 1411, include_anomalies: bool = True
    ) -> list[RawMatSample]:
        rng = random.Random(seed)
        samples: list[RawMatSample] = []
        heads = ("CH-A1", "CH-A2", "CH-B1", "CH-B2")
        zones = ("OV-Z1", "OV-Z2", "OV-Z3")

        for r_idx in range(rolls):
            roll_id = f"RL-{r_idx + 1:04d}"
            is_marine = include_anomalies and (r_idx % 17 == 5)
            for s_idx in range(slots_per_roll):
                head = heads[(r_idx + s_idx) % len(heads)]
                zone = zones[s_idx % len(zones)]
                shard_id = f"SH-{head}"
                ts_s = 120.0 + r_idx * 4.5 + s_idx * 0.5
                if include_anomalies and (r_idx % 13 == 3 and s_idx == slots_per_roll - 1):
                    samples.append(RawMatSample(roll_id, head, zone, s_idx, ts_s, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, r_idx % 2 == 0, 0.0, "empty_gap", shard_id))
                    continue

                solids = 6.4 + rng.uniform(-1.1, 1.1)
                belt_speed = rng.uniform(11.5, 16.5) if is_marine else (24.0 + rng.uniform(-4.0, 4.0))
                atomizer = 260.0 + rng.uniform(-28.0, 28.0)
                oven_c = 188.0 + rng.uniform(-10.0, 10.0)
                if include_anomalies and (r_idx % 23 == 7 and s_idx == 2):
                    atomizer = 545.0
                if include_anomalies and (r_idx % 29 == 11 and s_idx == 1):
                    solids = -999.0

                z0 = 0.0 if solids == -999.0 else (solids - 6.4) / 0.85
                z1, z2, z3 = (belt_speed - 24.0) / 3.2, (atomizer - 260.0) / 24.0, (oven_c - 188.0) / 9.5
                binder = max(1.2, min(10.2, 4.25 + 0.52 * z0 - 0.24 * z1 + 0.31 * z2 - 0.12 * z3 + rng.uniform(-0.08, 0.08)))
                samples.append(
                    RawMatSample(
                        roll_id, head, zone, s_idx, ts_s, round(solids, 5), round(belt_speed, 5), round(atomizer, 5),
                        round(oven_c, 5), round(binder, 5), 680.0 if is_marine else 300.0, True, False, 1.0,
                        "high_gsm_marine" if is_marine else "standard_csm", shard_id,
                    )
                )
        return samples

    @staticmethod
    def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
        if not sorted_vals:
            return 0.0
        return float(sorted_vals[min(len(sorted_vals) - 1, max(0, int(math.ceil(pct * len(sorted_vals))) - 1))])

    def run_benchmark(self, rolls: int = 400, slice_size: int = 32, rule_version: str | None = None) -> BenchmarkReport:
        rule = self._norm.get_rule(rule_version)
        samples = self.generate_synthetic_rolls(rolls=rolls, slots_per_roll=5, seed=1411)
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()

        t_start = time.perf_counter()
        masked, _ = self._sampling.ingest_and_mask(samples)
        slices = self._sampling.partition_micro_batches(masked, max(1, slice_size), rule.rule_version)
        latencies: list[float] = []
        shard_stats = []
        for sl in slices:
            s0 = time.perf_counter()
            vecs, _ = self._norm.transform_records(sl.records, rule.rule_version)
            flt, _ = self._filter.filter_batch(vecs)
            shard_stats.append(self._sum.aggregate_filtered(flt, rule.rule_version, f"BENCH-{sl.slice_index:04d}"))
            latencies.append((time.perf_counter() - s0) * 1000.0)

        merged = self._sum.merge_shards(shard_stats, "BENCH-MERGED")
        self._accum.solve_ridge_closed_form(merged, rule)
        self._accum.step_over_shards(shard_stats, rule)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

        sorted_lat = sorted(latencies)
        throughput = (len(samples) / (total_ms / 1000.0)) if total_ms > 0 else 0.0
        eq = self.verify_five_state_equivalence(samples[: min(len(samples), 60)], rule.rule_version, min(9, max(2, slice_size)))
        return BenchmarkReport(
            rolls, len(samples), merged.valid_count, slice_size, len(slices), total_ms, throughput,
            self._percentile(sorted_lat, 0.50), self._percentile(sorted_lat, 0.95), peak_bytes / 1024.0, eq.passed,
        )
