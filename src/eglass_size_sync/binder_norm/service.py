from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from eglass_size_sync.mat_sampling.contracts import MaskedMatRecord

from .contracts import FEATURE_NAMES, FeatureScaleStats, NormRuleSpec, NormalizationReport, NormalizedMatVector


class BinderNormService:
    """版本化偶联剂/网带/雾化/烘温特征缩放、缺失哨兵隔离与极端尺度稳健变换服务。"""

    def __init__(self, rules: dict[str, NormRuleSpec] | None = None, default_version: str = "sizing-v2.4") -> None:
        self._rules: dict[str, NormRuleSpec] = dict(rules or {})
        self._default_version = default_version
        if not self._rules:
            self._rules[default_version] = NormRuleSpec(default_version, (6.4, 24.0, 260.0, 188.0), (0.85, 3.2, 24.0, 9.5))

    @classmethod
    def from_profile_file(cls, profile_path: str | Path) -> BinderNormService:
        raw = json.loads(Path(profile_path).read_text(encoding="utf-8"))
        sentinels = tuple(float(v) for v in raw.get("missing_sentinels", (-999.0, -9999.0, 999999.0)))
        zero_floor = float(raw.get("zero_variance_floor", 1e-12))
        exp_thresh = int(raw.get("extreme_exponent_threshold", 40))
        default_ver = str(raw.get("default_rule_version", "sizing-v2.4"))
        rules: dict[str, NormRuleSpec] = {}
        for ver, cfg in raw.get("rules", {}).items():
            merged = {**cfg}
            merged.setdefault("missing_sentinels", sentinels)
            merged.setdefault("zero_variance_floor", zero_floor)
            merged.setdefault("extreme_exponent_threshold", exp_thresh)
            rules[str(ver)] = NormRuleSpec.from_dict(str(ver), merged)
        return cls(rules=rules, default_version=default_ver)

    @property
    def default_version(self) -> str:
        return self._default_version

    def register_rule(self, rule: NormRuleSpec) -> None:
        self._rules[rule.rule_version] = rule

    def get_rule(self, rule_version: str | None = None) -> NormRuleSpec:
        ver = rule_version or self._default_version
        if ver not in self._rules:
            raise KeyError(f"Unknown sizing rule version: {ver}")
        return self._rules[ver]

    def list_rule_versions(self) -> list[str]:
        return sorted(self._rules)

    @staticmethod
    def is_missing_value(value: float, sentinels: Sequence[float]) -> bool:
        return (not math.isfinite(value)) or any(abs(value - marker) <= 1e-9 for marker in sentinels)

    @staticmethod
    def _binary_exp_abs(value: float) -> int:
        return 0 if value == 0.0 else math.frexp(abs(value))[1]

    def fit_column_stats(
        self,
        feature_name: str,
        values: Sequence[float],
        sentinels: Sequence[float],
        zero_variance_floor: float = 1e-12,
        extreme_exp_threshold: int = 40,
    ) -> FeatureScaleStats:
        clean = [float(v) for v in values if not self.is_missing_value(v, sentinels)]
        missing_cnt = len(values) - len(clean)
        if not clean:
            return FeatureScaleStats(feature_name, 0, missing_cnt, 0.0, 1.0, 0, True, False)

        nonzero_exps = [self._binary_exp_abs(v) for v in clean if v != 0.0]
        exp_shift = max(nonzero_exps) if nonzero_exps else 0
        extreme_bits = int(round(extreme_exp_threshold * 3.321928))
        extreme_scaled = abs(exp_shift) >= extreme_bits
        applied_shift = exp_shift if extreme_scaled else 0

        scaled = [math.ldexp(v, -applied_shift) for v in clean]
        anchor = min(scaled)
        n = len(scaled)
        mean_scaled = anchor + math.fsum(v - anchor for v in scaled) / n
        var_scaled = max(0.0, math.fsum((v - mean_scaled) ** 2 for v in scaled) / n)
        std_scaled = math.sqrt(var_scaled)
        zero_var_protected = std_scaled < zero_variance_floor
        return FeatureScaleStats(
            feature_name, n, missing_cnt, mean_scaled, 1.0 if zero_var_protected else std_scaled, applied_shift, zero_var_protected, extreme_scaled
        )

    def fit_rule_from_records(
        self,
        records: Sequence[MaskedMatRecord],
        rule_version: str,
        base_rule: NormRuleSpec | None = None,
    ) -> tuple[NormRuleSpec, list[FeatureScaleStats]]:
        ref = base_rule or self.get_rule(self._default_version)
        cols: list[list[float]] = [[], [], [], []]
        for rec in records:
            if rec.is_valid:
                ft = rec.sample.feature_tuple()
                for idx in range(4):
                    cols[idx].append(ft[idx])

        stats = [
            self.fit_column_stats(name, cols[idx], ref.missing_sentinels, ref.zero_variance_floor, ref.extreme_exponent_threshold)
            for idx, name in enumerate(FEATURE_NAMES)
        ]
        fitted = NormRuleSpec(
            rule_version,
            (stats[0].mean, stats[1].mean, stats[2].mean, stats[3].mean),
            (stats[0].std, stats[1].std, stats[2].std, stats[3].std),
            ref.missing_sentinels, ref.zero_variance_floor, ref.extreme_exponent_threshold,
            (stats[0].exp_shift, stats[1].exp_shift, stats[2].exp_shift, stats[3].exp_shift),
            ref.ridge_lambda, ref.learning_rate, ref.grad_clip_norm, ref.target_binder_wt_pct, ref.init_weights, ref.init_bias,
        )
        self.register_rule(fitted)
        return fitted, stats

    def _normalize_scalar(
        self, raw_val: float, mean_val: float, std_val: float, exp_shift: int, rule: NormRuleSpec
    ) -> tuple[float, int, str | None]:
        if self.is_missing_value(raw_val, rule.missing_sentinels):
            return 0.0, 1, "missing_sentinel"
        if std_val < rule.zero_variance_floor or not math.isfinite(std_val):
            return 0.0, 0, "zero_var_guard"

        scaled_val = math.ldexp(raw_val, -exp_shift) if exp_shift != 0 else raw_val
        extreme_bits = int(round(rule.extreme_exponent_threshold * 3.321928))
        if scaled_val != 0.0:
            exp2 = self._binary_exp_abs(scaled_val)
            if exp2 >= extreme_bits:
                mant, _ = math.frexp(abs(scaled_val))
                return round(math.copysign(6.0 + min(exp2 / 64.0, 16.0) + mant, scaled_val), 12), 0, "extreme_high_clamped"
            if exp2 <= -extreme_bits:
                mant, _ = math.frexp(abs(scaled_val))
                base_z = (0.0 - mean_val) / std_val
                base_z = base_z if math.isfinite(base_z) else 0.0
                return round(base_z + math.copysign(mant * 1e-9, scaled_val), 12), 0, "extreme_low_stabilized"

        z = (scaled_val - mean_val) / std_val
        if not math.isfinite(z):
            return 0.0, 0, "non_finite_guard"
        return z, 0, ("extreme_shifted" if exp_shift != 0 else None)

    def transform_records(
        self,
        records: Sequence[MaskedMatRecord],
        rule_version: str | None = None,
    ) -> tuple[list[NormalizedMatVector], NormalizationReport]:
        rule = self.get_rule(rule_version)
        vectors: list[NormalizedMatVector] = []
        sentinel_hits = 0
        extreme_hits = 0
        valid_count = 0
        zero_var_cols = {FEATURE_NAMES[i] for i, s in enumerate(rule.feature_stds) if s < rule.zero_variance_floor}

        for rec in records:
            raw_ft = rec.sample.feature_tuple()
            if not rec.is_valid:
                vectors.append(
                    NormalizedMatVector(
                        rec.canonical_key, rec.sample.shard_id, rule.rule_version, (0.0, 0.0, 0.0, 0.0),
                        (0, 0, 0, 0), raw_ft, 0.0, False, rec.sample.basis_gsm, rec.sample.grade_code, 0.0, False, ("masked_slot",)
                    )
                )
                continue

            norm_vals, miss_flags, tags = [], [], []
            for col in range(4):
                z, is_miss, tag = self._normalize_scalar(raw_ft[col], rule.feature_means[col], rule.feature_stds[col], rule.feature_exp_shifts[col], rule)
                norm_vals.append(z)
                miss_flags.append(is_miss)
                sentinel_hits += is_miss
                if tag:
                    tags.append(f"{FEATURE_NAMES[col]}:{tag}")
                    if "extreme" in tag:
                        extreme_hits += 1
                    if tag == "zero_var_guard":
                        zero_var_cols.add(FEATURE_NAMES[col])

            target_raw = float(rec.sample.binder_wt_pct)
            target_miss = self.is_missing_value(target_raw, rule.missing_sentinels)
            if target_miss:
                sentinel_hits += 1
                tags.append("binder_wt_pct:missing_sentinel")
            vec_valid = (not target_miss) and (sum(miss_flags) < 4)
            valid_count += int(vec_valid)
            vectors.append(
                NormalizedMatVector(
                    rec.canonical_key, rec.sample.shard_id, rule.rule_version,
                    (norm_vals[0], norm_vals[1], norm_vals[2], norm_vals[3]),
                    (miss_flags[0], miss_flags[1], miss_flags[2], miss_flags[3]),
                    raw_ft, 0.0 if target_miss else target_raw, not target_miss,
                    rec.sample.basis_gsm, rec.sample.grade_code,
                    rec.effective_weight if vec_valid else 0.0, vec_valid, tuple(tags),
                )
            )

        col_stats = tuple(
            FeatureScaleStats(
                FEATURE_NAMES[i], valid_count, sum(1 for v in vectors if v.is_valid and v.missing_flags[i] == 1),
                rule.feature_means[i], rule.feature_stds[i], rule.feature_exp_shifts[i],
                FEATURE_NAMES[i] in zero_var_cols, rule.feature_exp_shifts[i] != 0,
            )
            for i in range(4)
        )
        return vectors, NormalizationReport(rule.rule_version, len(vectors), valid_count, sentinel_hits, extreme_hits, tuple(sorted(zero_var_cols)), col_stats)
