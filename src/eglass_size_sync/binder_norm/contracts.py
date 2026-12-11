from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

FEATURE_NAMES: tuple[str, str, str, str] = ("silane_solids_pct", "belt_speed_mpm", "atomizer_kpa", "oven_air_c")


@dataclass(frozen=True)
class NormRuleSpec:
    """版本化施胶工艺特征缩放与岭回归初始参数规范。"""

    rule_version: str
    feature_means: tuple[float, float, float, float]
    feature_stds: tuple[float, float, float, float]
    missing_sentinels: tuple[float, ...] = (-999.0, -9999.0, 999999.0)
    zero_variance_floor: float = 1e-12
    extreme_exponent_threshold: int = 40
    feature_exp_shifts: tuple[int, int, int, int] = (0, 0, 0, 0)
    ridge_lambda: float = 0.15
    learning_rate: float = 0.08
    grad_clip_norm: float = 2.5
    target_binder_wt_pct: float = 4.25
    init_weights: tuple[float, float, float, float] = (0.42, -0.18, 0.27, -0.11)
    init_bias: float = 4.22

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("feature_means", "feature_stds", "missing_sentinels", "feature_exp_shifts", "init_weights"):
            data[key] = list(data[key])
        return data

    @classmethod
    def from_dict(cls, rule_version: str, payload: dict[str, Any]) -> NormRuleSpec:
        m = tuple(float(v) for v in payload["feature_means"])
        s = tuple(float(v) for v in payload["feature_stds"])
        sh = tuple(int(v) for v in payload.get("feature_exp_shifts", (0, 0, 0, 0)))
        w = tuple(float(v) for v in payload.get("init_weights", (0.42, -0.18, 0.27, -0.11)))
        if not (len(m) == len(s) == len(sh) == len(w) == 4):
            raise ValueError("NormRuleSpec requires exactly 4 feature entries")
        return cls(
            rule_version, (m[0], m[1], m[2], m[3]), (s[0], s[1], s[2], s[3]),
            tuple(float(v) for v in payload.get("missing_sentinels", (-999.0, -9999.0, 999999.0))),
            float(payload.get("zero_variance_floor", 1e-12)), int(payload.get("extreme_exponent_threshold", 40)),
            (sh[0], sh[1], sh[2], sh[3]), float(payload.get("ridge_lambda", 0.15)),
            float(payload.get("learning_rate", 0.08)), float(payload.get("grad_clip_norm", 2.5)),
            float(payload.get("target_binder_wt_pct", 4.25)), (w[0], w[1], w[2], w[3]), float(payload.get("init_bias", 4.22)),
        )


@dataclass(frozen=True)
class FeatureScaleStats:
    """单个施胶特征列在稳健指数平移空间下的统计摘要。"""

    feature_name: str
    valid_count: int
    missing_count: int
    mean: float
    std: float
    exp_shift: int
    zero_var_protected: bool
    extreme_scaled: bool


@dataclass(frozen=True)
class NormalizedMatVector:
    """标准化后的短切毡特征向量及缺失/极端尺度诊断标签。"""

    canonical_key: str
    shard_id: str
    rule_version: str
    features: tuple[float, float, float, float]
    missing_flags: tuple[int, int, int, int]
    raw_values: tuple[float, float, float, float]
    target_binder: float
    target_valid: bool
    basis_gsm: float
    grade_code: str
    effective_weight: float
    is_valid: bool
    scale_tags: tuple[str, ...]


@dataclass(frozen=True)
class NormalizationReport:
    """批次标准化执行报告，记录缺失哨兵与极端尺度命中情况。"""

    rule_version: str
    total_records: int
    valid_records: int
    sentinel_hits: int
    extreme_scale_hits: int
    zero_var_features: tuple[str, ...]
    stats: tuple[FeatureScaleStats, ...]
