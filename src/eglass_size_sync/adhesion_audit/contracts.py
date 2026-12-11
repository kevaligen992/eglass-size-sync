from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ResidualReconciliation:
    """批前与批后浸润剂固着量残差对账报告。"""

    rule_version: str
    valid_samples: int
    total_weight: float
    pre_weighted_mae: float
    post_weighted_mae: float
    pre_weighted_rmse: float
    post_weighted_rmse: float
    rmse_reduction: float
    max_abs_post_residual: float

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        for key, val in raw.items():
            if isinstance(val, float):
                raw[key] = round(val, 8 if key != "total_weight" else 6)
        return raw


@dataclass(frozen=True)
class ModeOutcome:
    """五态批不变对拍中单个执行模式的输出签名。"""

    mode_name: str
    valid_count: int
    canonical_xor_hex: str
    target_mean: float
    target_variance: float
    closed_weights: tuple[float, float, float, float]
    closed_bias: float
    stepped_weights: tuple[float, float, float, float]
    stepped_bias: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["closed_weights"] = list(self.closed_weights)
        data["stepped_weights"] = list(self.stepped_weights)
        return data


@dataclass(frozen=True)
class FiveStateEquivalenceReport:
    """单条/微批/合批/乱序/分片切分五态等价对拍验证报告。"""

    rule_version: str
    passed: bool
    digest_identical: bool
    max_moment_diff: float
    max_coeff_diff: float
    max_step_diff: float
    outcomes: tuple[ModeOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version, "passed": self.passed, "digest_identical": self.digest_identical,
            "max_moment_diff": self.max_moment_diff, "max_coeff_diff": self.max_coeff_diff,
            "max_step_diff": self.max_step_diff, "modes": [item.to_dict() for item in self.outcomes],
        }


@dataclass(frozen=True)
class BenchmarkReport:
    """线性吞吐、分片延迟 P95 与 tracemalloc 峰值内存基准报告。"""

    rolls: int
    total_samples: int
    valid_samples: int
    slice_size: int
    slice_count: int
    total_ms: float
    throughput_samples_per_sec: float
    p50_ms: float
    p95_ms: float
    peak_kb: float
    equivalence_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "rolls": self.rolls, "total_samples": self.total_samples, "valid_samples": self.valid_samples,
            "slice_size": self.slice_size, "slice_count": self.slice_count, "total_ms": round(self.total_ms, 3),
            "throughput_samples_per_sec": round(self.throughput_samples_per_sec, 2),
            "p50_ms": round(self.p50_ms, 4), "p95_ms": round(self.p95_ms, 4),
            "peak_kb": round(self.peak_kb, 2), "equivalence_passed": self.equivalence_passed,
        }
