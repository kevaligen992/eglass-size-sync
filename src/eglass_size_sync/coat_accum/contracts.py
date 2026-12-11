from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from eglass_size_sync.chopper_sum.contracts import AUGMENTED_DIM


class VersionLockError(ValueError):
    """施胶工艺规则版本不匹配导致的梯度累积锁错误。"""


@dataclass(frozen=True)
class CoatAccumState:
    """版本锁定的微批梯度累积器状态。"""

    rule_version: str
    weights: tuple[float, float, float, float]
    bias: float
    step_count: int = 0
    accum_xtx_q: tuple[tuple[int, ...], ...] = tuple((0,) * AUGMENTED_DIM for _ in range(AUGMENTED_DIM))
    accum_xty_q: tuple[int, ...] = (0,) * AUGMENTED_DIM
    accum_weight_q: int = 0
    accum_valid_count: int = 0
    pending_micro_batches: int = 0
    last_grad_norm: float = 0.0
    last_clipped: bool = False

    def theta(self) -> tuple[float, float, float, float, float]:
        return (self.weights[0], self.weights[1], self.weights[2], self.weights[3], self.bias)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "weights": list(self.weights),
            "bias": self.bias,
            "step_count": self.step_count,
            "accum_xtx_q": [[str(c) for c in row] for row in self.accum_xtx_q],
            "accum_xty_q": [str(v) for v in self.accum_xty_q],
            "accum_weight_q": str(self.accum_weight_q),
            "accum_valid_count": self.accum_valid_count,
            "pending_micro_batches": self.pending_micro_batches,
            "last_grad_norm": self.last_grad_norm,
            "last_clipped": self.last_clipped,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CoatAccumState:
        w = tuple(float(v) for v in payload["weights"])
        if len(w) != 4:
            raise ValueError("CoatAccumState requires 4 weights")
        return cls(
            rule_version=str(payload["rule_version"]),
            weights=(w[0], w[1], w[2], w[3]),
            bias=float(payload["bias"]),
            step_count=int(payload.get("step_count", 0)),
            accum_xtx_q=tuple(tuple(int(c) for c in row) for row in payload["accum_xtx_q"]),
            accum_xty_q=tuple(int(v) for v in payload["accum_xty_q"]),
            accum_weight_q=int(payload.get("accum_weight_q", 0)),
            accum_valid_count=int(payload.get("accum_valid_count", 0)),
            pending_micro_batches=int(payload.get("pending_micro_batches", 0)),
            last_grad_norm=float(payload.get("last_grad_norm", 0.0)),
            last_clipped=bool(payload.get("last_clipped", False)),
        )


@dataclass(frozen=True)
class GradientStepSummary:
    """微批梯度累积并完成统一裁剪步进后的单步摘要。"""

    rule_version: str
    step_index: int
    micro_batches_committed: int
    valid_samples: int
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    weights: tuple[float, float, float, float]
    bias: float


@dataclass(frozen=True)
class AlignmentCoefficients:
    """浸润剂固着量特征对齐系数（闭式岭回归与步进微调结果）。"""

    rule_version: str
    weights: tuple[float, float, float, float]
    bias: float
    ridge_lambda: float
    valid_samples: int
    canonical_xor_hex: str

    def predict(self, features: tuple[float, float, float, float]) -> float:
        return sum(w * f for w, f in zip(self.weights, features)) + self.bias

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "weights": list(self.weights),
            "bias": self.bias,
            "ridge_lambda": self.ridge_lambda,
            "valid_samples": self.valid_samples,
            "canonical_xor_hex": self.canonical_xor_hex,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AlignmentCoefficients:
        w = tuple(float(v) for v in payload["weights"])
        if len(w) != 4:
            raise ValueError("AlignmentCoefficients requires 4 weights")
        return cls(
            str(payload["rule_version"]), (w[0], w[1], w[2], w[3]), float(payload["bias"]),
            float(payload["ridge_lambda"]), int(payload["valid_samples"]), str(payload["canonical_xor_hex"]),
        )
