from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any

VALUE_SCALE: int = 10**15
WEIGHT_SCALE: int = 10**9
AUGMENTED_DIM: int = 5


@dataclass(frozen=True)
class ShiftedMomentState:
    """锚点平移后的定点缩放整数一阶/二阶矩归约状态。"""

    valid_count: int = 0
    weight_q: int = 0
    anchor_q: int = 0
    sum_shifted_q: int = 0
    sum_sq_shifted_q: int = 0

    def mean(self) -> float:
        if self.weight_q <= 0:
            return 0.0
        numerator = self.anchor_q * self.weight_q + self.sum_shifted_q
        denominator = self.weight_q * VALUE_SCALE
        return float(Fraction(numerator, denominator))

    def variance(self) -> float:
        if self.weight_q <= 0:
            return 0.0
        var_num = self.weight_q * self.sum_sq_shifted_q - self.sum_shifted_q * self.sum_shifted_q
        if var_num <= 0:
            return 0.0
        denom = self.weight_q * self.weight_q * VALUE_SCALE * VALUE_SCALE
        return float(Fraction(var_num, denom))

    def std(self) -> float:
        return math.sqrt(self.variance())

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid_count": self.valid_count,
            "weight_q": str(self.weight_q),
            "anchor_q": str(self.anchor_q),
            "sum_shifted_q": str(self.sum_shifted_q),
            "sum_sq_shifted_q": str(self.sum_sq_shifted_q),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ShiftedMomentState:
        return cls(
            valid_count=int(payload["valid_count"]),
            weight_q=int(payload["weight_q"]),
            anchor_q=int(payload["anchor_q"]),
            sum_shifted_q=int(payload["sum_shifted_q"]),
            sum_sq_shifted_q=int(payload["sum_sq_shifted_q"]),
        )


@dataclass(frozen=True)
class ShardSufficientStats:
    """多短切机头分片的定点缩放整数充分统计量快照。"""

    rule_version: str
    shard_id: str
    valid_count: int
    masked_count: int
    weight_q: int
    xtx_q: tuple[tuple[int, ...], ...]
    xty_q: tuple[int, ...]
    target_moment: ShiftedMomentState
    feature_moments: tuple[ShiftedMomentState, ShiftedMomentState, ShiftedMomentState, ShiftedMomentState]
    canonical_xor_hex: str

    def total_weight(self) -> float:
        return float(Fraction(self.weight_q, WEIGHT_SCALE))

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "shard_id": self.shard_id,
            "valid_count": self.valid_count,
            "masked_count": self.masked_count,
            "weight_q": str(self.weight_q),
            "xtx_q": [[str(cell) for cell in row] for row in self.xtx_q],
            "xty_q": [str(v) for v in self.xty_q],
            "target_moment": self.target_moment.to_dict(),
            "feature_moments": [m.to_dict() for m in self.feature_moments],
            "canonical_xor_hex": self.canonical_xor_hex,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ShardSufficientStats:
        fms = tuple(ShiftedMomentState.from_dict(item) for item in payload["feature_moments"])
        if len(fms) != 4:
            raise ValueError("ShardSufficientStats requires 4 feature moments")
        return cls(
            rule_version=str(payload["rule_version"]),
            shard_id=str(payload["shard_id"]),
            valid_count=int(payload["valid_count"]),
            masked_count=int(payload["masked_count"]),
            weight_q=int(payload["weight_q"]),
            xtx_q=tuple(tuple(int(cell) for cell in row) for row in payload["xtx_q"]),
            xty_q=tuple(int(v) for v in payload["xty_q"]),
            target_moment=ShiftedMomentState.from_dict(payload["target_moment"]),
            feature_moments=(fms[0], fms[1], fms[2], fms[3]),
            canonical_xor_hex=str(payload["canonical_xor_hex"]),
        )
