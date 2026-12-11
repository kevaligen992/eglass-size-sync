from __future__ import annotations

from fractions import Fraction
import hashlib
import math
from typing import Iterable, Sequence

from eglass_size_sync.oven_filter.contracts import FilteredMatVector

from .contracts import AUGMENTED_DIM, VALUE_SCALE, WEIGHT_SCALE, ShardSufficientStats, ShiftedMomentState


class ChopperSumService:
    """多短切机头分片确定性定点归约与锚点平移二阶矩合并引擎。"""

    @staticmethod
    def quantize_value(value: float) -> int:
        if not math.isfinite(value):
            raise ValueError(f"Non-finite value cannot be quantized: {value!r}")
        if abs(value) <= 1e15:
            whole = math.trunc(value)
            return int(whole) * VALUE_SCALE + round((value - whole) * VALUE_SCALE)
        return round(Fraction(value) * VALUE_SCALE)

    @staticmethod
    def quantize_weight(weight: float) -> int:
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"Invalid sample weight: {weight!r}")
        return round(weight * WEIGHT_SCALE)

    @staticmethod
    def key_fingerprint_int(canonical_key: str) -> int:
        return int.from_bytes(hashlib.sha256(canonical_key.encode("utf-8")).digest()[:16], "big")

    def empty_stats(self, rule_version: str, shard_id: str = "SH-EMPTY") -> ShardSufficientStats:
        zero_xtx = tuple((0,) * AUGMENTED_DIM for _ in range(AUGMENTED_DIM))
        zm = ShiftedMomentState()
        return ShardSufficientStats(rule_version, shard_id, 0, 0, 0, zero_xtx, (0,) * AUGMENTED_DIM, zm, (zm, zm, zm, zm), f"{0:032x}")

    @staticmethod
    def _build_moment_from_pairs(pairs: list[tuple[int, int]]) -> ShiftedMomentState:
        if not pairs:
            return ShiftedMomentState()
        anchor = min(q for q, _ in pairs)
        w_sum = 0
        s_sum = 0
        sq_sum = 0
        for q, wq in pairs:
            diff = q - anchor
            w_sum += wq
            s_sum += wq * diff
            sq_sum += wq * diff * diff
        return ShiftedMomentState(len(pairs), w_sum, anchor, s_sum, sq_sum)

    @staticmethod
    def merge_moments(left: ShiftedMomentState, right: ShiftedMomentState) -> ShiftedMomentState:
        if left.weight_q <= 0:
            return right
        if right.weight_q <= 0:
            return left
        new_anchor = min(left.anchor_q, right.anchor_q)
        dl = left.anchor_q - new_anchor
        dr = right.anchor_q - new_anchor
        s_left = left.sum_shifted_q + left.weight_q * dl
        m_left = left.sum_sq_shifted_q + 2 * dl * left.sum_shifted_q + left.weight_q * dl * dl
        s_right = right.sum_shifted_q + right.weight_q * dr
        m_right = right.sum_sq_shifted_q + 2 * dr * right.sum_shifted_q + right.weight_q * dr * dr
        return ShiftedMomentState(left.valid_count + right.valid_count, left.weight_q + right.weight_q, new_anchor, s_left + s_right, m_left + m_right)

    def reduce_scalar_series(self, values: Sequence[float], weights: Sequence[float] | None = None) -> ShiftedMomentState:
        if not values:
            return ShiftedMomentState()
        if weights is not None and len(weights) != len(values):
            raise ValueError("weights length must match values length")
        pairs: list[tuple[int, int]] = []
        for idx, val in enumerate(values):
            w_float = 1.0 if weights is None else float(weights[idx])
            if w_float <= 0.0:
                continue
            wq = self.quantize_weight(w_float)
            if wq > 0:
                pairs.append((self.quantize_value(float(val)), wq))
        return self._build_moment_from_pairs(pairs)

    def aggregate_filtered(
        self,
        records: Iterable[FilteredMatVector],
        rule_version: str,
        shard_id: str = "SH-ALL",
    ) -> ShardSufficientStats:
        ordered = sorted(records, key=lambda rec: rec.vector.canonical_key)
        valid_items: list[FilteredMatVector] = []
        masked_count = 0
        for item in ordered:
            if item.vector.rule_version != rule_version:
                raise ValueError(f"Rule version mismatch in shard {shard_id}: expected {rule_version}, got {item.vector.rule_version}")
            if not item.is_included:
                masked_count += 1
            else:
                valid_items.append(item)

        if not valid_items:
            base = self.empty_stats(rule_version, shard_id)
            return ShardSufficientStats(
                base.rule_version, base.shard_id, 0, masked_count, 0, base.xtx_q, base.xty_q, base.target_moment, base.feature_moments, base.canonical_xor_hex
            )

        xtx = [[0] * AUGMENTED_DIM for _ in range(AUGMENTED_DIM)]
        xty = [0] * AUGMENTED_DIM
        weight_q_total = 0
        xor_acc = 0
        target_qs: list[tuple[int, int]] = []
        feat_qs: list[list[tuple[int, int]]] = [[], [], [], []]

        for item in valid_items:
            wq = self.quantize_weight(item.adjudicated_weight)
            if wq <= 0:
                masked_count += 1
                continue
            zq = [self.quantize_value(v) for v in item.vector.features]
            zq_aug = (zq[0], zq[1], zq[2], zq[3], VALUE_SCALE)
            yq = self.quantize_value(item.vector.target_binder)
            weight_q_total += wq
            xor_acc ^= self.key_fingerprint_int(item.vector.canonical_key)
            for r in range(AUGMENTED_DIM):
                wr = wq * zq_aug[r]
                xty[r] += wr * yq
                for c in range(r, AUGMENTED_DIM):
                    xtx[r][c] += wr * zq_aug[c]
            target_qs.append((yq, wq))
            for idx in range(4):
                feat_qs[idx].append((zq[idx], wq))

        for r in range(AUGMENTED_DIM):
            for c in range(r):
                xtx[r][c] = xtx[c][r]

        f_m = tuple(self._build_moment_from_pairs(col) for col in feat_qs)
        return ShardSufficientStats(
            rule_version, shard_id, len(target_qs), masked_count, weight_q_total,
            tuple(tuple(row) for row in xtx), tuple(xty),
            self._build_moment_from_pairs(target_qs), (f_m[0], f_m[1], f_m[2], f_m[3]), f"{xor_acc:032x}",
        )

    def merge_shards(self, shards: Sequence[ShardSufficientStats], merged_shard_id: str = "SH-MERGED") -> ShardSufficientStats:
        if not shards:
            raise ValueError("Cannot merge an empty shard sequence")
        rule_version = shards[0].rule_version
        for sh in shards[1:]:
            if sh.rule_version != rule_version:
                raise ValueError(f"Cross-version shard merge forbidden: {rule_version} vs {sh.rule_version}")

        xtx = [[0] * AUGMENTED_DIM for _ in range(AUGMENTED_DIM)]
        xty = [0] * AUGMENTED_DIM
        valid_count = masked_count = weight_q = xor_acc = 0
        target_m = ShiftedMomentState()
        feat_m = [ShiftedMomentState() for _ in range(4)]

        for sh in shards:
            valid_count += sh.valid_count
            masked_count += sh.masked_count
            weight_q += sh.weight_q
            xor_acc ^= int(sh.canonical_xor_hex, 16)
            for r in range(AUGMENTED_DIM):
                xty[r] += sh.xty_q[r]
                for c in range(AUGMENTED_DIM):
                    xtx[r][c] += sh.xtx_q[r][c]
            target_m = self.merge_moments(target_m, sh.target_moment)
            for idx in range(4):
                feat_m[idx] = self.merge_moments(feat_m[idx], sh.feature_moments[idx])

        return ShardSufficientStats(
            rule_version, merged_shard_id, valid_count, masked_count, weight_q,
            tuple(tuple(row) for row in xtx), tuple(xty), target_m,
            (feat_m[0], feat_m[1], feat_m[2], feat_m[3]), f"{xor_acc:032x}",
        )
