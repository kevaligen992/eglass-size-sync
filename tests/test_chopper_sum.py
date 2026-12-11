from __future__ import annotations

import random
import unittest

from eglass_size_sync.binder_norm.contracts import NormalizedMatVector
from eglass_size_sync.chopper_sum.contracts import ShardSufficientStats
from eglass_size_sync.chopper_sum.service import ChopperSumService
from eglass_size_sync.oven_filter.contracts import FilteredMatVector


def _make_filtered(idx: int, shard_id: str = "SH-01") -> FilteredMatVector:
    z0 = (idx % 7 - 3) * 0.35 + idx * 0.013
    z1 = ((idx * 3) % 5 - 2) * 0.42
    z2 = ((idx * 5) % 9 - 4) * 0.25
    z3 = ((idx * 2) % 6 - 2.5) * 0.31
    y = 4.2 + 0.5 * z0 - 0.2 * z1 + 0.3 * z2 - 0.1 * z3 + (idx % 3) * 0.02
    vec = NormalizedMatVector(
        canonical_key=f"RL-01|CH-A1|OV-Z1|{idx:06d}|{1000 + idx * 10}",
        shard_id=shard_id,
        rule_version="sizing-v2.4",
        features=(z0, z1, z2, z3),
        missing_flags=(0, 0, 0, 0),
        raw_values=(6.4, 24.0, 260.0, 188.0),
        target_binder=y,
        target_valid=True,
        basis_gsm=300.0,
        grade_code="standard_csm",
        effective_weight=1.0,
        is_valid=True,
        scale_tags=(),
    )
    return FilteredMatVector(
        vector=vec,
        adjudicated_weight=1.0 if idx % 4 != 0 else 0.75,
        status="accepted",
        anomaly_flags=(),
    )


class TestChopperSum(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ChopperSumService()

    def test_large_offset_1e9_plus_delta_avoids_catastrophic_cancellation(self) -> None:
        shifted = [1e9 + i * 1e-4 for i in range(1, 25)]
        exact_deltas = [v - 1e9 for v in shifted]

        m_lo = self.svc.reduce_scalar_series(exact_deltas)
        m_hi = self.svc.reduce_scalar_series(shifted)

        self.assertAlmostEqual(m_hi.mean() - 1e9, m_lo.mean(), places=6)
        self.assertEqual(m_hi.variance(), m_lo.variance())
        self.assertGreater(m_hi.variance(), 0.0)

    def test_shifted_moment_merge_is_associative_and_commutative(self) -> None:
        vals = [1e9 + i * 2.5e-4 for i in range(1, 31)]
        full = self.svc.reduce_scalar_series(vals)

        left = self.svc.reduce_scalar_series(vals[:11])
        mid = self.svc.reduce_scalar_series(vals[11:22])
        right = self.svc.reduce_scalar_series(vals[22:])

        merged_lr = self.svc.merge_moments(self.svc.merge_moments(left, mid), right)
        merged_rl = self.svc.merge_moments(right, self.svc.merge_moments(mid, left))

        self.assertEqual(merged_lr, full)
        self.assertEqual(merged_rl, full)

    def test_five_state_sufficient_stats_exact_equality(self) -> None:
        items = [_make_filtered(i, shard_id=f"SH-{(i % 3) + 1}") for i in range(1, 28)]

        # 1) 全批
        full = self.svc.aggregate_filtered(items, rule_version="sizing-v2.4", shard_id="FULL")

        # 2) 单条逐条归约后合并
        singles = [
            self.svc.aggregate_filtered([it], rule_version="sizing-v2.4", shard_id=f"S-{idx}")
            for idx, it in enumerate(items)
        ]
        merged_single = self.svc.merge_shards(singles, merged_shard_id="SINGLE")

        # 3) 微批切分归约后合并
        micros = [
            self.svc.aggregate_filtered(items[i : i + 5], rule_version="sizing-v2.4", shard_id=f"MB-{i}")
            for i in range(0, len(items), 5)
        ]
        merged_micro = self.svc.merge_shards(micros, merged_shard_id="MICRO")

        # 4) 随机乱序归约
        shuffled = list(items)
        random.Random(1411).shuffle(shuffled)
        merged_shuffled = self.svc.aggregate_filtered(shuffled, rule_version="sizing-v2.4", shard_id="SHUF")

        # 5) 按机头分片切分归约后合并
        by_sh: dict[str, list[FilteredMatVector]] = {}
        for it in items:
            by_sh.setdefault(it.vector.shard_id, []).append(it)
        sh_stats = [
            self.svc.aggregate_filtered(by_sh[k], rule_version="sizing-v2.4", shard_id=k)
            for k in sorted(by_sh)
        ]
        merged_sharded = self.svc.merge_shards(sh_stats, merged_shard_id="SHARD")

        for candidate in (merged_single, merged_micro, merged_shuffled, merged_sharded):
            self.assertEqual(candidate.valid_count, full.valid_count)
            self.assertEqual(candidate.weight_q, full.weight_q)
            self.assertEqual(candidate.xtx_q, full.xtx_q)
            self.assertEqual(candidate.xty_q, full.xty_q)
            self.assertEqual(candidate.target_moment, full.target_moment)
            self.assertEqual(candidate.feature_moments, full.feature_moments)
            self.assertEqual(candidate.canonical_xor_hex, full.canonical_xor_hex)

    def test_masked_items_do_not_change_sufficient_stats(self) -> None:
        valid_items = [_make_filtered(i) for i in range(1, 10)]
        masked_vec = NormalizedMatVector(
            canonical_key="RL-PAD|CH-PAD|OV-PAD|999999|0",
            shard_id="SH-PAD",
            rule_version="sizing-v2.4",
            features=(99.0, 99.0, 99.0, 99.0),
            missing_flags=(0, 0, 0, 0),
            raw_values=(0.0, 0.0, 0.0, 0.0),
            target_binder=99.0,
            target_valid=False,
            basis_gsm=0.0,
            grade_code="pad_slot",
            effective_weight=0.0,
            is_valid=False,
            scale_tags=("masked_slot",),
        )
        masked_item = FilteredMatVector(
            vector=masked_vec,
            adjudicated_weight=0.0,
            status="masked",
            anomaly_flags=("masked_input",),
        )
        clean = self.svc.aggregate_filtered(valid_items, rule_version="sizing-v2.4")
        with_pad = self.svc.aggregate_filtered(valid_items + [masked_item] * 5, rule_version="sizing-v2.4")
        self.assertEqual(with_pad.xtx_q, clean.xtx_q)
        self.assertEqual(with_pad.xty_q, clean.xty_q)
        self.assertEqual(with_pad.target_moment, clean.target_moment)
        self.assertEqual(with_pad.masked_count, 5)

    def test_rejects_cross_version_aggregation_and_merge(self) -> None:
        item = _make_filtered(1)
        with self.assertRaises(ValueError):
            self.svc.aggregate_filtered([item], rule_version="sizing-v3.0")

        s24 = self.svc.empty_stats(rule_version="sizing-v2.4", shard_id="A")
        s30 = self.svc.empty_stats(rule_version="sizing-v3.0", shard_id="B")
        with self.assertRaises(ValueError):
            self.svc.merge_shards([s24, s30])

    def test_serialization_roundtrip_preserves_exact_integers(self) -> None:
        items = [_make_filtered(i) for i in range(1, 8)]
        stats = self.svc.aggregate_filtered(items, rule_version="sizing-v2.4", shard_id="SH-SER")
        restored = ShardSufficientStats.from_dict(stats.to_dict())
        self.assertEqual(restored, stats)

    def test_quantization_rejects_non_finite_and_negative_weight(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.quantize_value(float("nan"))
        with self.assertRaises(ValueError):
            self.svc.quantize_weight(-0.1)


if __name__ == "__main__":
    unittest.main()
