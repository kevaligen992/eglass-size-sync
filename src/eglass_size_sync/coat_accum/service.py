from __future__ import annotations

from fractions import Fraction
import math
from typing import Sequence

from eglass_size_sync.binder_norm.contracts import NormRuleSpec
from eglass_size_sync.chopper_sum.contracts import AUGMENTED_DIM, VALUE_SCALE, ShardSufficientStats

from .contracts import AlignmentCoefficients, CoatAccumState, GradientStepSummary, VersionLockError


class CoatAccumService:
    """版本锁定的加权岭回归微批梯度累积、工艺换版清空与统一梯度裁剪步进服务。"""

    @staticmethod
    def init_state(rule: NormRuleSpec) -> CoatAccumState:
        return CoatAccumState(rule_version=rule.rule_version, weights=rule.init_weights, bias=rule.init_bias)

    @staticmethod
    def switch_rule_version(state: CoatAccumState, new_rule: NormRuleSpec) -> CoatAccumState:
        # 工艺换版必须彻底清空旧微批累积缓冲与旧参数，杜绝跨版本串扰
        return CoatAccumState(
            rule_version=new_rule.rule_version,
            weights=new_rule.init_weights,
            bias=new_rule.init_bias,
            step_count=0,
        )

    @staticmethod
    def accumulate_shard(state: CoatAccumState, stats: ShardSufficientStats) -> CoatAccumState:
        if stats.rule_version != state.rule_version:
            raise VersionLockError(f"Shard rule {stats.rule_version} != locked state rule {state.rule_version}")
        new_xtx = tuple(tuple(state.accum_xtx_q[r][c] + stats.xtx_q[r][c] for c in range(AUGMENTED_DIM)) for r in range(AUGMENTED_DIM))
        new_xty = tuple(state.accum_xty_q[r] + stats.xty_q[r] for r in range(AUGMENTED_DIM))
        return CoatAccumState(
            state.rule_version, state.weights, state.bias, state.step_count, new_xtx, new_xty,
            state.accum_weight_q + stats.weight_q, state.accum_valid_count + stats.valid_count,
            state.pending_micro_batches + 1, state.last_grad_norm, state.last_clipped,
        )

    @staticmethod
    def _normalized_matrices(
        xtx_q: tuple[tuple[int, ...], ...], xty_q: tuple[int, ...], weight_q: int
    ) -> tuple[list[list[float]], list[float]]:
        denom = weight_q * VALUE_SCALE * VALUE_SCALE
        mat = [[float(Fraction(xtx_q[r][c], denom)) for c in range(AUGMENTED_DIM)] for r in range(AUGMENTED_DIM)]
        rhs = [float(Fraction(xty_q[r], denom)) for r in range(AUGMENTED_DIM)]
        return mat, rhs

    def compute_accumulated_gradient(
        self, state: CoatAccumState, rule: NormRuleSpec
    ) -> tuple[float, float, float, float, float]:
        if state.rule_version != rule.rule_version:
            raise VersionLockError(f"Gradient rule mismatch: state={state.rule_version}, rule={rule.rule_version}")
        if state.accum_weight_q <= 0:
            return (0.0, 0.0, 0.0, 0.0, 0.0)
        mat, rhs = self._normalized_matrices(state.accum_xtx_q, state.accum_xty_q, state.accum_weight_q)
        theta = state.theta()
        grads = [
            (math.fsum(mat[r][c] * theta[c] for c in range(AUGMENTED_DIM)) - rhs[r]) + (rule.ridge_lambda * theta[r] if r < 4 else 0.0)
            for r in range(AUGMENTED_DIM)
        ]
        return (grads[0], grads[1], grads[2], grads[3], grads[4])

    def commit_accumulated_step(
        self, state: CoatAccumState, rule: NormRuleSpec
    ) -> tuple[CoatAccumState, GradientStepSummary]:
        if state.rule_version != rule.rule_version:
            raise VersionLockError(f"Step commit rule mismatch: state={state.rule_version}, rule={rule.rule_version}")
        if state.accum_weight_q <= 0:
            cleared = CoatAccumState(state.rule_version, state.weights, state.bias, state.step_count)
            summary = GradientStepSummary(state.rule_version, state.step_count, state.pending_micro_batches, 0, 0.0, 0.0, False, state.weights, state.bias)
            return cleared, summary

        raw_grad = self.compute_accumulated_gradient(state, rule)
        raw_norm = math.sqrt(math.fsum(g * g for g in raw_grad))
        was_clipped = rule.grad_clip_norm > 0.0 and raw_norm > rule.grad_clip_norm
        scale = (rule.grad_clip_norm / raw_norm) if was_clipped else 1.0
        clipped_grad = tuple(g * scale for g in raw_grad)
        clipped_norm = raw_norm * scale

        theta = state.theta()
        updated = tuple(theta[i] - rule.learning_rate * clipped_grad[i] for i in range(AUGMENTED_DIM))
        next_step = state.step_count + 1
        next_state = CoatAccumState(
            rule_version=state.rule_version,
            weights=(updated[0], updated[1], updated[2], updated[3]),
            bias=updated[4],
            step_count=next_step,
            last_grad_norm=clipped_norm,
            last_clipped=was_clipped,
        )
        summary = GradientStepSummary(
            state.rule_version, next_step, state.pending_micro_batches, state.accum_valid_count,
            raw_norm, clipped_norm, was_clipped, next_state.weights, next_state.bias,
        )
        return next_state, summary

    def step_over_shards(
        self, shards: Sequence[ShardSufficientStats], rule: NormRuleSpec, initial_state: CoatAccumState | None = None
    ) -> tuple[CoatAccumState, GradientStepSummary]:
        state = initial_state or self.init_state(rule)
        for sh in shards:
            state = self.accumulate_shard(state, sh)
        return self.commit_accumulated_step(state, rule)

    def solve_ridge_closed_form(self, stats: ShardSufficientStats, rule: NormRuleSpec) -> AlignmentCoefficients:
        if stats.rule_version != rule.rule_version:
            raise VersionLockError(f"Closed-form rule mismatch: stats={stats.rule_version}, rule={rule.rule_version}")
        if stats.weight_q <= 0:
            return AlignmentCoefficients(rule.rule_version, rule.init_weights, rule.init_bias, rule.ridge_lambda, 0, stats.canonical_xor_hex)

        mat, rhs = self._normalized_matrices(stats.xtx_q, stats.xty_q, stats.weight_q)
        for idx in range(4):
            mat[idx][idx] += rule.ridge_lambda
        mat[4][4] += 1e-12
        sol = self._solve_linear_system(mat, rhs)
        return AlignmentCoefficients(rule.rule_version, (sol[0], sol[1], sol[2], sol[3]), sol[4], rule.ridge_lambda, stats.valid_count, stats.canonical_xor_hex)

    @staticmethod
    def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
        n = len(rhs)
        aug = [matrix[r][:] + [rhs[r]] for r in range(n)]
        for col in range(n):
            pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
            if abs(aug[pivot_row][col]) < 1e-15:
                raise ValueError("Singular normal equation matrix in ridge solver")
            if pivot_row != col:
                aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
            pv = aug[col][col]
            for j in range(col, n + 1):
                aug[col][j] /= pv
            for r in range(n):
                if r != col and aug[r][col] != 0.0:
                    factor = aug[r][col]
                    for j in range(col, n + 1):
                        aug[r][j] -= factor * aug[col][j]
        return [aug[r][n] for r in range(n)]
