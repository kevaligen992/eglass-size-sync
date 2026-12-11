# 接口与数据契约规范（SPEC）

## 1. 配置文件契约

### 1.1 `config/sizing_profile.json`

定义施胶工艺规则版本与特征缩放默认参数：

- `default_rule_version`: 默认生效的施胶规则版本（如 `sizing-v2.4`）。
- `feature_names`: 固定 4 维特征顺序 `["silane_solids_pct", "belt_speed_mpm", "atomizer_kpa", "oven_air_c"]`。
- `missing_sentinels`: 传感器缺失哨兵值列表（默认 `[-999.0, -9999.0, 999999.0]`）。
- `zero_variance_floor`: 零方差保护阈值（默认 `1e-12`）。
- `extreme_exponent_threshold`: 触发二进制指数平移的十进制指数门槛（默认 `40`）。
- `rules.<version>`: 包含 `ridge_lambda`、`learning_rate`、`grad_clip_norm`、`target_binder_wt_pct`、`feature_means`、`feature_stds`、`init_weights`、`init_bias`。

### 1.2 `config/dryer_bounds.json`

定义烘干段有效时间窗、各传感器物理上下界、喷嘴堵头与热电偶温漂阈值以及高克重船用毡（`marine_heavy_mat`）长尾保留参数。

## 2. 核心采样输入契约（`RawMatSample`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `roll_id` | `str` | 玻纤毡卷号，参与规范键排序 |
| `chopper_head` | `str` | 短切机头编号（如 `CH-A1`） |
| `oven_zone` | `str` | 烘道温区编号（如 `OV-Z1`） |
| `slot_seq` | `int` | 卷内采样槽位序号 |
| `sample_ts_s` | `float` | 烘干线相对采样时间戳（秒） |
| `silane_solids_pct` | `float` | 偶联剂固含量（%） |
| `belt_speed_mpm` | `float` | 网带运行线速（m/min） |
| `atomizer_kpa` | `float` | 雾化喷嘴压力（kPa） |
| `oven_air_c` | `float` | 烘道热风温度（°C） |
| `binder_wt_pct` | `float` | 目标浸润剂固着量（wt%） |
| `basis_gsm` | `float` | 短切毡单位克重（g/m²，默认 `300.0`） |
| `belt_occupied` | `bool` | 网带是否处于有毡覆盖状态（空网带为 `false`） |
| `is_pad` | `bool` | 是否为微批对齐填充槽位（默认 `false`） |
| `sample_weight` | `float` | 槽位样本权重（默认 `1.0`） |
| `grade_code` | `str` | 牌号标识（如 `standard_csm`、`high_gsm_marine`） |
| `shard_id` | `str` | 分片标识（用于多机头归约与迟到撤回） |

## 3. HTTP API 规范

默认监听容器内 `0.0.0.0:8080`（宿主机映射 `18550`），全部请求与响应使用 `application/json; charset=utf-8`。

### 3.1 `GET /healthz`

返回 `200 OK`：

```json
{
  "journal_mode": "wal",
  "rules": ["sizing-v2.4", "sizing-v3.0"],
  "service": "eglass_size_sync",
  "status": "ok"
}
```

### 3.2 `GET /routes`

返回 `200 OK` 与 `routes[]` 清单。

### 3.3 `POST /fibermat/batches/align`

请求体：

```json
{
  "checkpoint_id": "CKPT-LINE-A",
  "batch_id": "BATCH-2026-001",
  "rule_version": "sizing-v2.4",
  "slice_size": 16,
  "expected_revision": 0,
  "samples": [ { "...RawMatSample..." } ]
}
```

响应：`200 OK` 返回 `checkpoint`、`receipt`、`sampling`、`normalization`、`filtering`、`reconciliation`。
错误码：`400` 参数或规则版本错误；`409` 幂等载荷冲突或乐观锁修订号冲突。

### 3.4 `GET /fibermat/checkpoints`

- 无查询参数：返回 `{"checkpoints": [...]}`。
- 带 `?checkpoint_id=<id>`：返回 `{"checkpoint": {...}, "shards": [...]}`；不存在时返回 `404`。

### 3.5 `POST /fibermat/shards/retract`

请求体：

```json
{
  "checkpoint_id": "CKPT-LINE-A",
  "shard_id": "SH-CH-B2",
  "expected_revision": 1,
  "reason": "late_nozzle_calibration_drift"
}
```

响应：`200 OK` 返回撤回条目数、前后修订号及重算回滚后的检查点快照。
错误码：`404` 检查点或活跃分片不存在；`409` 乐观锁修订号冲突。

### 3.6 `POST /fibermat/rules`

请求体包含 `rule_version`、`spec`（或平铺规则字段）及可选 `expected_revision`。返回 `200 OK` 与持久化 `revision`；乐观锁冲突返回 `409`。

## 4. CLI 规范

入口命令为 `python3 -m eglass_size_sync <subcommand>`：

- `demo [--db PATH]`：运行完整施胶对齐、五态等价对拍与迟到撤回流程并打印 JSON。
- `bench [--rolls N] [--slice-size K] [--rule VER]`：输出包含 `throughput_samples_per_sec`、`p50_ms`、`p95_ms`、`peak_kb`（基于 `tracemalloc`）与 `equivalence_passed` 的 JSON 基准结果。
- `fault-replay [--db PATH]`：回放空网带掩码、大偏移方差、幂等去重/冲突、乐观锁、版本锁与分片撤回回滚校验。
- `serve [--host H] [--port P] [--db PATH]`：启动标准库多线程 HTTP 服务。

## 5. SQLite WAL 表结构

- `sizing_rules`: 施胶规则版本表（`rule_version` 主键、`revision` 乐观锁版本、`spec_json`）。
- `batch_receipts`: 批次幂等回执表（`batch_id` 主键、`payload_digest` 规范摘要）。
- `shard_ledger`: 分片充分统计量台账（`(checkpoint_id, shard_id, batch_id)` 复合主键、`status` 为 `active`/`retracted`、`stats_json`）。
- `checkpoints`: 检查点快照表（`checkpoint_id` 主键、`revision`、`canonical_xor_hex`、`merged_stats_json`、`coefficients_json`、`accum_state_json`）。

## 6. 二期兼容扩展约定

未来版本若新增特征维度或滚动班次衰减策略，将通过递增 `rule_version` 与扩展 `spec_json` 可选字段实现平滑迁移，保持现有 `sizing-v2.4` / `sizing-v3.0` 检查点快照完全可读且可回滚。
