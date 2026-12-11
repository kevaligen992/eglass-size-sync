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
- 带 `?checkpoint_id=<id>`：在同一把存储锁与一致性读下返回
  `{"checkpoint": {...摘要...}, "shards": [...分片台账...], "rolls": [...卷级台账...], "statement": {...同版对账单或 null...}, "latest_verification": {...最近核验或 null...}}`；不存在时返回 `404`。
  其中 `checkpoint.revision` 与 `statement.checkpoint_revision` 必然相同（二者在同一事务内提交）。

### 3.5 `POST /fibermat/shards/retract`

请求体：

```json
{
  "checkpoint_id": "CKPT-LINE-A",
  "shard_id": "SH-CH-B2",
  "batch_id": "BATCH-2026-002",
  "expected_revision": 1,
  "reason": "late_nozzle_calibration_drift"
}
```

`batch_id` 可选：缺省撤回该 `shard_id` 在检查点内的全部活跃分片台账行（机头级）；给出时仅撤回 `(checkpoint_id, shard_id, batch_id)` 单行。
响应：`200 OK` 返回撤回条目数、前后修订号及重算回滚后的检查点快照。
错误码：`404` 检查点或活跃分片不存在；`409` 乐观锁修订号冲突。

### 3.6 `POST /fibermat/rules`

请求体包含 `rule_version`、`spec`（或平铺规则字段）及可选 `expected_revision`。返回 `200 OK` 与持久化 `revision`；乐观锁冲突返回 `409`。

### 3.7 `POST /fibermat/batches/align`（补报扩展）

请求体在 3.3 基础上支持可选 `"supplement": true`（或 `"is_supplement": true`）：

- 同一 `batch_id`、同一规范载荷摘要的重复提交仍按幂等重放返回 `was_duplicate=true`，不重复计数。
- 同一 `batch_id`、不同载荷且未显式 `supplement=true`：维持 `409` 幂等载荷冲突（既有契约不变）。
- 显式补报：保留原始 `batch_receipts` 回执，向 `batch_supplements` 追加补报序号与摘要，把新卷写入卷级台账并把新分片统计精确合并进 `shard_ledger` 的 `(checkpoint_id, shard_id, batch_id)` 行，检查点与对账单推进到同一新修订版；响应 `receipt.supplement=true`、`receipt.supplement_seq=<n>`，并新增 `verification_id` 与 `statement` 字段。

### 3.8 卷级故障处置与对账单

卷级状态机（`roll_ledger.status`）：

| 状态 | 含义 | 台账（检查点/报数）口径 | 对账单口径 |
| --- | --- | --- | --- |
| `active` | 已报数正常卷 | 计入 | 计入 |
| `suspected` | 故障范围未核清的疑似坏卷 | **仍计入**（后续合格卷按时报数不受影响） | **剔除** |
| `cleared` | 复核合格 | 计入 | 计入 |
| `retracted` | 确认故障并按卷撤回 | 剔除（重建该批次分片台账后重算） | 剔除 |

新增路由：

- `POST /fibermat/rolls/retract`：请求体 `{checkpoint_id, roll_id, batch_id?, expected_revision?, reason?}`。只撤回目标卷：在同一事务内把该批次未撤回卷的持久化采样经同一掩码/缩放/过滤/定点归约链路重跑，整体替换该批次的 `shard_ledger` 行，再按既有分片合并核心重建检查点；同一机头（`shard_id`）下其他卷的贡献原样保留。目标卷不存在或已撤回返回 `404`；修订号冲突返回 `409`。响应为 `RollMutationResult`（含 `previous_revision`/`new_revision`/`snapshot`/`statement`/`affected_rolls`）。
- `POST /fibermat/rolls/disposition`：请求体 `{checkpoint_id, roll_id, status: suspected|cleared|active|retracted, action?, expected_revision?, reason?, batch_id?}`；也接受 `action` 别名（`mark_suspected`/`quarantine`、`clear_suspected`/`clear`/`release`、`restore_active`、`retract_roll`）。
- `POST /fibermat/rolls/mark-suspect` 与 `POST /fibermat/rolls/clear`：分别是置 `suspected` 与 `cleared` 的便捷路由。

每次卷处置都在单个 `BEGIN IMMEDIATE` 事务内完成：卷状态更新、`roll_dispositions` 历史、检查点快照（修订号 +1）、`reconciliation_statements` 同修订版对账单，任一步失败整体回滚。

### 3.9 核验历史与对账单查询

- `GET /fibermat/verifications`：可选 `batch_id`、`checkpoint_id` 过滤；`?verification_id=<id>` 取单条（不存在 `404`）。每条记录包含批次提交当时的 `reconciliation`（残差对账）、修订号、载荷摘要，以及重算后回填的 `recompute` 等价性报告。
- `GET /fibermat/statements?checkpoint_id=<id>[&revision=<n>]`：返回该检查点全部（或指定修订版）对账单；对账单含口径内/外卷 ID 清单、`valid_samples`、`canonical_xor_hex`、闭式系数、残差对账与完整定点统计。无 `checkpoint_id` 返回 `400`；指定修订不存在返回 `404`。

### 3.10 批次重算

`POST /fibermat/batches/recompute`：

- `{"batch_id": "<id>", "raw_verify": true}`：重算单批次。默认合并该批次卷级定点充分统计量；`raw_verify=true` 时再用持久化原始采样全链重跑并逐整数比对（`xtx_q`/`xty_q`/二阶矩/规范指纹/系数），返回 `BatchRecomputeReport`（`matched`、`stats_identical`、双端指纹、`max_coeff_diff`、`elapsed_ms`、`peak_kb`）并把报告回填到该批次最新核验记录。
- `{"checkpoint_id": "<id>", "raw_verify": false}` 或空体：逐批次重算该检查点（或全部检查点），返回 `batch_count`/`all_matched`/各批次报告。
- `{"checkpoint_id": "<id>", "scope": "checkpoint_view"}`：调用与撤回完全相同的分片合并核心重建检查点视图，返回签名与计数、耗时/峰值内存。

重算结果必须与“仅用当时有效卷重跑”位级一致：卷级统计是同一批槽位经同一确定性链路的分区整数归约，合并满足交换律/结合律。同等批量下重算的耗时与 `tracemalloc` 峰值内存不得超过原分片撤回重算路径的 2 倍（重算复用同一合并核心、单遍流式扫描）。

### 3.11 CLI 故障回放

- `python3 -m eglass_size_sync incident-replay [--db PATH]`：端到端回放首卷喷雾故障卷级撤回、同机头合格卷保留、旧批次核验回查、疑似卷对账单隔离/解除、原批号补报、12 线程级补报与撤回并发同版一致性，以及 120 卷规模的 2× 耗时/内存预算；全部检查通过时退出码 `0` 并打印 JSON，否则 `2`。

## 4. CLI 规范

入口命令为 `python3 -m eglass_size_sync <subcommand>`：

- `demo [--db PATH]`：运行完整施胶对齐、五态等价对拍与迟到撤回流程并打印 JSON。
- `bench [--rolls N] [--slice-size K] [--rule VER]`：输出包含 `throughput_samples_per_sec`、`p50_ms`、`p95_ms`、`peak_kb`（基于 `tracemalloc`）与 `equivalence_passed` 的 JSON 基准结果。
- `fault-replay [--db PATH]`：回放空网带掩码、大偏移方差、幂等去重/冲突、乐观锁、版本锁与分片撤回回滚校验。
- `incident-replay [--db PATH]`：回放卷级喷雾故障撤回、疑似坏卷对账单隔离、核验历史回查、原批号补报与补报/撤回并发同版一致性及 2× 性能预算。
- `serve [--host H] [--port P] [--db PATH]`：启动标准库多线程 HTTP 服务。

## 5. SQLite WAL 表结构

- `sizing_rules`: 施胶规则版本表（`rule_version` 主键、`revision` 乐观锁版本、`spec_json`）。
- `batch_receipts`: 批次幂等回执表（`batch_id` 主键、`payload_digest` 规范摘要）。
- `batch_supplements`: 原批号补报记录表（`(batch_id, supplement_seq)` 复合主键、`payload_digest`、`checkpoint_id`、`created_at`）；与原始回执并存，支持同一批号多次补报。
- `shard_ledger`: 分片充分统计量台账（`(checkpoint_id, shard_id, batch_id)` 复合主键、`status` 为 `active`/`retracted`、`stats_json`）；卷级撤回后对应批次行由剩余卷重算整体替换。
- `roll_ledger`: 卷级台账（`(checkpoint_id, roll_id, batch_id)` 复合主键、`chopper_head`/`shard_id`、`status` 为 `active`/`suspected`/`cleared`/`retracted`、`stats_json` 卷定点充分统计量、`samples_json` 该卷持久化原始采样、`valid_count`/`sample_count`、`reason`、时间戳），是卷级撤回与疑似隔离的最小粒度与重算 provenance。
- `roll_dispositions`: 卷处置历史流水（自增 `id`、`checkpoint_id`、`roll_id`、`batch_id`、`from_status`/`to_status`、`reason`、`revision`、`created_at`）。
- `batch_verifications`: 批次各次核验结果表（`verification_id` 主键、`batch_id`、`checkpoint_id`、`revision`、`rule_version`、`payload_digest`、`reconciliation_json`、`recompute_json`、`created_at`），旧批次核验结果可回查、重算报告可回填。
- `reconciliation_statements`: 版本化对账单表（`statement_id` 主键、`(checkpoint_id, checkpoint_revision)` 唯一、`scope`、`valid_samples`、`canonical_xor_hex`、`included/excluded/suspect/retracted_roll_ids_json`、`stats_json`、`coefficients_json`、`reconciliation_json`、`created_at`）；每个检查点修订版恰好一行，与 `checkpoints.revision` 同事务可见。
- `checkpoints`: 检查点快照表（`checkpoint_id` 主键、`revision`、`canonical_xor_hex`、`merged_stats_json`、`coefficients_json`、`accum_state_json`、`updated_at`，以及卷处置计数 `active_rolls/retracted_rolls/suspect_rolls/cleared_rolls` 与 `statement_revision`）。

所有写事务在单连接 + 可重入锁下以 `BEGIN IMMEDIATE` 串行提交；补报与撤回并发时，台账快照与对账单行在同一事务内写入同一 `revision`，一致性读接口一次取回配对版本，不会出现台账与对账单跨版。

## 6. 二期兼容扩展约定

未来版本若新增特征维度或滚动班次衰减策略，将通过递增 `rule_version` 与扩展 `spec_json` 可选字段实现平滑迁移，保持现有 `sizing-v2.4` / `sizing-v3.0` 检查点快照完全可读且可回滚。
