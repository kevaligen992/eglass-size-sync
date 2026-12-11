> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# eglass_size_sync — 无碱玻纤短切毡浸润剂固着量微批分片聚合与批不变计算引擎

面向无碱玻纤短切毡施胶烘干线多机头采样场景的纯 Python 3.11 标准库计算服务：接收多烘箱采样批次，在严格隔离空网带/填充槽位、极端遥测尺度、喷嘴堵头与烘道温漂异常的同时，输出浸润剂固着量分片特征对齐系数与迟到撤回快照，并保障单条、微批、合批、乱序与多机头分片切分五种执行路径结果一致。

## 本机一键测试与 CLI 探测

本工程零第三方依赖，仅使用 Python 3.11 标准库，在仓库根目录可直接运行全量测试与 CLI 命令：

```bash
# 运行标准库 unittest 套件
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 兼容 pytest 收集与执行
PYTHONPATH=src pytest -q

# 运行端到端演示（施胶批次对齐 + 五态对拍 + 迟到分片撤回）
PYTHONPATH=src python3 -m eglass_size_sync demo

# 运行线性吞吐、P95 延迟与 tracemalloc 峰值内存基准
PYTHONPATH=src python3 -m eglass_size_sync bench --rolls 600 --slice-size 32

# 运行异常场景与故障回放校验
PYTHONPATH=src python3 -m eglass_size_sync fault-replay

# 运行卷级喷雾故障事件回放（卷级撤回不误伤同机头合格卷、疑似坏卷对账单隔离、
# 旧批次核验回查、原批号补报、补报/撤回并发同版一致性与 2× 重算预算）
PYTHONPATH=src python3 -m eglass_size_sync incident-replay

# 启动本机 HTTP API 服务
PYTHONPATH=src python3 -m eglass_size_sync serve --host 127.0.0.1 --port 8080 --db ./eglass_local.sqlite3
```

## 子包架构与领域职责

源码位于 `src/eglass_size_sync/`，按单向无环依赖（DAG）划分为 7 个物理独立子包：

| 子包 | 核心职责 |
| --- | --- |
| `mat_sampling` | 多烘箱采样批次接入、烘干段有效时间窗裁剪、空网带/填充槽位掩码与规范键微批切分 |
| `binder_norm` | 版本化偶联剂固含/网带线速/雾化压力/烘道风温特征缩放、缺失哨兵隔离、极端尺度（`1e120`/`1e-120`）二进制指数平移变换与零方差保护 |
| `oven_filter` | 喷嘴堵头压力跳变与烘道热电偶温漂异常降权、物理上下界裁决、高克重船用毡（`>=600 gsm`）长尾工况保留 |
| `chopper_sum` | 多短切机头分片确定性归约，基于规范键排序、定点缩放整数（`10^15`）累加与锚点平移二阶矩归约，抵御 `1e9 + delta` 大偏移抵消 |
| `coat_accum` | 版本锁定的加权岭回归微批梯度累积、工艺换版彻底清空旧态、逻辑步内统一梯度裁剪步进与闭式正规方程求解 |
| `roving_store` | SQLite WAL 持久化检查点、施胶规则版本表、批次幂等去重回执、乐观锁版本号冲突检测与迟到机头分片撤回重算回滚 |
| `adhesion_audit` | 批前/批后浸润剂固着量残差对账、五态等价对拍验证与吞吐/P95/内存基准 |

## HTTP API 路由概览

| 方法与路径 | 说明 |
| --- | --- |
| `GET /healthz` | 返回服务存活状态、SQLite 日志模式与已加载施胶规则版本 |
| `GET /routes` | 列出全部注册路由清单 |
| `POST /fibermat/batches/align` | 提交短切毡采样批次，执行掩码、缩放、过滤、定点归约与检查点落盘；支持 `supplement:true` 原批号补报 |
| `POST /fibermat/batches/supplement` | 以原始批号补报迟到/漏报卷，追加卷级台账并推进同版检查点 |
| `POST /fibermat/batches/recompute` | 按当时有效卷重算批次/检查点，返回位级等价性与耗时/峰值内存报告 |
| `GET /fibermat/checkpoints` | 查询全部检查点摘要，或通过 `?checkpoint_id=<id>` 获取台账、卷台账、同版对账单与最近核验详情 |
| `POST /fibermat/shards/retract` | 撤回迟到或异常短切机头分片（可按 `batch_id` 限定单行），基于活跃台账重算检查点快照 |
| `POST /fibermat/rolls/retract` | **按卷撤回故障样本**：仅剔除目标卷并重建该批次分片台账，同一机头后续合格卷保持计入 |
| `POST /fibermat/rolls/disposition` | 卷处置状态机：`suspected`（疑似坏卷，仍报数但排除出对账单）/`cleared`（复核合格回到对账单）/`active`/`retracted` |
| `POST /fibermat/rolls/mark-suspect` / `POST /fibermat/rolls/clear` | 疑似隔离与复核解除便捷路由 |
| `GET /fibermat/verifications` | 按 `batch_id`/`checkpoint_id`/`verification_id` 回查各次残差核验与重算结果 |
| `GET /fibermat/statements` | 查询检查点各修订版对账单（卷级口径，排除疑似/撤回卷），与检查点修订号同事务同版 |
| `POST /fibermat/rules` | 注册或按乐观锁修订号更新施胶工艺规则版本 |

### 卷级故障处置与版本一致性

首卷喷雾故障只应撤回该卷样本：卷是撤回与疑似隔离的最小粒度（`roll_ledger`），机头分片台账（`shard_ledger`）在卷撤回时由该批次剩余卷的持久化采样经同一确定性链路重建，因此同一机头后来的合格卷不会被连带剔除。故障范围未核清的卷标记为 `suspected`：台账/检查点仍按时报数，而 `reconciliation_statements` 对账单口径只含 `active`/`cleared` 卷。补报与撤回的每次提交都在单个 `BEGIN IMMEDIATE` 事务内同时写入检查点修订与同修订号对账单（单连接 + 可重入锁串行化），一致性详情接口一次取回配对版本。批次重算复用撤回的同一分片整数合并核心并可对持久化采样做全链对拍，同等批量耗时与峰值内存不超过原撤回路径的 2 倍（`incident-replay` 内置该预算校验）。

更多契约与设计说明请查阅 [docs/SPEC.md](docs/SPEC.md) 与 [docs/DESIGN.md](docs/DESIGN.md)。

## 可选容器化部署

如需在容器内隔离运行 HTTP 服务（默认映射宿主机 `18550` 端口至容器 `8080` 端口，并挂载 SQLite WAL 持久化卷）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18550/healthz
docker compose down
```
