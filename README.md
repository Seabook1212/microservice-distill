# Trace-Aware Graph Teacher

第一阶段 Teacher 的独立实现，包含共享单向 GRU、带边属性的 PyG GATv2、系统检测和服务定位。当前项目原本只有 `.git`，无既有代码、依赖或论文文件；本实现以任务描述为模型规格，不声称复现未提供的第二篇论文结果。

## 安装及执行

Python 3.11+（本机 Intel Mac 验证 3.12；3.13 无对应 Intel Mac torch wheel），CPU 或 CUDA：

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
# 两应用独立运行。配置中的路径可用 --data-root 覆盖。
for app in tt sn; do
  .venv/bin/python -m teacher.cli preprocess --config configs/$app.json --cache artifacts/$app
  .venv/bin/python -m teacher.validate artifacts/$app
  .venv/bin/python -m teacher.cli train --config configs/$app.json --cache artifacts/$app --output artifacts/$app-model --device cpu
  .venv/bin/python -m teacher.cli evaluate --cache artifacts/$app --checkpoint artifacts/$app-model/best.pt --output artifacts/$app-results
 done
```

Smoke test 使用新缓存路径 `artifacts/tt-smoke`、`artifacts/sn-smoke`，预处理加 `--limit-per-group 3`，训练加 `--epochs 1`；每个故障批次/正常时间组只取最早 3 个有效窗口。它只验证执行链路，不用于性能结论。缓存存在时拒绝覆盖 manifest，改变配置请使用新目录。训练每轮验证，按验证 F1 选择 checkpoint；该轮验证最大 F1 对应阈值随 checkpoint 固定，测试不调参。

## 本地数据与可追溯假设

两个根目录均有 `data/<APP>.<起止时间>/metrics/<service>.csv`、`logs.json`、`spans.json` 和同级 `<APP>.fault-<起止时间>.json`。这是按采集运行批次整理的遥测导出：指标已按秒聚合，日志仍是字符串，trace 是 Jaeger 结构；不是现成模型窗口。`no fault/` 中每批数据是 `.tar.xz`，随附 JSON 明确 `faults: []`；仅将这些数据作为正常负例。原始文件不修改；通过安全 tar filter 解包到缓存 `extracted/`。

| 字段 | TT | SN | 处理 |
|---|---|---|---|
| 服务目录 | 27 个指标 CSV 文件名 | 12 个指标 CSV 文件名 | 与 logs 键、trace processes.serviceName 对齐；稳定排序服务 ID |
| 注入实例 | `dockercomposemanifests_<service>_<n>` | `socialnetwork-<service>-<n>` | 独立适配器剥离可核实的前后缀 |
| 故障记录 | start/end、faults[].name/start/duration/fault | 同左 | start + duration 得结束，记录仅用于标签与切分 |
| 日志时间 | `2022-04-18 02:26:20.677` | `[2022-Apr-17 10:12:50.490796]` | 独立格式解析；级别计数，不输入正文/账号/实验元数据 |
| Trace | traceID/spanID/references/processID/processes | 同左，常无 span.kind/status | CHILD_OF 直接跨服务父子关系 |
| 指标 | timestamp + 7 列 | 同左 | 5 秒片内有限值均值、逐特征观测掩码 |

指标列：cpu_usage_system/total/user、memory_usage/working_set、rx_bytes、tx_bytes。本地值明显会下降且有重复采样，不能把这些导出的列再次当累计 counter 求差；保留已有采样值做均值。CPU/网络列的原始单位与上游预聚合口径未随附说明，暂不宣称为精确资源利用率/字节速率。日志无模板字段，本版仅计总量及 ERROR/WARN/INFO，不拟合正文模板词表。

**时间轴校正**：配置保留指标和故障记录的数值时间，trace startTime/duration 从微秒换成秒后平移 -28800 秒；日志字符串先按 UTC 数值解析，再平移 -28800 秒。它是采集数据的相对对齐约定，不宣称记录中的 epoch 已正确表达 UTC。证据：TT `2022-04-18T102520...` 批次故障 start=1650219920.520940，指标从 1650219920 开始；日志首条 `2022-04-18 02:26:20.677`，按上述校正后为批次开始约 60 秒。SN `2022-04-17T181245...` 指标从 1650161565 开始，日志 `2022-Apr-17 10:12:50...` 校正后约在开始 5 秒处。目录时间比数值轴 UTC 展示晚 16 小时。每批 `audit.json` 输出指标范围、采样间隔和校正后的日志/调用范围；trace 完全不重合会直接失败。时区源配置仍需数据作者确认。

[Eadro 官方仓库](https://github.com/BEbillionaireUSD/Eadro) 指向 ICSE 2023 数据与预处理代码。本地未附官方 train/val/test manifest；上游 `align.py` 是生成窗口后随机划分，不能保证重叠窗口隔离，因此本项目使用下述批次切分，不称为官方切分。

## 窗口、标签与泄漏控制

默认 60 秒回看、5 秒片、30 秒步长；本地指标一秒记录支持该粒度。时间区间 `(start,end]`，所有特征可用时间不晚于片结束。完成的 span 才进入统计，窗口外结束的 span 不用于延迟。调用路径必须同时存在父子 span；未连上的调用不猜测补边。

故障批次按名称时间顺序 60/20/20 切分（至少一个验证批次），同一批次及其事件只属于一个集合。正常运行按 60/20/20 不重叠时间段切分，窗口完全包含于段内；正常 TT 只有两次独立运行，无法同时提供三组独立正常运行，因此正常段存在同批次工作负载相关性，报告不能视作严格跨正常运行泛化。manifest 保留每窗口批次、时间、split 和事件 ID。故障正例默认整个窗口位于一个注入事件内（positive_overlap=1）；可配置最小覆盖比例。跨边界不足比例、多个事件和故障间隙/恢复期全部丢弃，不冒充正常。无用户影响标签，检测语义仅是“注入期间的系统窗口”。无映射的单根因正例仍用于检测，target=-1；多事件窗口因标签歧义丢弃并计数。

指标/log/trace 输入不包含故障类型、实例注入名称或事件 ID；日志只提取计数，明确注入关键词的日志排除并审计。规范化仅训练缓存窗口的有效观测拟合，先 sign-log1p 后按训练均值/标准差缩放，缺失值归零、掩码不缩放。服务目录来自导出的服务字段全集，不按根因标签选节点；所有目录服务都是定位候选，无调用边仍保留。空日志/trace 时间片缺乏采集器心跳，按未知而非可靠的零处理；有观测时的零错误与缺失错误字段有不同掩码。没有 error/status 时不声称错误率为零；没有 timeout 标记时 timeout_observed=0，不从长延迟推断超时。

## 模型及输出契约

- 节点 `x=[N,12,34]`：17 个值（7 metrics、4 log、入/出各 3 trace），加 17 个逐特征掩码。服务统计与边统计独立保存。
- 原始调用 `original_edge_index=[2,E_call]`：caller→callee。每个跨服务 CHILD_OF 算一次，client/server 在同服务内的父子关系不另计边；不凭 operationName 猜调用。
- 消息 `edge_index=[2,E]`，默认 `E=2*E_call`，`edge_attr=[E,9]`：log1p(count/mean_ms/p50_ms/p95_ms)、error_rate、timeout_rate、对应两个观测掩码、方向 ±1。`bidirectional=false` 仅原方向。manifest 每原始边保留计数及一条 trace/child/parent 证据。只统计候选目录内跨服务调用。
- FFN→共享单向 GRU（64）→2 层 GATv2（4 heads，显式 edge_attr，concat=false）+残差/LayerNorm→`h_teacher=[N,64]`。无隐式自环，残差保留孤立节点自身信息。
- mean/max pooling 后检测 MLP；逐服务共享定位 MLP。BCE + lambda_loc*CE；CE 仅真实异常且根因在 candidate 掩码内的窗口。无有效定位时正常反传检测损失。
- `Teacher.forward(batch)` 返回 h_local、h_teacher、detection_logits、localization_logits、node_to_window、service_id、window_ids、original_edge_index。PyG 自动平移原始/消息边并保持窗口间隔离。
- `Teacher.step([N,F], hidden)` 提供单片流式编码；默认 forward 每窗口状态清零。持续 hidden 的跨窗口策略尚未评估，调用方必须定义重置和历史范围。

## 评估与缓存

窗口级 Precision/Recall/F1、PR-AUC 使用 average precision 定义（字段 pr_auc_ap）。定位 Top1/3/5、MRR 分母为所有明确根因的异常测试窗口；gated_topK/gated_mrr 使用同一分母并要求检测告警。另报独立故障事件数。predictions.json 含异常概率、完整服务排名、alert 和仅告警时返回的 top_k。

逐运行流式读 trace（ijson，单 trace 临时解析），指标/提取的调用统计暂驻单运行内存；不加载全部原始遥测。日志一次读一个服务的数组。逐窗口 `.pt` 懒加载，metadata 包含配置/规范化，audit 包含覆盖率/样本标签统计。超大型单运行未来可再改成分片聚合。本版计模型前向耗时及 CUDA 峰值显存，不提供完整加载/特征构建性能基准。checkpoint 保存权重、模型配置、规范化、服务映射和阈值；仅加载可信的本地 checkpoint/cache。

实际执行结果见 [Smoke 报告](reports/SMOKE_REPORT.md)。首次环境可运行 `bash scripts/smoke.sh`；本机已有缓存时改用新缓存路径。`requirements-lock.txt` 保存本次 Intel Mac/Python 3.12 依赖，可用于相同平台复现，其他平台建议使用 `requirements.txt`。
