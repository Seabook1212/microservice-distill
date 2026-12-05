# 真实数据 Smoke 验证报告

日期：2026-12-05（Asia/Shanghai）。环境：Intel Mac，Python 3.12，PyTorch 2.2.2，PyG 2.8.1，CPU。确切依赖见 `requirements-lock.txt`。当前仓库原为空，未找到论文正文/已有代码；实现依据用户给定的 Teacher 规格。所有原始数据保持不变。

## 实际完成阶段

两个应用均完成：读取全部本地批次及正常压缩包 → 每故障批次/正常时间组取最早 3 个有效真实窗口 → 构图与训练集归一化 → 训练 1 epoch → 保存 best.pt → 在新进程加载 checkpoint → 固定验证阈值评估测试窗口 → 输出异常概率、告警和服务排名。TT 完成 2 次优化器更新，SN 完成 1 次。没有进行完整窗口训练、超参数搜索、CUDA 测试或论文结果复现。

| 应用/集合 | 窗口 | 正/负 | 独立注入事件 | 有效定位窗口 |
|---|---:|---:|---:|---:|
| TT train | 21 | 15/6 | 5 | 15 |
| TT val | 12 | 6/6 | 2 | 6 |
| TT test | 12 | 6/6 | 2 | 6 |
| SN train | 15 | 6/9 | 4 | 6 |
| SN val | 12 | 3/9 | 2 | 0 |
| SN test | 12 | 3/9 | 2 | 3 |

完整本地源记录：TT 9 个故障批次、81 个事件、2 个正常批次；SN 4 个故障批次、36 个事件、3 个正常批次。本次缓存只覆盖 TT 9、SN 8 个事件，不是全部源事件。窗口重复覆盖同一事件，不能把窗口数当独立实验次数。故障批次严格隔离；正常数据按不重叠时间组切分，仍有同运行负载相关性。

TT 训练根因分别 ts-food、ts-user、ts-route-plan、ts-train、ts-basic（均为 `-service`，每服务 3 窗口）；验证 ts-food-map、ts-station 各 3；测试 ts-preserve、ts-auth 各 3。SN 训练 text/post-storage 各 3；测试 compose-post 3。SN 验证 3 个异常窗口均来自无法确认映射的 nginx-thrift，检测标签有效，定位 target=-1；验证定位指标为 null（分母 0），未伪造映射。

## 测试集结果（仅用于验证链路）

| 应用 | Precision | Recall | F1 | PR-AUC(AP) | 固定阈值 | 定位分母 |
|---|---:|---:|---:|---:|---:|---:|
| TT | 1.000 | 1.000 | 1.000 | 1.000 | 0.603068 | 6 |
| SN | 1.000 | 0.667 | 0.800 | 1.000 | 0.446324 | 3 |

| 应用/口径 | Top-1 | Top-3 | Top-5 | MRR |
|---|---:|---:|---:|---:|
| TT 全部有效异常 | 1.000 | 1.000 | 1.000 | 1.000 |
| TT 检测告警且定位成功 | 1.000 | 1.000 | 1.000 | 1.000 |
| SN 全部有效异常 | 0.667 | 0.667 | 1.000 | 0.750 |
| SN 检测告警且定位成功 | 0.667 | 0.667 | 0.667 | 0.667 |

两种定位口径使用同一批异常窗口作分母。gated MRR 对漏报贡献 0。测试集各包含 2 个注入事件。仅每组最早几个窗口，偏向先注入的故障；TT 的满分不能作为泛化结论。PR-AUC(AP) 是 average precision，不是梯形积分。

训练检测/定位损失：TT 0.65269 / 3.28450，定位有效数 15；SN 0.67966 / 2.60704，定位有效数 6。前向 CPU 累计耗时 TT 约 0.0100 秒、SN 0.0078 秒（各 12 窗口，不含读盘和特征构建，非严格性能基准）。

## 数据审计与限制

- 指标每特征覆盖率均为 100%。TT test 日志时间片覆盖约 4.06%，入站调用覆盖约 2.80%，出站约 2.16%；SN test 日志约 33.33%，入站约 80.44%，出站约 38.19%。这些是服务×时间片中有观测的比例，不是服务故障率。具体逐特征覆盖和逐批时间范围见 `tt-audit.json`、`sn-audit.json`。
- SN trace 未提供可用 error/status，因此入/出错误率观测覆盖为 0。不能把缺失解释成零错误；timeout 也只在明确标记时有效。
- TT 45 个窗口中有 1 个真实无边窗口，仍可训练/推理；TT 最大 20 条消息边，SN 最大 32 条。每窗口分别 27/12 节点，12 时间片，34 个节点输入维度，9 个边特征。
- 原始 trace 导出存在重复：TT 14901、SN 62515 条重复 trace 记录；逐批核查重复 trace 的 span ID 集合，差异数都为 0（`trace-dedup-audit.json`）。按 traceID 去重，再以跨服务 CHILD_OF 构建调用，避免重复 client/server 计数。
- TT 1246、SN 537 条 CHILD_OF 引用缺失父 span，不猜测补边。候选目录外的直接跨服务调用计数均为 0。导出中有运行区间外的历史 trace，按校正后完成时间排除，审计同时保留全部/区间内计数。
- 本次遍历至 smoke 截断点丢弃：TT 边界 9；SN 边界 12、多事件 4。这些不是完整窗口枚举的丢弃总数。单根因无法映射：SN val 3；有效窗口均有已知正常或注入标签。无用户影响标签。
- 待确认字段：采集工具原时区配置；CPU/网络列的原始单位及预聚合语义；SN `socialnetwork-nginx-thrift-1` 与 `nginx-web-server` 的部署对应关系。未将此别名自动等同。正常段切分的相关性、遥测稀疏和缺失父 span 均限制结果解释。

## 实际执行的主要命令

依赖安装先遇到系统 Python 3.13 无 Intel Mac torch wheel 和证书链问题，最终成功命令：

```bash
/opt/anaconda3/bin/python -m venv --clear .venv
.venv/bin/pip install --cert /etc/ssl/cert.pem -r requirements.txt
.venv/bin/pip freeze > requirements-lock.txt
.venv/bin/python -m pytest -q
```

以下命令对 `app=tt` 和 `app=sn` 分别执行（实际分别启动两个进程，预处理和训练日志重定向到 `/tmp/<app>-preprocess.log`、`/tmp/<app>-train.log`）：

```bash
.venv/bin/python -m teacher.cli preprocess --config configs/$app.json --cache artifacts/$app-smoke --limit-per-group 3
.venv/bin/python -m teacher.validate artifacts/$app-smoke
.venv/bin/python -m teacher.cli train --config configs/$app.json --cache artifacts/$app-smoke --output artifacts/$app-smoke-model --epochs 1 --device cpu
.venv/bin/python -m teacher.cli evaluate --cache artifacts/$app-smoke --checkpoint artifacts/$app-smoke-model/best.pt --output artifacts/$app-smoke-results --device cpu
```

最终 `pytest`：5 passed；仅 PyTorch 2.2 的 Python AST 弃用警告。真实缓存校验：45/39 窗口全部通过，事件与跨集合遥测不重叠、原始/反向边对齐、混合 batch 无跨图边、归一化训练均值一致。测试覆盖有限损失、缺失模态、无有效定位标签、候选屏蔽、边界因果性、流式 GRU 与固定窗口一致性，以及 gated 评估分母。

新环境可用 `bash scripts/smoke.sh` 一键复现；现有缓存拒绝覆盖，重跑请使用新缓存目录。完整训练命令见 README（去掉 limit，并使用新目录）。

## 交付文件

- `teacher/data.py`：TT/SN 适配器、只读解包、流式 trace、窗口/图、标签与缓存、规范化。
- `teacher/model.py`：GRU、残差 Edge-Aware GATv2、监督头和蒸馏输出接口。
- `teacher/cli.py`：预处理/训练/评估命令，验证阈值和 checkpoint。
- `teacher/validate.py`、`tests/test_teacher.py`：真实缓存与关键模型语义校验。
- `configs/tt.json`、`configs/sn.json`、依赖清单、脚本及 README。
- `reports/`：本报告、完整审计、训练历史、评估 JSON、测试输出。
- `artifacts/{tt,sn}-smoke-model/best.pt`：实际 checkpoint；`artifacts/{tt,sn}-smoke-results/predictions.json`：全部测试概率与服务排名。大缓存/模型/解包副本通过 `.gitignore` 排除；报告与源码可纳入 Git。
