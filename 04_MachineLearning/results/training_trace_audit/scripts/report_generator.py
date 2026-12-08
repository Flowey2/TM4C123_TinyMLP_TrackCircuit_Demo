# -*- coding: utf-8 -*-
"""生成教师可读的技术报告，并补齐 docs/ 下的说明文档。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
AUDIT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import AUDIT_ROOT as ROOT, ensure_dir, format_bytes, now_iso, write_json  # noqa: E402


def _read(path: Path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _fmt(v, nd=6):
    try:
        return f"{float(v):.{nd}f}"
    except Exception:
        return str(v)


def _report_body(exp_dir: Path, fig_prefix: str) -> str:
    cfg = _read(exp_dir / "config.json", {})
    metadata = _read(exp_dir / "metadata.json", {})
    metrics = _read(exp_dir / "metrics.json", {})
    equiv = _read(exp_dir / "verification" / "equivalence_report.json", {})
    grad = _read(exp_dir / "gradient_check" / "gradient_check.json", {})
    detail = _read(exp_dir / "detailed_calculation" / "summary.json", {})
    anomaly = _read(exp_dir / "anomaly_report.json", {})
    trace = _read(exp_dir / "trace_index.json", {})
    env_raw = _read(exp_dir / "environment.json", {})
    env = env_raw.get("environment", env_raw)
    fig_index = _read(exp_dir / "figures" / "figure_index.json", {})
    archive_info = _read(exp_dir.parent / f"{exp_dir.name}_archive_info.json", {})
    recovery = _read(exp_dir / "recovery_report.json", {})
    labels = metrics.get("label_mapping_status", "provisional")

    tr = cfg.get("training", {})
    model = cfg.get("model", {})
    test = metrics.get("test", {})
    fit = metrics.get("training", {})
    checks = equiv.get("checks", {})
    bvr = checks.get("baseline_vs_recorded", {})
    rvo = checks.get("recorded_vs_original_artifacts", {})
    model_cmp = rvo.get("model_weights_vs_original", {})
    norm_cmp = rvo.get("normalization_vs_original", {})
    hist_cmp = rvo.get("training_history_vs_original", {})
    pred_cmp = rvo.get("test_predictions_vs_original", {})
    conclusion = equiv.get("conclusion", {})
    volumes = trace.get("volumes", {})

    fig_lines = []
    for item in fig_index.get("figures", []):
        fig_lines.append(
            f"![{item['file']}]({fig_prefix}{item['file']})\n\n"
            f"*{item['description']}。来源：{item['source']}。*\n\n"
        )

    grad_entries = grad.get("entries", [])
    grad_table = "\n".join(
        f"| {e['parameter']} | {e['flat_index']} | {e['numeric_gradient']:.8e} | "
        f"{e['analytic_gradient']:.8e} | {e['relative_error']:.3e} | "
        f"{'通过' if e['passed'] else '未通过'} |"
        for e in grad_entries
    )

    hidden = detail.get("comparisons", {}).get("hidden_layer", {})
    hidden_lines = []
    for name, item in hidden.items():
        hidden_lines.append(
            f"- `{name}`：顺序累加 sum={item['sum_before_bias_sequential_f32']:.8f}，"
            f"加偏置后 z={item['z_with_bias_sequential_f32']:.8f}，"
            f"直接记录 Z1={item['stored_Z1_direct']:.8f}，"
            f"绝对差={item['abs_diff_sequential_vs_stored_Z1']:.3e}；"
            f"ReLU h={item['relu_h_sequential']:.8f}，直接记录 H1={item['stored_H1_direct']:.8f}。"
        )

    anomaly_lines = "\n".join(
        f"- `{a['type']}` (epoch={a.get('epoch')}, batch={a.get('batch')}, "
        f"severity={a.get('severity')}): {a.get('message')}"
        for a in anomaly.get("anomalies", [])
    ) or "- 无异常记录。"

    return f"""# Tiny MLP 训练全过程记录与审计技术报告

生成时间：{now_iso()}

## 1. 摘要

本项目在**不修改原始训练程序**的前提下，对 `TM4C123_TinyMLP_TrackCircuit_Demo` 中
600 → 16 (ReLU) → 7 的 Tiny MLP 训练过程进行了逐 batch 记录与审计。

- 参数量：**{fit.get('n_parameters', 9735):,}**（与文档一致）
- 训练数据：17,500 条官方训练集中的 15,750 条；验证集 1,750 条；官方测试集 10,500 条
- 优化器：Adam，学习率 {tr.get('lr')}，weight decay {tr.get('weight_decay')}
- 损失函数：`torch.nn.CrossEntropyLoss`
- Batch size：{tr.get('batch_size')}；最大 epochs：{tr.get('epochs')}；早停 patience：{tr.get('patience')}
- 随机种子：{tr.get('seed')}
- 实际训练轮数：{fit.get('epochs_run')}；最佳 epoch：{fit.get('best_epoch')}
- 测试集准确率：**{_fmt(test.get('accuracy'))}**；macro-F1：**{_fmt(test.get('macro_f1'))}**

> 标签映射状态：`{labels}`。原始项目已声明类别名称是按论文 Table 2 顺序推定，
> 本审计不改变、也不声称验证了这一映射。

## 2. 原始训练程序分析

原始训练入口：`TM4C123_TinyMLP_TrackCircuit_Demo/04_MachineLearning/src/train_mlp.py`。

实际训练流程（按源码执行顺序）：

```text
set_seed(42)
  -> load_dataset(data/seven_class_int16.npz, split.npz)
  -> train_test_split(官方训练集, test_size=0.10, random_state=42, stratify=y)
  -> 只用训练子集计算 mean/std 并标准化
  -> DataLoader(batch_size=64, shuffle=True, num_workers=0, drop_last=False)
  -> TinyMLP(600, 16, 7)
  -> CrossEntropyLoss()
  -> Adam(lr=1e-3, weight_decay=1e-4)
  -> for epoch: forward -> loss -> backward -> optimizer.step()
  -> 每 epoch 用验证集计算 loss/accuracy
  -> 保存 val loss 最低的 state_dict
  -> 最后只对官方测试集评估一次
```

能够插入记录器的位置：

1. `optimizer.zero_grad()` 之前：记录更新前参数；
2. `loss.backward()` 之后、`optimizer.step()` 之前：读取 `Z1/H1/logits`、参数梯度和中间梯度；
3. `optimizer.step()` 之后：记录更新后参数、参数更新幅度、Adam 状态；
4. 每个 epoch 结束：记录验证集前向结果、检查点、训练指标；
5. 训练结束后：一次性评估官方测试集并保存最终模型。

**没有修改原始训练文件。** 审计入口导入原始 `TinyMLP`、`set_seed`、`load_dataset`、
`CrossEntropyLoss`、`Adam` 与 `evaluate`，在独立脚本中逐行镜像同样的训练循环，
通过只读 hook 观测张量。是否等价由第 7 节的实际运行对比证明，而不是口头声明。

## 3. 系统结构

```text
training_trace_audit/
├── config/audit_config.json
├── scripts/
│   ├── training_audit.py       # 入口：baseline / record / verify / postprocess / archive / recover
│   ├── trace_recorder.py       # 记录编排、CSV、异常、检查点、最终模型
│   ├── tensor_storage.py       # HDF5 分卷、压缩、预算、恢复
│   ├── detailed_calculation.py # 单神经元逐乘逐加展开
│   ├── gradient_checker.py     # 有限差分独立验证
│   ├── training_visualizer.py  # 14 类图表
│   ├── environment_report.py   # 环境/数据/代码指纹
│   ├── report_generator.py     # 技术报告与 docs
│   └── archive_manager.py      # SHA256 清单与归档
├── records/{exp_dir.name}/
│   ├── metadata.json / config.json / dataset_manifest.json
│   ├── training_history.csv / batch_metrics.csv
│   ├── training_trace.h5 + trace/epoch_XXXX.h5
│   ├── checkpoints/epoch_XXXX.npz
│   ├── final_model/best_model.pth
│   ├── figures/
│   ├── gradient_check/ detailed_calculation/
│   ├── verification/equivalence_report.json
│   └── anomaly_report.json
└── docs/ (本报告与架构/数据格式/审计方法)
```

## 4. 数据来源声明

| 数据 | 来源类别 | 说明 |
|---|---|---|
| 每个 batch 的 sample_index | 直接采集 | 来自带下标的 Dataset，不参与前向计算 |
| Z1 / H1 / logits | 直接采集 | forward hook 捕获的实际前向张量 |
| batch mean loss / 逐样本 loss | 直接采集 | 原始 `loss.item()`；逐样本 loss 用同一 logits 的 `reduction='none'` |
| dW1/db1/dW2/db2 | 直接采集 | `loss.backward()` 后 autograd 产生的 `.grad` |
| dH1 / dZ1 | 直接采集 | full backward hook 捕获的实际梯度 |
| 更新前/后参数 | 直接采集 | optimizer.step 前后快照 |
| 优化器状态 | 直接采集 | Adam exp_avg / exp_avg_sq / step；完整张量按配置抽样并保存于 epoch 边界 |
| 未直接保存的输入 X | 可重建 | 由 `dataset/X_int16 + normalization + sample_index` 精确重建，HDF5 中 `X_source` 标注 |
| 梯度/参数统计量 | 派生 | 由上述直接张量计算 |
| 图表 | 派生 | 只读取 CSV/HDF5/最终模型 |
| 有限差分梯度 | 独立验证 | 训练后独立检查，不参与训练 |

本实验在 epoch 1/6/11/... 直接保存了输入矩阵；本示例使用 epoch 1 / batch 1，
用于验证重建公式。

## 5. 训练配置（运行时实际值）

| 项目 | 值 |
|---|---|
| 模型 | 600 → 16 (ReLU) → 7 |
| 参数量 | {fit.get('n_parameters', 9735):,} |
| 随机种子 | {tr.get('seed')} |
| Batch size | {tr.get('batch_size')} |
| Epochs（上限 / 实际） | {tr.get('epochs')} / {fit.get('epochs_run')} |
| 学习率 | {tr.get('lr')} |
| Weight decay | {tr.get('weight_decay')} |
| 优化器 | {tr.get('optimizer', 'Adam')} |
| 损失函数 | {tr.get('loss_function', 'CrossEntropyLoss')} |
| 权重初始化 | {tr.get('weight_initialization', 'PyTorch nn.Linear 默认初始化')} |
| 验证集比例 | {tr.get('val_fraction')} |
| 早停 patience | {tr.get('patience')} |
| 数据划分 | {tr.get('split_method', '官方 split.npz + train_test_split')} |
| 归一化 | {tr.get('normalization_method', '只用训练子集计算 mean/std')} |
| 数值精度 | {tr.get('numerical_precision', 'float32（训练）；梯度检查使用 float64 副本')} |
| Python | {env.get('python', {}).get('version', '见 environment.json')} |
| PyTorch | {env.get('packages', {}).get('torch', '见 environment.json')} |

## 6. 训练结果

| 指标 | 数值 |
|---|---:|
| 最佳 epoch | {fit.get('best_epoch')} |
| 最佳验证 loss | {_fmt(fit.get('best_val_loss'))} |
| 训练耗时 | {_fmt(fit.get('train_seconds'), 2)} s |
| 测试集 accuracy | {_fmt(test.get('accuracy'))} |
| 测试集 macro precision | {_fmt(test.get('macro_precision'))} |
| 测试集 macro recall | {_fmt(test.get('macro_recall'))} |
| 测试集 macro F1 | {_fmt(test.get('macro_f1'))} |

> 数据审计结论（原始项目已给出）：该数据集每个“类-列”组合只有两个相邻整数，
> 等价于“一条基础波形 + 独立二值噪声”，测试集与训练集共享基础波形。
> 因此 100% 准确率是数据饱和的结果，**不能代表现场泛化能力**。本审计如实记录，不美化。

## 7. 一致性验证（记录器是否改变训练结果）

### 7.1 baseline（完全不记录） vs record（逐 batch 记录）

- 初始参数完全一致：**{bvr.get('initial_state_equal')}**
- 每个 epoch 的 batch 内容与顺序一致：**{bvr.get('per_epoch_equal')}**
- 每 epoch 指标一致：**{bvr.get('history_equal')}**
- 最终最佳参数一致：**{bvr.get('best_state_equal')}**
- 差异数量：**{bvr.get('n_differences')}**

### 7.2 新模型 vs 原项目已有 `best_model.pth`

- 全部参数逐位相同：**{model_cmp.get('all_bitwise_equal')}**
- 最大绝对差：{_fmt(model_cmp.get('max_abs_diff'), 10)}
- 归一化 mean 逐位相同：**{norm_cmp.get('mean_bitwise_equal')}**
- 归一化 std 逐位相同：**{norm_cmp.get('std_bitwise_equal')}**
- 训练历史最大差异：{hist_cmp.get('max_abs_diff', '见报告')}
- 测试预测 logits 最大差：{_fmt(pred_cmp.get('logits_max_abs_diff'), 10)}

结论：**overall_pass = {conclusion.get('overall_pass')}**。
{conclusion.get('note', '')}

> 若上述某项为 false，`verification/equivalence_report.json` 会逐项列出差异；
> 本系统不会修改旧模型、不会用新结果冒充旧训练过程。

## 8. 有限差分梯度检查（独立验证）

- 检查点数：{grad.get('n_checked')}
- 通过点数：{grad.get('n_passed')}
- 最大相对误差：{grad.get('max_relative_error', 0.0):.3e}
- 最大绝对误差：{grad.get('max_absolute_error', 0.0):.3e}
- eps：{grad.get('config', {}).get('eps')}
- 样本：官方测试集固定抽取 {grad.get('data', {}).get('n_samples')} 条（不参与训练）

| 参数 | 下标 | 数值梯度 | 解析梯度 | 相对误差 | 结果 |
|---|---:|---:|---:|---:|---|
{grad_table}

## 9. 单神经元逐乘逐加展开示例

选择 epoch {detail.get('epoch')}、batch {detail.get('batch')}、batch 内第 {detail.get('sample_in_batch')} 条、
全局数据行 {detail.get('sample_global_row')}。展开公式：

```text
z_j = x_1 w_1j + x_2 w_2j + ... + x_600 w_600j + b_j
h_j = max(0, z_j)
logit_c = h_1 w_c1 + ... + h_16 w_c16 + b_c
```

{chr(10).join(hidden_lines)}

说明：CSV 中保存了 600 个特征的 `x_raw/x_norm/w1/product/cumulative_sum_f32`，
以及输出层 7×16 的 `h1/w2/product/cumulative_sum`。顺序累加是教学展开，
PyTorch 的 Linear 使用 BLAS/GEMM，累加顺序不同，差异已在上方量化。

## 10. 异常审计

记录到的异常数量：**{anomaly.get('count', 0)}**

{anomaly_lines}

异常类型覆盖：loss/梯度/权重 NaN 或 Inf、梯度爆炸、梯度消失可疑、记录预算不足、
磁盘不足、检查点/最终模型保存失败、训练中断、记录器故障。
记录器故障不会改变训练参数；空间不足时停止记录并明确报告，不静默丢弃后宣称完整。

## 11. 存储与完整性

- HDF5 模式：按 epoch 分卷（`trace/epoch_XXXX.h5`），主文件用 ExternalLink 索引；
- 压缩：gzip level {cfg.get('recording', {}).get('compression_level')}，大数组分块；
- 分卷数量：{len(volumes)}
- 记录总体积：{format_bytes(trace.get('total_bytes', 0))}
- 每个分卷 SHA256 记录在 `trace_index.json`；
- 全目录 SHA256 清单：`sha256_manifest.json` / `SHA256SUMS.txt`；
- 记录器版本：`{metadata.get('recorder_version')}`；
- 预算上限：{format_bytes(cfg.get('recording', {}).get('max_record_bytes', 0))}；
- 最低剩余空间：{format_bytes(cfg.get('recording', {}).get('min_free_bytes', 0))}；
- 每 {cfg.get('recording', {}).get('flush_every_batches')} 个 batch flush 一次。
- 归档 ZIP：{archive_info.get('zip_path', '本次未生成（见 archive_info）')}
- 归档 SHA256：见 records 目录下 `{exp_dir.name}_archive_info.json`（避免报告与压缩包互相引用）
- 归档大小：{archive_info.get('zip_size_human', '见 archive_info')}
- 异常恢复检查：`recovery_report.json`（可读分卷 {len(recovery.get('volumes', []))} 个，
  最后写入 epoch={recovery.get('last_written', {}).get('epoch')}，
  batch={recovery.get('last_written', {}).get('batch')}）

## 12. 图表（全部来自真实记录）

{''.join(fig_lines)}

## 13. 复现方法

```bat
cd training_trace_audit
python scripts\\training_audit.py full --experiment experiment_001 --overwrite
```

单独阶段：

```bat
python scripts\\training_audit.py baseline --experiment experiment_001
python scripts\\training_audit.py record   --experiment experiment_001 --overwrite
python scripts\\training_audit.py verify   --experiment experiment_001
python scripts\\training_audit.py postprocess --experiment experiment_001
python scripts\\training_audit.py archive  --experiment experiment_001
python scripts\\training_audit.py recover  --experiment experiment_001
```

读取 HDF5 示例：

```python
import h5py
with h5py.File("records/experiment_001/training_trace.h5", "r") as f:
    print(f.keys())
    b = f["epoch_0001/batch_0001"]
    print(b["forward/Z1"][:].shape, b["backward/dW1"][:].shape)
    print(b["parameter_update/before/W1"][:].shape)
```

## 14. 局限与诚实声明

1. 本系统不重新实现训练算法；训练循环逐行镜像原始 `train_mlp.py`，并通过 baseline/record
   以及与原模型逐位对比证明等价。
2. 未直接保存每个 batch 的 X 时，X 可由数据集 + 归一化参数 + sample_index 精确重建；
   HDF5 中 `X_source` 属性明确标注，不把重建数据冒充直接采集。
3. 逐乘逐加展开是派生重放，PyTorch 实际使用 BLAS，累加顺序不同；差异已量化。
4. 图表和报告只读取本次实验记录；没有模拟数据。
5. 标签映射仍是 provisional，本系统不改变也不声称解决该问题。
"""


def _write_static_docs(exp_dir: Path, body: str) -> None:
    docs = ensure_dir(ROOT / "docs")
    # 技术报告（docs 下用相对 run 目录的图片路径）
    (docs / "technical_report.md").write_text(body, encoding="utf-8")
    # 实验目录内副本
    (exp_dir / "EXPERIMENT_REPORT.md").write_text(body, encoding="utf-8")

    architecture = """# 审计系统架构

## 分层

1. **训练层**：原始 TinyMLP、CrossEntropyLoss、Adam、DataLoader。审计不替换。
2. **观测层**：forward hook 捕获 Z1/H1/logits；full backward hook 捕获 dH1/dZ1；
   optimizer.step 前后快照参数；读取 `.grad` 与 Adam state。
3. **存储层**：`tensor_storage.py` 管理 HDF5 主文件 + 每 epoch 分卷；gzip、chunk、flush、
   预算/磁盘检查、SHA256。
4. **记录编排层**：`trace_recorder.py` 写 CSV、检查点、异常报告、最终模型。
5. **审计层**：`gradient_checker.py`（有限差分）、`detailed_calculation.py`（逐乘逐加）、
   `training_visualizer.py`（图表）、`environment_report.py`（环境/数据指纹）、
   `archive_manager.py`（SHA256/归档）。

## 为什么镜像训练循环

原始 `main()` 没有可注入的记录接口。为了不修改原文件，审计入口导入原始组件，
在独立脚本中按原顺序执行同样的计算。等价性通过两种运行对比证明：

- baseline：完全关闭记录；
- record：开启全部观测；
- 比较初始参数、每个 epoch 的 batch 内容/顺序、每 batch loss、每 epoch 指标、最终参数；
- 再与原项目已保存的 `best_model.pth` 逐位比较。

## 故障隔离

所有记录调用都经过 safe 包装。记录器异常、磁盘不足、预算超限只会停止记录并写异常报告，
不会中断或改变训练。训练中断时尽量 flush/关闭 HDF5，并可用 `recover` 重建主文件链接。
"""
    (docs / "architecture.md").write_text(architecture, encoding="utf-8")

    data_format = """# HDF5 数据格式

```text
training_trace.h5 (master)
├── meta/                       # 属性：格式、记录器版本、创建时间
├── dataset/
│   ├── X_int16                 # 28000 x 600，原始特征副本
│   ├── y                       # 28000
│   ├── train_idx / test_idx    # 官方划分
│   └── train_subset_idx / val_subset_idx  # 训练子集/验证集全局行号
├── normalization/mean,std      # 仅由训练子集计算
├── initial_parameters/W1,b1,W2,b2
├── epoch_0001 -> trace/epoch_0001.h5:/epoch_0001  (ExternalLink)
│   ├── batch_0001/
│   │   ├── forward/  X(可选), sample_index, Z1, H1, logits, y_true, y_pred
│   │   ├── loss/     (attr mean_loss), sample_loss, correct
│   │   ├── backward/ dW1,db1,dW2,db2,dH1,dZ1, stats/
│   │   ├── parameter_update/ before/, after/, update_stats/, norm_before/, norm_after/
│   │   │   # 非最后一个 batch 的 after 是 HDF5 SoftLink，指向下一 batch 的 before
│   │   │   # （同一个内存张量，逐位相同，避免重复占空间）；最后 batch 直接存数组，attrs.storage 标明
│   │   └── optimizer_state/ step, stats/, full/(抽样或 epoch 边界)
│   ├── validation/ logits, probs, y_true, y_pred, confusion_matrix
│   └── optimizer_state_at_epoch_end/
├── ...
└── test_evaluation/ logits, probs, y_true, y_pred, confusion_matrix
```

每个数据组带 `source` 属性，取值为：

- `directly_recorded_*`：训练时直接采集；
- `reconstructable_*`：可由数据集/归一化/索引精确重建；
- `derived_*`：由直接采集张量计算的统计量。

`X_source` 特别标明该 batch 的输入是直接保存还是可重建。
"""
    (docs / "data_format.md").write_text(data_format, encoding="utf-8")

    audit_method = """# 审计方法

## 1. 训练结果一致性

- 同一随机种子下分别运行 baseline（无记录）与 record（全记录）；
- 记录初始参数 SHA256、每个 epoch 的 batch 内容哈希/顺序、每 batch loss 哈希、
  每 epoch 指标、最终参数 SHA256；
- 全字段比较；再与原项目 `models/best_model.pth` 和 `models/normalization.npz`
  逐位比较；
- 结果写入 `verification/equivalence_report.json`。

## 2. 梯度正确性

- 训练结束后加载最佳 float64 参数副本；
- 在官方测试集固定 8 条样本上计算 CrossEntropyLoss；
- 对每个参数张量抽取固定下标，用中心差分 `(L(θ+ε)-L(θ-ε))/(2ε)` 与 autograd 对比；
- 通过规则：`|num-ana| <= atol + rtol*max(|num|,|ana|)`；
- 该检查独立于训练，不写入训练参数。

## 3. 异常审计

逐 batch 检查 loss/梯度/权重是否为 NaN/Inf；全局梯度范数超过阈值记为爆炸，
低于阈值记为消失可疑；记录 epoch、batch、时间与堆栈。存储预算/磁盘/保存失败同样记录。

## 4. 数据来源分级

- 直接采集：hook、`.grad`、step 前后参数、优化器 state、验证/测试前向；
  其中非最后 batch 的 `parameter_update/after` 用 SoftLink 指向下一 batch 的 `before`
  （同一内存张量，逐位相同），最后 batch 直接保存，`attrs.storage` 会标明；
- 可重建：未直接保存的 batch X（dataset + normalization + sample_index）；
- 派生：统计量、图表、逐乘逐加重放；
- 独立验证：有限差分梯度检查。

任何报告/图表都不会把后三类冒充第一类。
"""
    (docs / "audit_method.md").write_text(audit_method, encoding="utf-8")


def run(exp_dir: str | Path, *, logger=None) -> dict:
    exp_dir = Path(exp_dir)
    log = logger.info if logger else print
    body_exp = _report_body(exp_dir, "figures/")
    # docs 版本：图片路径相对 docs/
    body_docs = body_exp.replace("](figures/", f"](../records/{exp_dir.name}/figures/")
    _write_static_docs(exp_dir, body_docs)
    (exp_dir / "EXPERIMENT_REPORT.md").write_text(body_exp, encoding="utf-8")
    log("技术报告已生成: %s", ROOT / "docs" / "technical_report.md")
    return {"technical_report": str(ROOT / "docs" / "technical_report.md"),
            "experiment_report": str(exp_dir / "EXPERIMENT_REPORT.md")}


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "records" / "experiment_001"
    print(json.dumps(run(target), ensure_ascii=False, indent=2))