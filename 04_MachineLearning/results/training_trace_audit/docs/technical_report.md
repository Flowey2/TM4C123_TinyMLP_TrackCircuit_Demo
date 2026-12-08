# Tiny MLP 训练全过程记录与审计技术报告

生成时间：2026-12-08T12:10:43+08:00

## 1. 摘要

本项目在**不修改原始训练程序**的前提下，对 `TM4C123_TinyMLP_TrackCircuit_Demo` 中
600 → 16 (ReLU) → 7 的 Tiny MLP 训练过程进行了逐 batch 记录与审计。

- 参数量：**9,735**（与文档一致）
- 训练数据：17,500 条官方训练集中的 15,750 条；验证集 1,750 条；官方测试集 10,500 条
- 优化器：Adam，学习率 0.001，weight decay 0.0001
- 损失函数：`torch.nn.CrossEntropyLoss`
- Batch size：64；最大 epochs：100；早停 patience：20
- 随机种子：42
- 实际训练轮数：66；最佳 epoch：46
- 测试集准确率：**1.000000**；macro-F1：**1.000000**

> 标签映射状态：`provisional`。原始项目已声明类别名称是按论文 Table 2 顺序推定，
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
├── records/experiment_001/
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
| 参数量 | 9,735 |
| 随机种子 | 42 |
| Batch size | 64 |
| Epochs（上限 / 实际） | 100 / 66 |
| 学习率 | 0.001 |
| Weight decay | 0.0001 |
| 优化器 | Adam |
| 损失函数 | torch.nn.CrossEntropyLoss (mean over batch) |
| 权重初始化 | PyTorch nn.Linear default: kaiming_uniform_(a=sqrt(5)) for weights; uniform(-1/sqrt(fan_in), 1/sqrt(fan_in)) for bias |
| 验证集比例 | 0.1 |
| 早停 patience | 20 |
| 数据划分 | official split.npz (17500 train / 10500 test), then train_test_split(test_size=0.10, random_state=42, stratify=y_train_full) |
| 归一化 | standardization; mean/std computed from training split only |
| 数值精度 | float32 |
| Python | 3.14.0 (tags/v3.14.0:ebf955d, Oct  7 2025, 10:15:03) [MSC v.1944 64 bit (AMD64)] |
| PyTorch | 2.10.0+cpu |

## 6. 训练结果

| 指标 | 数值 |
|---|---:|
| 最佳 epoch | 46 |
| 最佳验证 loss | 0.000060 |
| 训练耗时 | 534.71 s |
| 测试集 accuracy | 1.000000 |
| 测试集 macro precision | 1.000000 |
| 测试集 macro recall | 1.000000 |
| 测试集 macro F1 | 1.000000 |

> 数据审计结论（原始项目已给出）：该数据集每个“类-列”组合只有两个相邻整数，
> 等价于“一条基础波形 + 独立二值噪声”，测试集与训练集共享基础波形。
> 因此 100% 准确率是数据饱和的结果，**不能代表现场泛化能力**。本审计如实记录，不美化。

## 7. 一致性验证（记录器是否改变训练结果）

### 7.1 baseline（完全不记录） vs record（逐 batch 记录）

- 初始参数完全一致：**True**
- 每个 epoch 的 batch 内容与顺序一致：**True**
- 每 epoch 指标一致：**True**
- 最终最佳参数一致：**True**
- 差异数量：**0**

### 7.2 新模型 vs 原项目已有 `best_model.pth`

- 全部参数逐位相同：**True**
- 最大绝对差：0.0000000000
- 归一化 mean 逐位相同：**True**
- 归一化 std 逐位相同：**True**
- 训练历史最大差异：{'epoch': 0.0, 'train_loss': 0.0, 'train_accuracy': 0.0, 'val_loss': 0.0, 'val_accuracy': 0.0, 'lr': 0.0}
- 测试预测 logits 最大差：0.0000000000

结论：**overall_pass = True**。
overall_pass 为 true 表示：记录开关前后训练完全一致，且新模型参数与原项目 best_model.pth 逐位相同。若为 false，报告中逐项列出差异，绝不修改旧模型来掩盖。

> 若上述某项为 false，`verification/equivalence_report.json` 会逐项列出差异；
> 本系统不会修改旧模型、不会用新结果冒充旧训练过程。

## 8. 有限差分梯度检查（独立验证）

- 检查点数：12
- 通过点数：12
- 最大相对误差：1.238e-06
- 最大绝对误差：1.131e-12
- eps：0.0001
- 样本：官方测试集固定抽取 8 条（不参与训练）

| 参数 | 下标 | 数值梯度 | 解析梯度 | 相对误差 | 结果 |
|---|---:|---:|---:|---:|---|
| fc1.weight | 0 | 1.05458656e-06 | 1.05458672e-06 | 7.807e-08 | 通过 |
| fc1.weight | 4799 | -4.21648306e-06 | -4.21648281e-06 | 3.005e-08 | 通过 |
| fc1.weight | 9599 | 1.40429112e-06 | 1.40429102e-06 | 3.663e-08 | 通过 |
| fc1.bias | 0 | -3.48889739e-07 | -3.48889988e-07 | 3.570e-07 | 通过 |
| fc1.bias | 7 | -4.40455433e-06 | -4.40455430e-06 | 3.181e-09 | 通过 |
| fc1.bias | 15 | -1.23173437e-06 | -1.23173435e-06 | 7.196e-09 | 通过 |
| fc2.weight | 0 | 2.66751279e-06 | 2.66751261e-06 | 3.497e-08 | 通过 |
| fc2.weight | 55 | 9.81105785e-06 | 9.81105689e-06 | 4.861e-08 | 通过 |
| fc2.weight | 111 | 8.65043723e-06 | 8.65043610e-06 | 6.537e-08 | 通过 |
| fc2.bias | 0 | -6.56653344e-06 | -6.56653362e-06 | 1.386e-08 | 通过 |
| fc2.bias | 3 | -1.31447222e-07 | -1.31446897e-07 | 1.238e-06 | 通过 |
| fc2.bias | 6 | 3.91721598e-07 | 3.91721555e-07 | 5.436e-08 | 通过 |

## 9. 单神经元逐乘逐加展开示例

选择 epoch 1、batch 1、batch 内第 2 条、
全局数据行 441。展开公式：

```text
z_j = x_1 w_1j + x_2 w_2j + ... + x_600 w_600j + b_j
h_j = max(0, z_j)
logit_c = h_1 w_c1 + ... + h_16 w_c16 + b_c
```

- `neuron_00`：顺序累加 sum=0.18636841，加偏置后 z=0.20307256，直接记录 Z1=0.20307246，绝对差=1.043e-07；ReLU h=0.20307256，直接记录 H1=0.20307246。
- `neuron_03`：顺序累加 sum=-0.36221948，加偏置后 z=-0.37740186，直接记录 Z1=-0.37740177，绝对差=8.941e-08；ReLU h=0.00000000，直接记录 H1=0.00000000。
- `neuron_07`：顺序累加 sum=0.41737780，加偏置后 z=0.45341286，直接记录 Z1=0.45341265，绝对差=2.086e-07；ReLU h=0.45341286，直接记录 H1=0.45341265。
- `neuron_15`：顺序累加 sum=0.14072153，加偏置后 z=0.18079323，直接记录 Z1=0.18079336，绝对差=1.341e-07；ReLU h=0.18079323，直接记录 H1=0.18079336。

说明：CSV 中保存了 600 个特征的 `x_raw/x_norm/w1/product/cumulative_sum_f32`，
以及输出层 7×16 的 `h1/w2/product/cumulative_sum`。顺序累加是教学展开，
PyTorch 的 Linear 使用 BLAS/GEMM，累加顺序不同，差异已在上方量化。

## 10. 异常审计

记录到的异常数量：**0**

- 无异常记录。

异常类型覆盖：loss/梯度/权重 NaN 或 Inf、梯度爆炸、梯度消失可疑、记录预算不足、
磁盘不足、检查点/最终模型保存失败、训练中断、记录器故障。
记录器故障不会改变训练参数；空间不足时停止记录并明确报告，不静默丢弃后宣称完整。

## 11. 存储与完整性

- HDF5 模式：按 epoch 分卷（`trace/epoch_XXXX.h5`），主文件用 ExternalLink 索引；
- 压缩：gzip level 4，大数组分块；
- 分卷数量：66
- 记录总体积：2.56 GiB
- 每个分卷 SHA256 记录在 `trace_index.json`；
- 全目录 SHA256 清单：`sha256_manifest.json` / `SHA256SUMS.txt`；
- 记录器版本：`1.0.0`；
- 预算上限：2.98 GiB；
- 最低剩余空间：1.12 GiB；
- 每 20 个 batch flush 一次。
- 归档 ZIP：C:\Users\Lenovo\Desktop\嵌入式结课设计\training_trace_audit\records\experiment_001_archive.zip
- 归档 SHA256：见 records 目录下 `experiment_001_archive_info.json`（避免报告与压缩包互相引用）
- 归档大小：2.58 GiB
- 异常恢复检查：`recovery_report.json`（可读分卷 66 个，
  最后写入 epoch=66，
  batch=247）

## 12. 图表（全部来自真实记录）

![01_loss_curve.png](../records/experiment_001/figures/01_loss_curve.png)

*每个 epoch 的训练/验证交叉熵。来源：training_history.csv (直接采集)。*

![02_accuracy_curve.png](../records/experiment_001/figures/02_accuracy_curve.png)

*每个 epoch 的训练/验证准确率。来源：training_history.csv (直接采集)。*

![03_batch_loss.png](../records/experiment_001/figures/03_batch_loss.png)

*所有 batch 的平均 loss。来源：batch_metrics.csv (直接采集)。*

![04_learning_rate.png](../records/experiment_001/figures/04_learning_rate.png)

*实际学习率（本实验为常数 1e-3）。来源：training_history.csv (直接采集)。*

![05_gradient_norm.png](../records/experiment_001/figures/05_gradient_norm.png)

*梯度全局范数。来源：batch_metrics.csv + training_history.csv (直接采集)。*

![06_weight_norm.png](../records/experiment_001/figures/06_weight_norm.png)

*每个 epoch 检查点中的参数范数。来源：checkpoints/epoch_*.npz (直接采集)。*

![07_update_magnitude.png](../records/experiment_001/figures/07_update_magnitude.png)

*每个 batch 的参数更新幅度。来源：batch_metrics.csv (直接采集)。*

![08_gradient_histogram.png](../records/experiment_001/figures/08_gradient_histogram.png)

*最后一个 epoch 的 W1 梯度分布。来源：epoch_0066.h5 (直接采集，抽样显示)。*

![09_weight_histogram.png](../records/experiment_001/figures/09_weight_histogram.png)

*最佳模型权重分布。来源：final_model/best_model_weights.npz (直接保存)。*

![10_activation_distribution.png](../records/experiment_001/figures/10_activation_distribution.png)

*隐藏层 ReLU 激活分布。来源：epoch_0066.h5 (直接采集)。*

![11_logits_distribution.png](../records/experiment_001/figures/11_logits_distribution.png)

*输出层 logits 分布。来源：final_model/test_predictions.npz (直接采集)。*

![12_confusion_matrix.png](../records/experiment_001/figures/12_confusion_matrix.png)

*官方测试集七分类混淆矩阵。来源：final_model/test_predictions.npz (直接采集)。*

![13_per_class_accuracy.png](../records/experiment_001/figures/13_per_class_accuracy.png)

*每个类别的准确率/召回率与 F1。来源：metrics.json (由测试集直接计算)。*

![14_train_vs_test.png](../records/experiment_001/figures/14_train_vs_test.png)

*训练集/验证集/测试集表现对比。来源：training_history.csv + metrics.json (直接采集)。*



## 13. 复现方法

```bat
cd training_trace_audit
python scripts\training_audit.py full --experiment experiment_001 --overwrite
```

单独阶段：

```bat
python scripts\training_audit.py baseline --experiment experiment_001
python scripts\training_audit.py record   --experiment experiment_001 --overwrite
python scripts\training_audit.py verify   --experiment experiment_001
python scripts\training_audit.py postprocess --experiment experiment_001
python scripts\training_audit.py archive  --experiment experiment_001
python scripts\training_audit.py recover  --experiment experiment_001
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
