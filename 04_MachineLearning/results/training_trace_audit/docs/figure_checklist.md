# 14 张图检查清单

所有图只读取本次实验的 `training_history.csv`、`batch_metrics.csv`、
`metrics.json`、`final_model/`、`trace/epoch_XXXX.h5`，没有模拟数据。
每张图的来源同时记录在 `figures/figure_index.json`。

## 1. 最快检查法（2 分钟）

0. **零依赖**：直接双击 `OPEN_REPORT.html`，浏览器会显示结论 + 14 张图；
1. 打开 `records/experiment_001/figures/`，确认存在 14 个 PNG；
2. 打开 `records/experiment_001/figures/figure_index.json`，核对每张图的
   `description` 和 `source`；
3. 用 VS Code / VSCodium 打开 `docs/technical_report.md`，按 `Ctrl+Shift+V`
   预览 Markdown，第 12 节会内嵌全部 14 张图；
4. 对照下表看“应该看到什么”。

## 2. 逐图检查表

| # | 文件 | 应该看到什么 | 数据来源 | 数值核对方法 |
|---:|---|---|---|---|
| 1 | `01_loss_curve.png` | train/val loss 快速下降并趋近 1e-4 量级，纵轴 log | `training_history.csv` | 看 CSV 第 1、66 行 `train_loss/val_loss` |
| 2 | `02_accuracy_curve.png` | 第 2 个 epoch 起 train/val 都到 1.0 附近 | `training_history.csv` | 看 `train_accuracy/val_accuracy` |
| 3 | `03_batch_loss.png` | 16,302 个 batch 散点，整体下降，epoch 均值橙线 | `batch_metrics.csv` | 行数应为 66×247=16,302 |
| 4 | `04_learning_rate.png` | 一条水平线，lr=0.001（没有 scheduler） | `training_history.csv` | `lr` 列全为 0.001 |
| 5 | `05_gradient_norm.png` | 梯度全局范数随训练下降，log 纵轴 | `batch_metrics.csv` + 历史 | `grad_norm_global` 列 |
| 6 | `06_weight_norm.png` | W1 范数一条曲线；W2/b1/b2 在右图 | `checkpoints/epoch_*.npz` | 打开任一 npz 算 L2 范数 |
| 7 | `07_update_magnitude.png` | 每个 batch 的参数更新幅度下降，log | `batch_metrics.csv` | `update_norm_global` 列 |
| 8 | `08_gradient_histogram.png` | W1 梯度以 0 为中心，log 计数 | `epoch_0066.h5` 的 `backward/dW1` | 抽样读 `dW1` 做直方图 |
| 9 | `09_weight_histogram.png` | W1 约 9,600 个值，W2 约 112 个值 | `final_model/best_model_weights.npz` | 读 `fc1.weight/fc2.weight` |
| 10 | `10_activation_distribution.png` | 0 处尖峰（ReLU 死亡/未激活）+ 正值分布 | `epoch_0066.h5` 的 `forward/H1` | 统计 `H1==0` 与 `H1>0` |
| 11 | `11_logits_distribution.png` | 左图 7 类 top-1 logit 箱线图；右图全部 logits | `final_model/test_predictions.npz` | 读 `logits`，按 `y_true` 分组 |
| 12 | `12_confusion_matrix.png` | 对角线每格 1500，非对角 0 | `final_model/test_predictions.npz` | 10,500 条测试集，7×1500 |
| 13 | `13_per_class_accuracy.png` | 7 类 recall 与 F1 都是 1.0 | `metrics.json` | `test.per_class_recall/f1` |
| 14 | `14_train_vs_test.png` | 三根柱都约 1.0；右图 train/val loss | `training_history.csv` + `metrics.json` | 测试 accuracy=1.0 |

## 3. 更严格的自查（5 分钟）

### 3.1 重画并对比

```bat
cd training_trace_audit
python scripts\training_visualizer.py records\experiment_001
```

它会重新读取记录并覆盖 `figures/`，输出 `figure_index.json`。如果图是从旧记录
伪造的，重画后数值/形状会不一致。

### 3.2 用 CSV 核对曲线

```bat
python -c "import pandas as pd; h=pd.read_csv(r'records/experiment_001/training_history.csv',encoding='utf-8-sig'); print(h.shape); print(h[['epoch','train_loss','val_loss','train_accuracy','val_accuracy']].head()); print(h.tail())"
```

### 3.3 用 HDF5 核对直方图/激活

```bat
python -c "import h5py,numpy as np; f=h5py.File(r'records/experiment_001/training_trace.h5','r'); H=f['epoch_0066/batch_0001/forward/H1'][:]; print(H.shape, float(H.mean()), float((H==0).mean())); g=f['epoch_0066/batch_0001/backward/dW1'][:]; print(g.shape, float(g.mean()), float(g.std()))"
```

### 3.4 用原始测试预测交叉验证

```bat
python -c "import numpy as np; a=np.load(r'TM4C123_TinyMLP_TrackCircuit_Demo/04_MachineLearning/results/test_predictions.npz'); b=np.load(r'training_trace_audit/records/experiment_001/final_model/test_predictions.npz'); print(np.max(np.abs(a['logits']-b['logits'])), np.array_equal(a['y_pred'],b['y_pred']))"
```

期望：最大差 `0.0`，`y_pred` 完全相等。

## 4. 从归档 ZIP 检查

解压 `records/experiment_001_archive.zip` 后，图片在：

```text
experiment_001/figures/
```

`experiment_001/EXPERIMENT_REPORT.md` 是实验目录内的报告副本，图片使用相对路径
`figures/...`，直接用 Markdown 预览即可。

## 5. 常见疑问

- **为什么测试准确率是 100%？** 数据集是“基础波形 + 二值噪声”，测试集与训练集
  共享基础波形，饱和是数据问题，不是训练泄漏；原项目数据审计已说明。
- **为什么第 10 张图 0 处很高？** ReLU 的负值被截断为 0，属于正常现象。
- **图 13 的 recall 和 F1 相同？** 七类都全对时，precision=recall=F1=1。
- **图 4 是直线？** 原始训练没有学习率调度器，lr 恒为 1e-3，这是真实情况。