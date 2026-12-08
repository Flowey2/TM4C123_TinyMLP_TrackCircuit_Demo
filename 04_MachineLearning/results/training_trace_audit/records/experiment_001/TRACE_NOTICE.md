# 完整 HDF5 分卷位置

本 GitHub 仓库只包含一个样本 epoch：

```text
trace/epoch_0001.h5
```

完整 66 个分卷（约 2.56 GiB）在 Hugging Face：

```text
https://huggingface.co/datasets/FLOWEY1225/tiny-mlp-trace/
```

## 恢复完整记录

1. 从上面的 Hugging Face 页面下载 `trace/` 目录；
2. 放到本目录：

```text
records/experiment_001/trace/epoch_0001.h5 ... epoch_0066.h5
```

3. 打开主文件：

```python
import h5py
f = h5py.File("records/experiment_001/training_trace.h5", "r")
print(f["epoch_0066/batch_0247/forward/Z1"].shape)
```

`training_trace.h5` 使用 HDF5 ExternalLink，路径必须保持
`experiment_001/trace/epoch_XXXX.h5` 的相对结构。

## 不下载全量也能看什么

- `records/experiment_001/training_history.csv`：66 个 epoch 指标；
- `records/experiment_001/batch_metrics.csv`：16,302 个 batch 指标；
- `records/experiment_001/figures/`：14 张图；
- `records/experiment_001/final_model/`：最终模型、C 头文件；
- `records/experiment_001/gradient_check/`：有限差分报告；
- `records/experiment_001/detailed_calculation/`：单神经元展开；
- `trace/epoch_0001.h5`：完整第一个 epoch（247 个 batch）。

## 注意

- 不要把 GitHub 上的样本分卷和 Hugging Face 全量分卷混在一起覆盖；
- 若 `training_trace.h5` 访问 `epoch_0002` 报 “component not found”，
  说明完整 `trace/` 还没下载，这是预期行为。
