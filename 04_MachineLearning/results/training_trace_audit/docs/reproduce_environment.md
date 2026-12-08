# 复现环境与依赖清单

本文档记录生成 `records/experiment_001` 时**实际使用**的 Python 环境。
所有版本均为运行时读取，不是猜测。

## 0. 一键使用（推荐）

- **只看结果**：双击 `OPEN_REPORT.html`，不需要 Python。
- **检查/重画图**：双击 `run_audit.bat`，脚本自动找 `03_Python_Runtime` 或系统 Python；
  缺 h5py 时自动调用仓库自带 `setup_pip.ps1`。
- **完整重训**：双击 `run_training.bat`；首次会下载 PyTorch 等约 1 GB。
- 目录建议放在原项目根目录下，与 `03_Python_Runtime/`、`04_MachineLearning/` 平级。
  脚本会向上查找 `04_MachineLearning/src/train_mlp.py`，**不依赖本机绝对路径**。

## 1. 解释器

| 项目 | 值 |
|---|---|
| Python | 3.14.0 (64-bit) |
| 解释器 | `C:\Python314\python.exe` |
| 系统 | Windows 10 (10.0.19045) |
| CPU | 8 个逻辑核 |
| 训练设备 | CPU（`torch.cuda.is_available() == False`） |

> 原项目的 `03_Python_Runtime` 是 3.14.10 嵌入式运行时，已安装 numpy/pandas/
> matplotlib/torch/scikit-learn/scipy，但**没有 h5py**。因此本次审计使用系统
> Python 3.14.0，并只新增安装 `h5py 3.16.0`（用户 site-packages），没有升级、
> 替换或删除原运行时里的任何包。

## 2. 直接依赖（精确版本）

| 库 | 版本 | 用途 |
|---|---|---|
| numpy | 2.4.3 | 数组/矩阵/梯度/参数 |
| pandas | 3.0.0 | CSV、训练历史 |
| matplotlib | 3.10.8 | 14 类图表 |
| h5py | 3.16.0 | HDF5 分层张量存储（本次新增） |
| scikit-learn | 1.9.0 | 数据划分、混淆矩阵、指标 |
| scipy | 1.17.0 | scikit-learn 依赖；原项目数据分析也使用 |
| torch | 2.10.0+cpu | 原始 TinyMLP 训练框架 |
| tqdm | 4.67.3 | 可选，审计脚本未强制使用 |

## 3. 完整传递依赖

见 `../requirements-audit-lock.txt`，其中包含：

- matplotlib：contourpy、cycler、fonttools、kiwisolver、packaging、pillow、
  pyparsing、python-dateutil、six
- pandas：tzdata
- scikit-learn：joblib、narwhals、threadpoolctl
- torch：filelock、fsspec、Jinja2、MarkupSafe、mpmath、networkx、sympy、
  typing_extensions、setuptools

## 4. 安装

在项目现有 Python 环境中（不要新建虚拟环境，除非你明确需要）：

```bat
python -m pip install -r requirements-audit-lock.txt
```

如果 PyPI 的 torch 不是 CPU 版：

```bat
python -m pip install torch==2.10.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

安装后检查：

```bat
python scripts\check_audit_env.py --check-data --check-trace
```

期望输出最后为 `结论: 环境可用`，并且 lock 中每个包都是 `OK`。

## 5. 数据与磁盘

| 内容 | 大小 |
|---|---:|
| 原始 `seven_class.csv` | 57.46 MiB |
| 原始 `seven_class_int16.npz` | 3.23 MiB |
| `split.npz` + `labels.csv` | 约 1.6 MiB |
| 本次 HDF5 分卷（66 个） | 2.56 GiB |
| 完整 `experiment_001/` | 2.58 GiB |
| 归档 ZIP | 2.58 GiB |
| `training_trace_audit/` 总计 | 约 5.16 GiB |

建议至少 **8 GiB 空闲**：
- 记录过程约 2.6 GiB；
- 再打 ZIP 约 2.6 GiB；
- 还要给 Windows 临时文件、Python 包缓存留余量。

如果磁盘不足：
- 不要打 ZIP，只保留实验目录；
- 或把 `config/audit_config.json` 中 `store_input_matrix` 改为 `"none"`
  （输入 X 仍可由 `dataset/X_int16 + normalization + sample_index` 精确重建）；
- 或把 `input_matrix_epoch_interval` 从 5 改成 10/20。

## 6. 时间

本机实测：

| 阶段 | 时间 |
|---|---:|
| baseline（不记录，66 epochs） | 约 39 s |
| record（逐 batch 记录，66 epochs，16,302 batch） | 约 9 分钟 |
| 梯度检查 | < 1 s |
| 单神经元展开 | < 1 s |
| 14 张图 | 约 5 s |
| SHA256 + ZIP（2.58 GiB） | 约 10 s |

机器不同会有差异，但数量级一致。

## 7. 原始训练代码指纹

| 文件 | SHA256 |
|---|---|
| `train_mlp.py` | `6370589401785b522df2f1f27bb724ede92005c7bd34f8615827e570a4d06ab1` |
| `labels.py` | `6e2a2d46946dcb67c3d7fb1c45fb41a378e0e82a3f457780b6a9aa1c633210ff` |

数据集 SHA256 见 `records/experiment_001/environment.json` 和
`dataset_manifest.json`。

## 8. 不需要的东西

- 不需要 PyTorch GPU / CUDA；
- 不需要 TensorBoard、MLflow；
- 不需要新建虚拟环境；
- 不需要重新下载数据集（原项目 `04_MachineLearning/data/` 已包含）。