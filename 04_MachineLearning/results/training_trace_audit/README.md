# Tiny MLP 训练全过程审计（GitHub 小仓库）

本仓库是 `training_trace_audit` 的 GitHub 发布子集，对应原项目
`TM4C123_TinyMLP_TrackCircuit_Demo` 中 600 → 16 (ReLU) → 7 的 Tiny MLP。

- **原始训练代码未修改**；
- 记录开关前后训练结果完全一致；
- 新模型与原项目 `best_model.pth` **逐位相同**；
- 测试集 accuracy / macro-F1 = 1.000000（数据集饱和，报告中已说明）。

## 一键使用（不需要手动配 Python）

| 操作 | 是否需要 Python | 说明 |
|---|---|---|
| 双击 `OPEN_REPORT.html` | **不需要** | 静态 HTML，直接看 14 张图和结论 |
| 双击 `run_view.bat` | 不需要 | 用默认浏览器打开同一个 HTML |
| 双击 `run_audit.bat` | 需要（脚本自动处理） | 检查 HDF5、重画 14 图、刷新 HTML；缺 h5py 会自动装 |
| 双击 `run_training.bat` | 需要（首次自动下载 ML 栈） | 完整重跑 baseline+record+verify，约 10–15 分钟 |

`run_*.bat` 会优先使用仓库里的 `03_Python_Runtime\python.exe`，
找不到再用系统 `python`/`py -3`。缺少 h5py/torch 时会调用仓库自带的
`setup_pip.ps1` 自动安装，不需要你自己创建虚拟环境。

> 完整重训第一次需要联网下载 PyTorch 等约 1 GB；只查看结果则完全不需要。

### 目录放置

本项目当前推荐的目录布局如下：

```text
TM4C123_TinyMLP_TrackCircuit_Demo/
├── 03_Python_Runtime/
└── 04_MachineLearning/
    └── results/
        └── training_trace_audit/     <- 本目录
```

脚本会自动向上查找 `04_MachineLearning/src/train_mlp.py`，不依赖本机绝对路径。

同时兼容审计目录位于项目根目录下，以及审计目录与项目仓库平级的旧布局；也支持通过环境变量 `AUDIT_ML_DIR` 显式指定机器学习项目目录。

## 完整逐 batch 记录

本仓库只包含 CSV、图表、最终模型、检查点、验证报告，以及**一个样本 epoch**
（`records/experiment_001/trace/epoch_0001.h5`）。

完整 66 个 HDF5 分卷（2.56 GiB）在 Hugging Face：

```text
https://huggingface.co/datasets/FLOWEY1225/tiny-mlp-trace/
```

下载后放回：

```text
records/experiment_001/trace/
```

`training_trace.h5` 的 ExternalLink 即可恢复。下载说明见
`records/experiment_001/TRACE_NOTICE.md`。

## 先看什么

| 内容 | 路径 |
|---|---|
| 技术报告 | `docs/technical_report.md` |
| 14 张图检查清单 | `docs/figure_checklist.md` |
| 复现环境/依赖 | `docs/reproduce_environment.md` |
| 精确依赖锁 | `requirements-audit-lock.txt` |
| 一致性报告 | `records/experiment_001/verification/equivalence_report.json` |
| 梯度检查 | `records/experiment_001/gradient_check/gradient_check.json` |
| 最终模型 | `records/experiment_001/final_model/best_model.pth` |
| C 头文件 | `records/experiment_001/final_model/model_weights.h` |
| 图表 | `records/experiment_001/figures/` |
| 训练指标 CSV | `records/experiment_001/training_history.csv` |

## 快速检查

```bat
python scripts\\check_audit_env.py --check-trace
python scripts\\training_visualizer.py records\\experiment_001
```

## 许可证与数据来源

- 代码：MIT（沿用父项目）；
- 数据集：CC BY 4.0，作者 Weijie Tao，Figshare 21781463；
- 模型/图表/记录：数据衍生物，发布时保留 CC BY 4.0 署名；
- 详见 `NOTICE.md` 和 `docs/publishing_guide.md`。

## 相关链接

- 完整数据：`https://huggingface.co/datasets/FLOWEY1225/tiny-mlp-trace/`
- 原始项目：`https://github.com/Flowey2/TM4C123_TinyMLP_TrackCircuit_Demo`
