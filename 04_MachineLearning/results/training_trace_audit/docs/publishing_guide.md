# 开源与发布建议（GitHub / Hugging Face）

## 0. 已经替你拆好的两个目录

| 目录 | 大小 | 放哪里 | 内容 |
|---|---:|---|---|
| `training_trace_audit/github_upload/` | **79 MiB** | GitHub | 代码、全部文档、CSV、14 图、最终模型、检查点、验证报告，以及**一个样本 epoch**（`trace/epoch_0001.h5`） |
| `training_trace_audit/hf_upload/` | **2.56 GiB** | Hugging Face | 完整 66 个 HDF5 分卷 + 主文件 + HF 自己的 SHA256 清单 |

下载 GitHub 子集后，**双击 `OPEN_REPORT.html` 就能看全部 14 张图**，完全不需要 Python。
需要检查/重画/重训时再用 `run_audit.bat` / `run_training.bat`，脚本会自动找
`03_Python_Runtime` 或系统 Python，并在缺包时调用仓库自带 `setup_pip.ps1`。
推荐把目录放在原项目根目录下（与 `03_Python_Runtime/`、`04_MachineLearning/` 平级）。

- `hf_upload/trace/` 使用 **硬链接** 指向原始记录，不额外占 2.56 GiB；
- 原始 `records/experiment_001/` 没有被删除或移动；
- 两个目录里都有 README，把 `<用户名>/<数据集名>` 和
  `<你的 GitHub 仓库地址>` 换成实际地址即可；
- 重新生成：

```bat
python scripts\make_publish_split.py --experiment experiment_001 --overwrite
```

## 1. 先看体积

实测体积（本次 `experiment_001`）：

| 内容 | 大小 |
|---|---:|
| 66 个 HDF5 分卷 `trace/epoch_*.h5` | **2.56 GiB** |
| 主文件 `training_trace.h5` | 3.85 MiB |
| 完整 `experiment_001/`（含图表、检查点、CSV） | **2.58 GiB** |
| 完整归档 `experiment_001_archive.zip` | **2.58 GiB** |
| 整个 `training_trace_audit/`（含发布目录） | 约 5.2 GiB |
| 不含 `trace/` 的 `experiment_001/` | **21.00 MiB** |
| 原始数据 `seven_class.csv + npz + split + labels` | 约 62 MiB |

结论：

- **GitHub 仓库适合放 21 MiB 的代码/文档/图表/最终模型/检查点/CSV**，
  加一个样本 epoch 约 79 MiB；
- **2.56 GiB 的逐 batch 中间张量不适合直接塞进普通 GitHub 仓库**；
- 完整中间记录建议放 **Hugging Face Hub（HF）** 的 Dataset 仓库，或 Zenodo/OSF。

> “HG” 我理解为 Hugging Face Hub（常缩写 HF）。如果你指的是别的平台，
> 原则相同：大文件放支持 LFS/大文件的数据平台，代码放 GitHub。

## 2. GitHub 的限制（请以最新政策为准）

常见情况：

- 普通 Git 仓库单个文件 **超过 100 MB** 会被拒绝；需要 Git LFS；
- 仓库建议控制在 **1 GB 以内**，超过 5 GB 会收到警告/限制；
- GitHub Free 的 LFS 存储/流量配额通常只有 **1 GB 量级**，2.58 GB 会超；
- Release 单个资产常见上限是 **2 GB**，本次 ZIP 2.58 GB 需要拆分或改用 HF。

本次分卷单个最大约 **60.5 MB**（`epoch_0001.h5`），单文件没超过 100 MB；
但 66 个文件合计 2.56 GB，**不建议**用普通 git 直接提交。

## 3. 推荐方案 A：GitHub + Hugging Face（最推荐）

### GitHub 放什么

直接把 `training_trace_audit/github_upload/` 里的内容复制到你现有 GitHub 仓库：

- `scripts/`、`config/`、`docs/`、`README.md`、`NOTICE.md`
- `records/experiment_001/` 中除 `trace/` 和 ZIP 之外的内容：
  - `metadata.json`、`config.json`、`dataset_manifest.json`
  - `training_history.csv`、`batch_metrics.csv`
  - `figures/`（872 KiB）
  - `final_model/`（1.01 MiB，含 `best_model.pth`、`model_weights.h`）
  - `checkpoints/`（6.95 MiB，可选）
  - `gradient_check/`、`detailed_calculation/`、`verification/`
  - `training_trace.h5`（3.85 MiB，含数据集副本、初始参数、测试评估）
- **一个样本分卷** `trace/epoch_0001.h5`（57.78 MiB），方便别人不下载 2.56 GiB
  也能打开看一个完整 epoch。

这样仓库约 **79 MiB**，远低于 1 GB；最大的单个文件 57.78 MiB，
也没有超过 GitHub 的 100 MB 限制。

### Hugging Face 放什么

`training_trace_audit/hf_upload/` 已经准备好：

```text
README.md                                # 数据集卡片（含回链占位）
trace/epoch_0001.h5 ... epoch_0066.h5    # 完整 66 个分卷
training_trace.h5                        # 主文件
sha256_manifest.json / SHA256SUMS.txt    # 原始完整性清单
dataset_manifest.json / environment.json # 数据与环境
```

示例命令（先安装 `huggingface_hub`，登录后上传）：

```bat
python -m pip install -U huggingface_hub
huggingface-cli login

huggingface-cli upload <你的用户名>/<数据集名> ^
  training_trace_audit/hf_upload . --repo-type dataset
```

然后在 GitHub 的 `README.md` 里把
`https://huggingface.co/datasets/<用户名>/<数据集名>/`
换成实际地址；在 HF 的 `README.md` 里把
`<你的 GitHub 仓库地址>` 换成实际地址。

### `.gitignore` 建议

本目录已经带一个 `.gitignore`，默认忽略：

```text
records/*/trace/
records/*_archive.zip
__pycache__/
*.pyc
```

如果你确实要用 Git LFS 提交完整 trace，删掉 `records/*/trace/` 这一行，
并确认 LFS 配额足够。

## 4. 推荐方案 B：只发 GitHub（不推荐放全量 trace）

- 只提交 21 MiB 的审计结果 + 代码 + 最终模型 + 图表；
- 在 README 明确写“逐 batch HDF5 分卷 2.56 GiB 未随仓库分发，可联系作者/见 HF”；
- 这样仓库很小，但别人无法逐 batch 复核，只能看 CSV/图表/最终模型。

## 5. 推荐方案 C：GitHub Release / Zenodo / OSF

- GitHub Release 单资产常见上限 2 GB，2.58 GB ZIP 需要拆分；
- Zenodo/OSF 支持大文件并给 DOI，适合“结课设计/论文附件”；
- 如果老师要求“一个压缩包”，Zenodo 比 GitHub Release 更稳。

## 6. 许可证与署名（重要）

原项目：

- **代码**：MIT（`TM4C123_TinyMLP_TrackCircuit_Demo/LICENSE`）；
- **数据集**：**CC BY 4.0**，作者 Weijie Tao，Figshare 记录 **21781463**；
- 来源论文：Tao et al., *Track Circuits Fault Diagnosis Method Based on the
  UNet-LSTM Network*, Journal of Electrical and Computer Engineering, 2024,
  DOI `10.1155/2024/1547428`。

建议：

- `training_trace_audit/scripts/` 新代码用 **MIT**；
- `records/` 里的模型权重、图表、审计记录属于数据衍生物，发布时保留
  **CC BY 4.0** 署名与来源链接，并注明“对原始数据做了格式转换、划分、训练和记录”；
- 不要删除原项目的 `THIRD_PARTY_NOTICES.md`；
- 如果只发代码不发数据，也应在 README 说明数据来源与许可证。

本目录已提供 `NOTICE.md` 供参考，可按需修改作者名/年份。

## 7. 发布前检查

```bat
cd training_trace_audit
python scripts\check_audit_env.py --check-data --check-trace
python scripts\archive_manager.py records\experiment_001 verify
```

- `integrity_check` 应为 `ok: true`；
- `requirements-audit-lock.txt` 中所有包应为 `OK`；
- GitHub 仓库不要包含除 `epoch_0001.h5` 之外的 `trace/` 分卷；
- 如果上传 HF，确认 `training_trace.h5` 和 `trace/` 的相对路径保持不变。

## 8. 归档 ZIP 到底是什么

`records/experiment_001_archive.zip` **不是“所有东西”**，它是：

```text
experiment_001/ 目录的一次性快照
```

包含：

- `trace/epoch_0001.h5 ... epoch_0066.h5`
- `training_trace.h5`
- `checkpoints/`、`figures/`、`final_model/`
- `gradient_check/`、`detailed_calculation/`、`verification/`
- CSV、metadata、environment、anomaly、recovery
- `EXPERIMENT_REPORT.md`

不包含：

- `scripts/`、`config/`、`docs/`（这些是实验目录外的代码/文档）
- `experiment_001_archive.zip` 自己
- `archive_info.json`、`integrity_check.json`（归档完成后才生成）
- `sha256_manifest.json` / `SHA256SUMS.txt`（打包时排除，避免自引用）

所以：

- **ZIP 和 `experiment_001/` 目录内容重复**；
- 权威副本是 `experiment_001/` 目录，ZIP 只是方便“一个文件发给老师/传到别的机器”；
- 如果磁盘紧张，**可以删除 ZIP**，实验目录仍然完整；
- 当前磁盘紧张时你删掉过这个 ZIP，所以 `hf_upload/` 默认**不包含** ZIP；
- 需要时重新生成：

```bat
python scripts\training_audit.py archive --experiment experiment_001
```

只生成 SHA256 清单、不生成 ZIP：

```bat
python scripts\training_audit.py archive --experiment experiment_001 --no-zip
```

> 不要同时把 `trace/` 和 `experiment_001_archive.zip` 上传到 HF：
> 两者内容重复，白占 2.58 GiB。二选一即可；推荐上传 `trace/` + `training_trace.h5`。