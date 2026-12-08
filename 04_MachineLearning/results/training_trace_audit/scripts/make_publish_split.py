# -*- coding: utf-8 -*-
"""把审计结果拆成 GitHub 小仓库 + Hugging Face 大文件两部分。

原则：
* 不删除、不移动原始记录；
* GitHub 目录用复制（或硬链接）生成，约 80 MiB；
* Hugging Face 目录用硬链接指向原始分卷，不额外占 2.56 GiB；
* 自动生成各自的 SHA256 清单和 README 模板。

用法：
    python scripts/make_publish_split.py --experiment experiment_001
    python scripts/make_publish_split.py --experiment experiment_001 --overwrite
    python scripts/make_publish_split.py --experiment experiment_001 --no-sample-trace
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
AUDIT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import format_bytes, now_iso, sha256_file, write_json  # noqa: E402

GITHUB_README = r"""# Tiny MLP 训练全过程审计（GitHub 小仓库）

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

脚本会自动向上查找 `04_MachineLearning/src/train_mlp.py`，不依赖本机绝对路径；
同时兼容审计目录位于项目根目录下，以及审计目录与项目仓库平级的旧布局；
也支持通过环境变量 `AUDIT_ML_DIR` 显式指定机器学习项目目录。

## 完整逐 batch 记录

本仓库只包含 CSV、图表、最终模型、检查点、验证报告，以及**一个样本 epoch**
（`records/experiment_001/trace/epoch_0001.h5`）。

完整 66 个 HDF5 分卷（2.56 GiB）在 Hugging Face：

```text
https://huggingface.co/datasets/__HF_DATASET__/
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

- 完整数据：`https://huggingface.co/datasets/__HF_DATASET__/`
- 原始项目：`__GITHUB_REPO__`
"""

HF_README = """---
license: cc-by-4.0
pretty_name: Tiny MLP Track Circuit Training Trace
tags:
- tinyml
- track-circuit
- training-trace
- hdf5
- pytorch
task_categories:
- tabular-classification
---

# Tiny MLP 训练全过程记录（Hugging Face Dataset）

本数据集是 `TM4C123_TinyMLP_TrackCircuit_Demo` 中
**600 → 16 (ReLU) → 7** Tiny MLP 的完整逐 batch 训练记录。

- 训练：Adam, lr=1e-3, weight_decay=1e-4, batch=64, seed=42
- 实际 66 epochs，16,302 batches
- 每个 batch 记录：Z1/H1/logits、逐样本 loss、dW1/db1/dW2/db2/dH1/dZ1、
  更新前/后参数、Adam 状态、梯度统计
- 每个 epoch：验证集前向、检查点、指标
- 最终模型与原始项目 `best_model.pth` **逐位相同**
- 测试集 accuracy / macro-F1 = 1.000000（数据集饱和，不代表现场泛化）

## 文件

```text
trace/epoch_0001.h5 ... epoch_0066.h5    # 66 个分卷，约 2.56 GiB
training_trace.h5                        # 主文件，ExternalLink 索引
HF_SHA256SUMS.txt / HF_MANIFEST.json     # 本数据集文件清单（自动生成）
dataset_manifest.json / environment.json # 数据与环境
```

`experiment_001_archive.zip` 是**可选**的完整快照，和 `trace/` 内容重复；
本数据集默认不包含它，如果只想读 HDF5，**不需要** ZIP。

## 使用

```python
import h5py

with h5py.File("training_trace.h5", "r") as f:
    print(list(f.keys()))
    b = f["epoch_0001/batch_0001"]
    print(b["forward/Z1"][:].shape)       # (64, 16)
    print(b["backward/dW1"][:].shape)     # (16, 600)
    print(b["loss/sample_loss"][:].shape) # (64,)
```

如果单独打开分卷：

```python
with h5py.File("trace/epoch_0001.h5", "r") as f:
    g = f["epoch_0001"]
    print(len(g.keys()))  # 247 batches + validation + optimizer_state_at_epoch_end
```

## 完整性

- 本数据集所有文件的 SHA256 在 `HF_SHA256SUMS.txt` 和 `HF_MANIFEST.json`；
- 原始完整实验（含 GitHub 侧的 CSV/图表/检查点）的清单在
  `records/experiment_001/sha256_manifest.json`，不在本数据集内；
- GitHub 子集的清单在 GitHub 仓库的 `GITHUB_SHA256SUMS.txt`。

## 引用与许可证

- 数据集：CC BY 4.0，作者 Weijie Tao，Figshare 记录 **21781463**；
- 论文：Tao et al., *Track Circuits Fault Diagnosis Method Based on the UNet-LSTM
  Network*, Journal of Electrical and Computer Engineering, 2024,
  DOI `10.1155/2024/1547428`；
- 审计代码：MIT，见 GitHub：
  `__GITHUB_REPO__`

本数据集是上述数据的衍生物；再分发请保留署名、来源链接和 CC BY 4.0 说明。
"""

TRACE_NOTICE = """# 完整 HDF5 分卷位置

本 GitHub 仓库只包含一个样本 epoch：

```text
trace/epoch_0001.h5
```

完整 66 个分卷（约 2.56 GiB）在 Hugging Face：

```text
https://huggingface.co/datasets/__HF_DATASET__/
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
"""


def _sanitize_publication_json(path: Path) -> None:
    """把发布副本里的本机绝对路径改成仓库相对路径。

    只处理 dataset_manifest.json / environment.json；原始 records 不动。
    """
    if not path.exists():
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return

    def rel_data(name: str) -> str:
        return f"04_MachineLearning/data/{name}"

    if "data_dir" in obj and "files" in obj:
        obj["data_dir"] = "04_MachineLearning/data"
        for item in obj.get("files", []):
            if "name" in item:
                item["path"] = rel_data(item["name"])
        obj["path_note"] = ("Publication copy: absolute paths from the generation machine "
                            "were replaced by repository-relative paths. Original records "
                            "in records/experiment_001/ remain unchanged.")
    if "dataset" in obj and isinstance(obj["dataset"], dict):
        ds = obj["dataset"]
        if "data_dir" in ds:
            ds["data_dir"] = "04_MachineLearning/data"
        for item in ds.get("files", []):
            if "name" in item:
                item["path"] = rel_data(item["name"])
    if "original_training_code" in obj:
        for item in obj["original_training_code"].values():
            if isinstance(item, dict) and item.get("path"):
                item["path"] = f"04_MachineLearning/src/{Path(item['path']).name}"
    if "git" in obj and isinstance(obj["git"], dict) and obj["git"].get("root"):
        obj["git"]["root"] = "."
    obj.setdefault("path_note", ("Publication copy: machine-specific absolute paths "
                                 "were replaced by repository-relative paths."))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _copy(src: Path, dst: Path, *, link_large: bool = False, large_bytes: int = 5 * 1024 * 1024) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if link_large and src.stat().st_size >= large_bytes:
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def _hash_tree(root: Path, out_txt: Path, out_json: Path) -> list[dict]:
    files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.name in {"GITHUB_SHA256SUMS.txt", "GITHUB_MANIFEST.json",
                      "HF_SHA256SUMS.txt", "HF_MANIFEST.json"}:
            continue
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
            continue
        files.append({
            "path": p.relative_to(root).as_posix(),
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })
    out_txt.write_text("\n".join(f"{f['sha256']}  {f['path']}" for f in files) + "\n",
                       encoding="utf-8")
    write_json(out_json, {
        "created_at": now_iso(),
        "root": str(root),
        "n_files": len(files),
        "total_bytes": sum(f["size_bytes"] for f in files),
        "files": files,
    })
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="experiment_001")
    ap.add_argument("--github-dir", default=str(AUDIT_ROOT / "github_upload"))
    ap.add_argument("--hf-dir", default=str(AUDIT_ROOT / "hf_upload"))
    ap.add_argument("--sample-epoch", type=int, default=1,
                    help="GitHub 里保留的样本分卷编号；0 表示不放样本")
    ap.add_argument("--include-archive", action="store_true",
                    help="把完整 ZIP 也硬链接到 HF 目录（默认不包含，避免重复 2.58 GiB）")
    ap.add_argument("--hf-id", default=None,
                    help="Hugging Face 数据集 ID，默认读 config/publish_links.json")
    ap.add_argument("--github-url", default=None,
                    help="GitHub 仓库 URL，默认读 config/publish_links.json")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    links = {}
    links_path = AUDIT_ROOT / "config" / "publish_links.json"
    if links_path.exists():
        try:
            links = json.loads(links_path.read_text(encoding="utf-8"))
        except Exception:
            links = {}
    hf_id = args.hf_id or links.get("hf_dataset") or "<用户名>/<数据集名>"
    github_url = args.github_url or links.get("github_repo") or "<你的 GitHub 仓库地址>"

    exp = AUDIT_ROOT / "records" / args.experiment
    if not exp.exists():
        raise SystemExit(f"实验目录不存在: {exp}")
    gh = Path(args.github_dir)
    hf = Path(args.hf_dir)
    for d in (gh, hf):
        if d.exists():
            if not args.overwrite:
                raise SystemExit(f"目录已存在: {d}（加 --overwrite 重新生成）")
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # ---------------- GitHub ----------------
    # 顶层文件
    for name in ("README.md", "NOTICE.md", "PUBLISH_CHECKLIST.md",
                 "requirements-audit.txt", "requirements-audit-lock.txt",
                 "OPEN_REPORT.html", "run_view.bat", "run_audit.bat", "run_training.bat"):
        src = AUDIT_ROOT / name
        if src.exists():
            _copy(src, gh / name)
    for d in ("config", "scripts", "docs"):
        src = AUDIT_ROOT / d
        if src.exists():
            for p in src.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo"):
                    _copy(p, gh / d / p.relative_to(src))

    # 实验目录：排除 trace/ 的其余文件 + 一个样本分卷
    exp_gh = gh / "records" / args.experiment
    exclude_names = {"sha256_manifest.json", "SHA256SUMS.txt"}
    for p in exp.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(exp)
        if rel.parts and rel.parts[0] == "trace":
            continue
        if p.name in exclude_names:
            continue
        _copy(p, exp_gh / rel)

    if args.sample_epoch > 0:
        sample = exp / "trace" / f"epoch_{args.sample_epoch:04d}.h5"
        if sample.exists():
            _copy(sample, exp_gh / "trace" / sample.name, link_large=True)
    _sanitize_publication_json(exp_gh / "dataset_manifest.json")
    _sanitize_publication_json(exp_gh / "environment.json")
    (exp_gh / "TRACE_NOTICE.md").write_text(
        TRACE_NOTICE.replace("__HF_DATASET__", hf_id),
        encoding="utf-8")

    # GitHub 专用 .gitignore：不要复制父目录那个“忽略全部 trace”的规则
    (gh / ".gitignore").write_text(
        "__pycache__/\n*.pyc\n*.pyo\n"
        "records/experiment_001/trace/*.h5\n"
        "!records/experiment_001/trace/epoch_0001.h5\n",
        encoding="utf-8")

    (gh / "README.md").write_text(
        GITHUB_README.replace("__HF_DATASET__", hf_id).replace("__GITHUB_REPO__", github_url),
        encoding="utf-8")
    # OPEN_REPORT.html 可能仍含通用占位符；如果存在就替换成真实链接
    report_path = gh / "OPEN_REPORT.html"
    if report_path.exists():
        text = report_path.read_text(encoding="utf-8")
        text = text.replace("<用户名>/<数据集名>", hf_id)
        text = text.replace("<你的 GitHub 仓库地址>", github_url)
        report_path.write_text(text, encoding="utf-8")
    _hash_tree(gh, gh / "GITHUB_SHA256SUMS.txt", gh / "GITHUB_MANIFEST.json")

    # ---------------- Hugging Face ----------------
    for name in ("training_trace.h5",):
        src = exp / name
        if src.exists():
            _copy(src, hf / name, link_large=True)
    trace_src = exp / "trace"
    if trace_src.exists():
        for p in sorted(trace_src.glob("*.h5")):
            _copy(p, hf / "trace" / p.name, link_large=True)
    for name in ("dataset_manifest.json", "environment.json"):
        src = exp / name
        if src.exists():
            _copy(src, hf / name)
    _sanitize_publication_json(hf / "dataset_manifest.json")
    _sanitize_publication_json(hf / "environment.json")
    # ZIP 是可选快照；默认不包含，避免和 trace 重复上传 2.58 GiB
    if args.include_archive:
        zip_src = AUDIT_ROOT / "records" / f"{args.experiment}_archive.zip"
        if zip_src.exists():
            _copy(zip_src, hf / zip_src.name, link_large=True)

    (hf / "README.md").write_text(
        HF_README.replace("__GITHUB_REPO__", github_url),
        encoding="utf-8")
    files = _hash_tree(hf, hf / "HF_SHA256SUMS.txt", hf / "HF_MANIFEST.json")

    print("=" * 70)
    print("GitHub 子集:", gh)
    for p in sorted(gh.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(gh)}  {format_bytes(p.stat().st_size)}")
    print("=" * 70)
    print("Hugging Face 目录:", hf)
    print(f"  文件数: {len(files)}，总大小: {format_bytes(sum(f['size_bytes'] for f in files))}")
    print("  说明: trace/ 与 training_trace.h5 使用硬链接，不额外占用 2.56 GiB。")
    if not args.include_archive:
        print("  ZIP: 默认不包含（与 trace 重复）；如需要加 --include-archive 重新生成。")
    print("=" * 70)
    print("下一步：确认 README.md / OPEN_REPORT.html 中的 HF 和 GitHub 链接正确。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())