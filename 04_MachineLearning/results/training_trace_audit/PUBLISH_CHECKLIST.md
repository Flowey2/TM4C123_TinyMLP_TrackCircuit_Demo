# 发布操作清单（照做即可）

## 0. 先确认两个目录

```text
training_trace_audit/github_upload/   约 79 MiB   -> GitHub
training_trace_audit/hf_upload/       约 2.56 GiB -> Hugging Face
```

原始 `training_trace_audit/records/experiment_001/` 没有被删除或移动。
`hf_upload/trace/` 是硬链接，不额外占 2.56 GiB。

## 0.1 下载后的一键体验

GitHub 子集里包含：

| 文件 | 作用 |
|---|---|
| `OPEN_REPORT.html` | **双击就能看** 14 张图和结论，完全不需要 Python |
| `run_view.bat` | 用默认浏览器打开 HTML |
| `run_audit.bat` | 检查 HDF5、重画 14 图、刷新 HTML；缺 h5py 会自动装 |
| `run_training.bat` | 完整重跑（首次自动下载 PyTorch 等约 1 GB） |

推荐目录结构（脚本会自动找 `04_MachineLearning`）：

```text
TM4C123_TinyMLP_TrackCircuit_Demo/
├── 03_Python_Runtime/
├── 04_MachineLearning/
└── training_trace_audit/     <- github_upload 的内容放这里
```

`run_*.bat` 会优先用 `03_Python_Runtime\python.exe`，找不到再用系统 Python；
不需要手动创建虚拟环境。只查看结果时完全不用装 Python。

## 1. 替换占位符

需要替换的占位符：

| 文件 | 占位符 | 替换成 |
|---|---|---|
| `github_upload/README.md` | `<用户名>/<数据集名>` | 你的 HF 数据集 ID，例如 `zhangsan/tiny-mlp-trace` |
| `github_upload/records/experiment_001/TRACE_NOTICE.md` | `<用户名>/<数据集名>` | 同上 |
| `github_upload/OPEN_REPORT.html` | `<用户名>/<数据集名>` | 同上 |
| `hf_upload/README.md` | `<你的 GitHub 仓库地址>` | 你的 GitHub 仓库 URL |
| `docs/publishing_guide.md`（可选） | 同上 | 同上 |

可以直接用编辑器全局搜索替换；也可以用 Python：

```python
from pathlib import Path
hf_id = "你的用户名/你的数据集名"
repo = "https://github.com/你的用户名/你的仓库"
for p in [Path("github_upload/README.md"),
          Path("github_upload/records/experiment_001/TRACE_NOTICE.md")]:
    s = p.read_text(encoding="utf-8").replace("<用户名>/<数据集名>", hf_id)
    p.write_text(s, encoding="utf-8")
p = Path("hf_upload/README.md")
s = p.read_text(encoding="utf-8").replace("<你的 GitHub 仓库地址>", repo)
p.write_text(s, encoding="utf-8")
```

## 2. 上传 GitHub

把 `github_upload/` 里的内容复制到你现有仓库（保留目录结构）：

```text
README.md
NOTICE.md
requirements-audit.txt
requirements-audit-lock.txt
.gitignore
config/
scripts/
docs/
records/experiment_001/
```

注意：

- `records/experiment_001/trace/` 里只有 `epoch_0001.h5`，这是故意的；
- `training_trace.h5` 的其余 ExternalLink 要等 HF 的 `trace/` 下载后才会通；
- 不要上传 `hf_upload/`；
- 不要上传 2.56 GiB 的 `trace/` 全量（除非你用 LFS 且配额够）。

## 3. 上传 Hugging Face

```bat
python -m pip install -U huggingface_hub
huggingface-cli login

huggingface-cli upload <用户名>/<数据集名> ^
  training_trace_audit/hf_upload . --repo-type dataset
```

上传后检查 HF 页面：

- `README.md` 是否是 Dataset card；
- `trace/` 是否有 66 个 `.h5`；
- `training_trace.h5` 是否存在；
- `sha256_manifest.json` 是否存在。

## 4. 验证互相引用

1. GitHub README 里的 HF 链接能打开；
2. HF README 里的 GitHub 链接能打开；
3. 从 HF 下载 `trace/`，放回：

```text
training_trace_audit/records/experiment_001/trace/
```

4. 本地读取：

```bat
python -c "import h5py; f=h5py.File(r'records/experiment_001/training_trace.h5','r'); print(len([k for k in f.keys() if k.startswith('epoch_')])); print(f['epoch_0066/batch_0247/forward/Z1'].shape)"
```

期望 `66` 和 `(6, 16)`。

## 5. 发布前最后检查

```bat
cd training_trace_audit
python scripts\check_audit_env.py --check-data --check-trace
python scripts\archive_manager.py records\experiment_001 verify
```

- 环境检查最后应为 `环境可用`；
- `integrity_check` 应为 `ok: true`；
- GitHub 子集最大文件应小于 100 MB；
- HF 总大小约 2.56 GiB，不含 ZIP；
- 保留 `NOTICE.md` 的数据集 CC BY 4.0 署名。

## 6. 归档 ZIP 的说明

当前 `records/experiment_001_archive.zip` 已被删除以释放空间（你之前清理磁盘时删的）。
它不是必须的：

- 权威副本是 `records/experiment_001/`；
- ZIP 只是 `experiment_001/` 的快照，和目录内容重复；
- 需要时重新生成：

```bat
python scripts\training_audit.py archive --experiment experiment_001
```

- 只生成清单、不生成 ZIP：

```bat
python scripts\training_audit.py archive --experiment experiment_001 --no-zip
```

不要把 ZIP 和 `trace/` 同时上传 HF，二者内容重复，白占 2.58 GiB。