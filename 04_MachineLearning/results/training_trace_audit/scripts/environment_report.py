# -*- coding: utf-8 -*-
"""环境、代码版本与数据集清单记录。"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from common import (
    ORIGINAL_DATA,
    ORIGINAL_ML_DIR,
    ORIGINAL_SRC,
    code_fingerprint,
    ensure_dir,
    environment_snapshot,
    format_bytes,
    now_iso,
    sha256_file,
    write_json,
)


def _git_commit(start: Path) -> dict:
    """向上查找 .git；本项目不是 git 仓库时如实记录。"""
    cur = Path(start).resolve()
    for parent in [cur, *cur.parents]:
        if (parent / ".git").exists():
            try:
                commit = subprocess.check_output(
                    ["git", "-C", str(parent), "rev-parse", "HEAD"],
                    stderr=subprocess.STDOUT, text=True, timeout=10,
                ).strip()
                status = subprocess.check_output(
                    ["git", "-C", str(parent), "status", "--porcelain"],
                    stderr=subprocess.STDOUT, text=True, timeout=10,
                ).strip()
                return {"is_git_repo": True, "root": str(parent),
                        "commit": commit, "dirty": bool(status)}
            except Exception as exc:
                return {"is_git_repo": True, "root": str(parent),
                        "error": f"{exc.__class__.__name__}: {exc}"}
    return {"is_git_repo": False, "reason": "未找到 .git 目录（原始项目未使用 git 管理）"}


def dataset_manifest(data_dir: str | Path = ORIGINAL_DATA) -> dict:
    data_dir = Path(data_dir)
    files = []
    for name in ("seven_class_int16.npz", "seven_class.csv", "split.npz", "labels.csv"):
        p = data_dir / name
        if p.exists():
            files.append({
                "name": name,
                "path": str(p),
                "size_bytes": int(p.stat().st_size),
                "size_human": format_bytes(p.stat().st_size),
                "sha256": sha256_file(p),
            })
    # 读取 npz 元信息（只读）
    npz_path = data_dir / "seven_class_int16.npz"
    split_path = data_dir / "split.npz"
    info = {"data_dir": str(data_dir), "files": files}
    if npz_path.exists():
        with np.load(npz_path) as z:
            X = z["X"]
            y = z["y"]
            info["X"] = {"shape": list(X.shape), "dtype": str(X.dtype),
                         "min": int(X.min()), "max": int(X.max()),
                         "n_bytes": int(X.nbytes)}
            info["y"] = {"shape": list(y.shape), "dtype": str(y.dtype),
                         "classes": sorted(int(v) for v in np.unique(y)),
                         "counts": {int(c): int((y == c).sum()) for c in np.unique(y)}}
    if split_path.exists():
        with np.load(split_path) as z:
            info["split"] = {
                "train_idx": {"size": int(len(z["train_idx"])), "dtype": str(z["train_idx"].dtype)},
                "test_idx": {"size": int(len(z["test_idx"])), "dtype": str(z["test_idx"].dtype)},
            }
    info["recorded_at"] = now_iso()
    return info


def build_environment_report(extra: dict | None = None) -> dict:
    report = {
        "report_type": "environment_and_provenance",
        "created_at": now_iso(),
        "environment": environment_snapshot(),
        "git": _git_commit(ORIGINAL_ML_DIR),
        "original_training_code": code_fingerprint([
            ORIGINAL_SRC / "train_mlp.py",
            ORIGINAL_SRC / "labels.py",
        ]),
        "audit_code": code_fingerprint(sorted(Path(__file__).resolve().parent.glob("*.py"))),
        "dataset": dataset_manifest(),
        "disk": {},
        "notes": [
            "本文件中的版本/哈希均为运行时实际读取，不是手工填写。",
            "原始项目不是 git 仓库，因此无法提供 commit；改用源文件 SHA256 作为代码版本指纹。",
            "原始训练使用 PyTorch；审计过程没有替换优化器、损失函数或数据预处理。",
        ],
    }
    try:
        usage = shutil.disk_usage(ORIGINAL_ML_DIR)
        report["disk"] = {"total": usage.total, "used": usage.used, "free": usage.free,
                          "total_human": format_bytes(usage.total),
                          "free_human": format_bytes(usage.free)}
    except Exception as exc:
        report["disk"] = {"error": str(exc)}
    if extra:
        report["extra"] = extra
    return report


def write_environment_report(out_dir: str | Path, extra: dict | None = None) -> Path:
    out_dir = ensure_dir(out_dir)
    report = build_environment_report(extra)
    path = write_json(out_dir / "environment.json", report)
    # 同时给人看的 Markdown
    env = report["environment"]
    ds = report["dataset"]
    lines = [
        "# 训练环境与数据清单",
        "",
        f"生成时间：{report['created_at']}",
        "",
        "## 1. 运行环境（自动读取）",
        "",
        f"- Python：`{env['python']['version']}`",
        f"- 解释器：`{env['python']['executable']}`",
        f"- 操作系统：`{env['platform']['platform']}`",
        f"- CPU 逻辑核数：{env['platform']['cpu_count_logical']}",
        "",
        "| 依赖 | 版本 |",
        "|---|---|",
    ]
    for name, ver in env["packages"].items():
        lines.append(f"| {name} | `{ver}` |")
    lines += [
        "",
        "## 2. 代码版本",
        "",
        f"- Git：{report['git']}",
        "",
        "| 文件 | 字节 | SHA256 |",
        "|---|---:|---|",
    ]
    for name, item in report["original_training_code"].items():
        lines.append(f"| {name} | {item['size']:,} | `{item['sha256']}` |")
    lines += [
        "",
        "## 3. 数据集文件",
        "",
        "| 文件 | 字节 | SHA256 |",
        "|---|---:|---|",
    ]
    for f in ds["files"]:
        lines.append(f"| {f['name']} | {f['size_bytes']:,} | `{f['sha256']}` |")
    if "X" in ds:
        lines += [
            "",
            f"- X 形状：{ds['X']['shape']}，dtype `{ds['X']['dtype']}`，取值范围 "
            f"{ds['X']['min']}..{ds['X']['max']}",
            f"- y 类别计数：{ds['y']['counts']}",
        ]
    if "split" in ds:
        lines.append(
            f"- 划分：train {ds['split']['train_idx']['size']:,} 条，"
            f"test {ds['split']['test_idx']['size']:,} 条（来自 split.npz）"
        )
    lines += [
        "",
        "## 4. 磁盘",
        "",
        f"- 可用空间：{report['disk'].get('free_human', '未知')}",
        "",
    ]
    (out_dir / "environment.md").write_text("\n".join(lines), encoding="utf-8")
    return path


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "records" / "_environment")
    print(write_environment_report(target))