# -*- coding: utf-8 -*-
"""检查训练审计环境是否可复现。

用法：
    python scripts/check_audit_env.py
    python scripts/check_audit_env.py --strict        # 版本与 lock 文件不一致则退出 1
    python scripts/check_audit_env.py --check-data    # 额外校验数据集 SHA256
    python scripts/check_audit_env.py --check-trace   # 额外检查 HDF5 主文件/分卷
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import shutil
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
AUDIT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import AUDIT_ROOT, ORIGINAL_DATA, ORIGINAL_ML_DIR  # noqa: E402

LOCK = AUDIT_ROOT / "requirements-audit-lock.txt"

# pip 包名 -> importlib.metadata 名称
PACKAGE_ALIASES = {
    "pillow": "Pillow",
    "jinja2": "Jinja2",
    "markupsafe": "MarkupSafe",
    "scikit-learn": "scikit-learn",
    "typing_extensions": "typing_extensions",
    "python-dateutil": "python-dateutil",
}


def parse_lock(path: Path) -> dict[str, str]:
    pins = {}
    if not path.exists():
        return pins
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "==" not in line:
            continue
        name, ver = line.split("==", 1)
        pins[name.strip().lower()] = ver.strip()
    return pins


def installed_version(name: str) -> str | None:
    dist = PACKAGE_ALIASES.get(name.lower(), name)
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_data() -> bool:
    manifest_path = AUDIT_ROOT / "records" / "experiment_001" / "dataset_manifest.json"
    if not manifest_path.exists():
        print("[data] 未找到 dataset_manifest.json，跳过")
        return True
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(f"[data] 原始数据目录: {ORIGINAL_DATA}")
    ok = True
    for item in data.get("files", []):
        # 不信任清单里的绝对路径：按文件名到当前仓库的 data/ 下找，
        # 这样仓库换目录/换机器仍能校验。
        p = ORIGINAL_DATA / item.get("name", Path(item.get("path", "")).name)
        if not p.exists():
            print(f"[data] 缺失: {p}")
            ok = False
            continue
        actual = sha256_file(p)
        same = actual == item["sha256"]
        print(f"[data] {'OK ' if same else 'BAD'} {p.name} {actual[:16]}...")
        ok = ok and same
    return ok


def check_trace() -> bool:
    exp = AUDIT_ROOT / "records" / "experiment_001"
    import h5py
    master = exp / "training_trace.h5"
    if not master.exists():
        print("[trace] 未找到 training_trace.h5")
        return False
    with h5py.File(master, "r") as f:
        epochs = sorted(k for k in f.keys() if k.startswith("epoch_"))
        print(f"[trace] master 可读，epoch 链接 {len(epochs)} 个")
        if not epochs:
            return False
        first = f[epochs[0]]
        batches = [k for k in first.keys() if k.startswith("batch_")]
        print(f"[trace] {epochs[0]} batch 数: {len(batches)}")
        d = f[epochs[0]][sorted(batches)[0]]
        print("[trace] 示例形状:",
              "Z1", d["forward/Z1"].shape,
              "dW1", d["backward/dW1"].shape,
              "before/W1", d["parameter_update/before/W1"].shape)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--check-data", action="store_true")
    ap.add_argument("--check-trace", action="store_true")
    args = ap.parse_args(argv)

    print("=" * 68)
    print("training_trace_audit 环境检查")
    print("=" * 68)
    print("Python:", sys.version)
    print("解释器:", sys.executable)
    print("平台:", sys.platform)
    print("原始项目目录:", ORIGINAL_ML_DIR)
    try:
        import torch
        print("torch.__version__:", torch.__version__)
        print("torch.cuda.is_available():", torch.cuda.is_available())
    except Exception as exc:
        print("torch 导入失败:", exc)

    pins = parse_lock(LOCK)
    bad = []
    print("\n版本检查（lock 文件 vs 实际安装）:")
    print(f"{'package':24s} {'lock':16s} {'installed':16s} status")
    for name, expected in sorted(pins.items()):
        actual = installed_version(name)
        if name == "torch" and actual == "2.10.0" and expected == "2.10.0+cpu":
            status = "OK(local tag)"
        elif actual == expected:
            status = "OK"
        else:
            status = "MISMATCH"
            bad.append((name, expected, actual))
        print(f"{name:24s} {expected:16s} {str(actual):16s} {status}")

    print("\n磁盘:")
    usage = shutil.disk_usage(AUDIT_ROOT)
    print(f"  {AUDIT_ROOT}")
    print(f"  可用 {usage.free / 1024**3:.2f} GiB / 总计 {usage.total / 1024**3:.2f} GiB")
    if usage.free < 3.5 * 1024**3:
        print("  警告：完整复现记录约需 2.6 GiB，另加归档约 2.6 GiB；建议至少 8 GiB 空闲。")

    checks_ok = True
    if args.check_data:
        checks_ok = check_data() and checks_ok
    if args.check_trace:
        checks_ok = check_trace() and checks_ok

    if bad:
        print("\n版本有差异（非 strict 模式仍可继续；加 --strict 会在差异时退出 1）。")
    print("\n结论:", "环境可用" if (checks_ok and (not bad or not args.strict)) else "存在不一致/缺失")
    if args.strict and bad:
        return 1
    return 0 if checks_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())