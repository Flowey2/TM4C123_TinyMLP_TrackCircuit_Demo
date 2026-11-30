# -*- coding: utf-8 -*-
"""环境自检：只检查，不安装、不修改环境。

用法:
    python src/check_env.py
"""
from __future__ import annotations

import importlib
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def line(title: str) -> None:
    print("\n" + "=" * 62)
    print(title)
    print("=" * 62)


def check_import(name: str, required: bool = True) -> tuple[bool, str]:
    try:
        mod = importlib.import_module(name)
        version = getattr(mod, "__version__", "unknown")
        print(f"  [OK]   {name:<12} {version}")
        return True, version
    except Exception as e:  # noqa: BLE001
        status = "MISSING" if required else "optional"
        print(f"  [FAIL] {name:<12} {status}: {type(e).__name__}: {e}")
        return False, ""


def main() -> int:
    line("1. Python")
    print(f"  version   : {sys.version.split()[0]}")
    print(f"  executable: {sys.executable}")
    print(f"  platform  : {platform.platform()}")
    print(f"  cwd       : {os.getcwd()}")
    print(f"  project   : {ROOT}")

    line("2. 依赖包（只检查，不安装）")
    ok_np, _ = check_import("numpy")
    ok_pd, _ = check_import("pandas")
    ok_sk, _ = check_import("sklearn")
    ok_mpl, _ = check_import("matplotlib")
    ok_torch, _ = check_import("torch")

    if ok_torch:
        import torch
        print(f"  torch cuda available: {torch.cuda.is_available()}")
        print(f"  torch threads       : {torch.get_num_threads()}")
        # 极小前向/反向，确认 CPU 后端可用
        try:
            x = torch.randn(4, 8)
            w = torch.randn(3, 8, requires_grad=True)
            y = (x @ w.T).sum()
            y.backward()
            print("  [OK]   torch CPU forward/backward")
        except Exception as e:  # noqa: BLE001
            print(f"  [FAIL] torch CPU forward/backward: {e}")
            ok_torch = False

    line("3. 数据文件")
    data_dir = ROOT / "data"
    files = {
        "原始 CSV": data_dir / "seven_class.csv",
        "int16 NPZ": data_dir / "seven_class_int16.npz",
        "split NPZ": data_dir / "split.npz",
        "labels CSV": data_dir / "labels.csv",
    }
    data_ok = True
    for label, path in files.items():
        if path.exists():
            print(f"  [OK]   {label:<10} {path.name:<28} {path.stat().st_size:>12,} bytes")
        else:
            print(f"  [MISS] {label:<10} {path}")
            data_ok = False

    line("4. 结论")
    critical = ok_np and ok_pd and ok_sk and ok_mpl and ok_torch
    if critical:
        print("  环境满足 Tiny MLP 训练/导出的要求。")
        if not data_ok:
            print("  提示：部分数据文件缺失；可先运行 src/data_analysis.py 从 CSV 重新生成。")
        print("  下一步: python src/train_mlp.py")
        return 0
    missing = [name for name, ok in (
        ("numpy", ok_np), ("pandas", ok_pd), ("sklearn", ok_sk),
        ("matplotlib", ok_mpl), ("torch", ok_torch),
    ) if not ok]
    print("  缺少关键依赖：" + ", ".join(missing))
    print("  请在有网络的环境中使用以下命令安装，脚本本身不会自动安装：")
    print("      python -m pip install -r requirements.txt")
    print("  如果使用现有虚拟环境，请先激活它，不要重装 Python。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())