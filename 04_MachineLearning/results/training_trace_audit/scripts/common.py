# -*- coding: utf-8 -*-
"""training_trace_audit 公共工具。

本模块只包含纯函数/常量，不参与训练计算，不会改变任何随机数状态。
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

RECORDER_VERSION = "1.0.0"
AUDIT_FORMAT = "training_trace_audit/hdf5-v1"

AUDIT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = AUDIT_ROOT.parent


def _find_original_ml_dir() -> Path:
    """自动查找原始机器学习项目目录，避免写死本机路径。

    1) 当前布局：<repo>/04_MachineLearning/results/training_trace_audit
    2) 兼容布局：<repo>/training_trace_audit + <repo>/04_MachineLearning
    3) 兼容布局：<workspace>/training_trace_audit +
       <workspace>/TM4C123_TinyMLP_TrackCircuit_Demo/04_MachineLearning
    4) 也可用环境变量 AUDIT_ML_DIR 显式指定 04_MachineLearning。
    """
    env = os.environ.get("AUDIT_ML_DIR")
    if env:
        p = Path(env).expanduser().resolve()
        if (p / "src" / "train_mlp.py").exists():
            return p
        raise FileNotFoundError(f"AUDIT_ML_DIR 指向的目录没有 src/train_mlp.py: {p}")

    project_name = "TM4C123_TinyMLP_TrackCircuit_Demo"
    candidates: list[Path] = []
    for base in [AUDIT_ROOT, *AUDIT_ROOT.parents]:
        candidates.append(base / "04_MachineLearning")
        candidates.append(base / project_name / "04_MachineLearning")
    for c in candidates:
        if (c / "src" / "train_mlp.py").exists():
            return c
    # 仅用于错误提示
    return AUDIT_ROOT.parent / project_name / "04_MachineLearning"


ORIGINAL_ML_DIR = _find_original_ml_dir()
ORIGINAL_SRC = ORIGINAL_ML_DIR / "src"
ORIGINAL_DATA = ORIGINAL_ML_DIR / "data"
ORIGINAL_RESULTS = ORIGINAL_ML_DIR / "results"
ORIGINAL_MODELS = ORIGINAL_ML_DIR / "models"
RECORDS_DIR = AUDIT_ROOT / "records"
FIGURES_DIRNAME = "figures"
ANOMALY_FILENAME = "anomaly_report.json"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def write_json(path: str | Path, obj: Any, *, indent: int = 2) -> Path:
    """原子写入 JSON（先写临时文件再替换）。"""
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent, default=json_default)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    return sha256_bytes(a.tobytes())


def format_bytes(n: float) -> str:
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0 or unit == "TiB":
            return f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} TiB"


def tensor_stats(arr: np.ndarray) -> dict:
    """对张量做只读统计，不修改输入。"""
    a = np.asarray(arr)
    out: dict[str, Any] = {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "size": int(a.size),
    }
    if a.size == 0:
        out.update({"max": None, "min": None, "mean": None, "std": None,
                    "l2_norm": 0.0, "abs_max": 0.0, "nan_count": 0, "inf_count": 0,
                    "has_nan": False, "has_inf": False})
        return out
    if not np.issubdtype(a.dtype, np.floating):
        a = a.astype(np.float64)
    af = a.astype(np.float64, copy=False)
    finite = np.isfinite(af)
    nan_count = int(np.isnan(af).sum())
    inf_count = int(np.isinf(af).sum())
    if finite.any():
        v = af[finite]
        out.update({
            "max": float(v.max()),
            "min": float(v.min()),
            "mean": float(v.mean()),
            "std": float(v.std()),
            "l2_norm": float(np.sqrt(np.sum(v * v))),
            "abs_max": float(np.abs(v).max()),
        })
    else:
        out.update({"max": None, "min": None, "mean": None, "std": None,
                    "l2_norm": None, "abs_max": None})
    out.update({"nan_count": nan_count, "inf_count": inf_count,
                "has_nan": bool(nan_count), "has_inf": bool(inf_count)})
    return out


def combine_stats(stats_dict: dict[str, dict]) -> dict:
    """把多个张量统计合并成全局统计（用于梯度范数、权重范数）。"""
    norms = [s["l2_norm"] for s in stats_dict.values() if s.get("l2_norm") is not None]
    abs_max = [s["abs_max"] for s in stats_dict.values() if s.get("abs_max") is not None]
    return {
        "l2_norm": float(np.sqrt(np.sum(np.square(norms)))) if norms else None,
        "abs_max": float(max(abs_max)) if abs_max else None,
        "has_nan": any(s.get("has_nan") for s in stats_dict.values()),
        "has_inf": any(s.get("has_inf") for s in stats_dict.values()),
    }


def param_numpy(param) -> np.ndarray:
    """torch 参数 -> 独立 numpy 副本（float32）。"""
    return param.detach().cpu().numpy().astype(np.float32, copy=True)


def state_to_numpy(state: dict) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().astype(np.float32, copy=True) for k, v in state.items()}


def numpy_to_state(state: dict[str, np.ndarray]) -> dict[str, "Any"]:
    import torch
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(torch.float32) for k, v in state.items()}


def environment_snapshot() -> dict:
    """记录运行环境；全部为观测值。"""
    info: dict[str, Any] = {
        "timestamp": now_iso(),
        "python": {
            "version": sys.version,
            "version_info": list(sys.version_info[:3]),
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "platform": platform.platform(),
            "cpu_count_logical": os.cpu_count(),
        },
        "packages": {},
    }
    for name in ("numpy", "pandas", "matplotlib", "h5py", "scipy", "sklearn", "torch", "tqdm"):
        try:
            mod = __import__(name)
            info["packages"][name] = getattr(mod, "__version__", "unknown")
        except Exception as exc:  # pragma: no cover - 仅环境记录
            info["packages"][name] = f"NOT_INSTALLED ({exc.__class__.__name__})"
    return info


def code_fingerprint(paths: Iterable[Path]) -> dict:
    out = {}
    for p in paths:
        p = Path(p)
        if p.exists():
            out[p.name if p.parent != ORIGINAL_SRC else f"original/{p.name}"] = {
                "path": str(p),
                "size": p.stat().st_size,
                "sha256": sha256_file(p),
            }
    return out