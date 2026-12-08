# -*- coding: utf-8 -*-
"""独立有限差分梯度检查。

* 只在训练结束后运行；
* 使用最佳检查点参数的 float64 副本；
* 使用固定的官方测试样本（不参与训练）；
* 不修改正式训练过程，也不修改检查点文件。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
AUDIT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import ORIGINAL_DATA, ORIGINAL_SRC, ensure_dir, now_iso, write_json  # noqa: E402

if str(ORIGINAL_SRC) not in sys.path:
    sys.path.insert(0, str(ORIGINAL_SRC))

from labels import N_CLASSES, N_FEATURES, load_dataset  # noqa: E402
from train_mlp import TinyMLP  # noqa: E402


def _load_config(exp_dir: Path, config_path: Path | None) -> dict:
    if config_path is not None and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    meta = exp_dir / "metadata.json"
    if meta.exists():
        with open(meta, "r", encoding="utf-8") as f:
            return json.load(f)["config"]
    raise FileNotFoundError("无法找到审计配置")


def run(exp_dir: str | Path, *, config_path: Path | None = None, logger=None) -> dict:
    exp_dir = Path(exp_dir)
    log = logger.info if logger else print
    cfg = _load_config(exp_dir, config_path)
    gc_cfg = cfg.get("recording", {}).get("gradient_check", {})
    if not gc_cfg.get("enabled", True):
        log("梯度检查已禁用，跳过")
        return {"enabled": False}

    model_path = exp_dir / "final_model" / "best_model.pth"
    norm_path = exp_dir / "final_model" / "normalization.npz"
    if not model_path.exists() or not norm_path.exists():
        raise FileNotFoundError("缺少最终模型或归一化参数，请先完成记录训练")

    payload = torch.load(model_path, map_location="cpu", weights_only=False)
    state = payload["state_dict"]
    with np.load(norm_path) as z:
        mean = z["mean"].astype(np.float64)
        std = z["std"].astype(np.float64)

    X, y, _, test_idx = load_dataset(ORIGINAL_DATA)
    n_samples = int(gc_cfg.get("n_samples", 8))
    # 固定、跨类别的样本选择（不消耗随机数，不依赖训练顺序）
    positions = np.linspace(0, len(test_idx) - 1, n_samples).astype(np.int64)
    rows = test_idx[positions]
    x_raw = X[rows].astype(np.float32)
    x_norm = ((x_raw - mean.astype(np.float32)) / std.astype(np.float32)).astype(np.float32)
    y_batch = y[rows].astype(np.int64)

    model = TinyMLP(N_FEATURES, int(payload["config"].get("hidden_dim", 16)), N_CLASSES)
    model.load_state_dict(state)
    model = model.double()
    model.eval()

    criterion = nn.CrossEntropyLoss()
    x_t = torch.from_numpy(x_norm.astype(np.float64))
    y_t = torch.from_numpy(y_batch)

    model.zero_grad(set_to_none=True)
    logits = model(x_t)
    loss = criterion(logits, y_t)
    loss.backward()
    analytic = {name: p.grad.detach().clone() for name, p in model.named_parameters()}

    eps = float(gc_cfg.get("eps", 1e-4))
    n_entries = int(gc_cfg.get("n_entries_per_tensor", 3))
    rtol = float(gc_cfg.get("pass_threshold_relative_error", 1e-4))
    atol = float(gc_cfg.get("abs_tolerance", 1e-8))

    entries = []

    def loss_value() -> float:
        with torch.no_grad():
            return float(criterion(model(x_t), y_t).item())

    base_loss = loss_value()
    for name, param in model.named_parameters():
        flat = param.view(-1)
        n = flat.numel()
        if n_entries <= 0:
            continue
        idxs = np.unique(np.linspace(0, n - 1, n_entries).astype(np.int64))
        ana_flat = analytic[name].view(-1)
        for idx in idxs:
            original = float(flat[idx].item())
            with torch.no_grad():
                flat[idx] = original + eps
            lp = loss_value()
            with torch.no_grad():
                flat[idx] = original - eps
            lm = loss_value()
            with torch.no_grad():
                flat[idx] = original
            numeric = (lp - lm) / (2.0 * eps)
            ana = float(ana_flat[idx].item())
            abs_err = abs(numeric - ana)
            rel_err = abs_err / max(1e-12, abs(numeric) + abs(ana))
            passed = bool(abs_err <= atol + rtol * max(abs(numeric), abs(ana)))
            entries.append({
                "parameter": name,
                "flat_index": int(idx),
                "shape": list(param.shape),
                "numeric_gradient": numeric,
                "analytic_gradient": ana,
                "absolute_error": abs_err,
                "relative_error": rel_err,
                "passed": passed,
            })

    n_pass = sum(1 for e in entries if e["passed"])
    result = {
        "type": "finite_difference_gradient_check",
        "created_at": now_iso(),
        "checkpoint": "final_model/best_model.pth (best validation epoch)",
        "checkpoint_sha256": None,
        "data": {
            "source": "official test split rows, fixed evenly spaced positions",
            "n_samples": int(n_samples),
            "dataset_rows": [int(r) for r in rows],
            "y": [int(v) for v in y_batch],
            "normalization": "recorded training-split mean/std",
        },
        "config": {
            "eps": eps,
            "n_entries_per_tensor": n_entries,
            "pass_rule": "abs(numeric-analytic) <= atol + rtol*max(|numeric|,|analytic|)",
            "atol": atol,
            "rtol": rtol,
            "dtype": "float64 copy of recorded float32 parameters",
        },
        "batch_loss": base_loss,
        "n_checked": len(entries),
        "n_passed": n_pass,
        "all_passed": bool(n_pass == len(entries) and len(entries) > 0),
        "max_relative_error": float(max((e["relative_error"] for e in entries), default=0.0)),
        "max_absolute_error": float(max((e["absolute_error"] for e in entries), default=0.0)),
        "entries": entries,
        "note": ("梯度检查独立于正式训练，结果仅用于验证反向传播实现；"
                 "不会改变训练参数、数据顺序或最终模型。"),
    }
    from common import sha256_file
    result["checkpoint_sha256"] = sha256_file(model_path)

    out_dir = ensure_dir(exp_dir / "gradient_check")
    write_json(out_dir / "gradient_check.json", result)
    pd.DataFrame(entries).to_csv(out_dir / "gradient_check.csv", index=False,
                                 encoding="utf-8-sig")
    log("梯度检查: %d/%d 通过，最大相对误差 %.3e",
        n_pass, len(entries), result["max_relative_error"])
    return result


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else AUDIT_ROOT / "records" / "experiment_001"
    print(json.dumps(run(target), ensure_ascii=False, indent=2))