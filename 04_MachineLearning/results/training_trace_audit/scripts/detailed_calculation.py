# -*- coding: utf-8 -*-
"""单神经元 / 输出层逐乘逐加展开。

数据来源分两类，输出中逐项标明：
  * 直接采集：Z1/H1/logits、参数、样本索引；
  * 派生/重放：用 dataset/X_int16 + 归一化参数重建输入，再用顺序累加展开。
顺序累加与 PyTorch BLAS 的累加顺序不一定相同，因此会同时报告
顺序累加、numpy dot、HDF5 直接记录值三者的差。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
AUDIT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import ORIGINAL_SRC, ensure_dir, now_iso, write_json  # noqa: E402

if str(ORIGINAL_SRC) not in sys.path:
    sys.path.insert(0, str(ORIGINAL_SRC))

from labels import CLASS_NAMES_EN, CLASS_NAMES_CN, N_CLASSES  # noqa: E402


def _load_config(exp_dir: Path, config_path: Path | None) -> dict:
    if config_path is not None and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
    with open(exp_dir / "metadata.json", "r", encoding="utf-8") as f:
        return json.load(f)["config"]


def _available_epochs(f: h5py.File) -> list[int]:
    out = []
    for k in f.keys():
        if k.startswith("epoch_"):
            try:
                out.append(int(k.split("_")[1]))
            except ValueError:
                pass
    return sorted(out)


def _sequential_sum_f32(values: np.ndarray) -> tuple[np.ndarray, np.float32]:
    """显式 float32 顺序累加，保留每一步中间结果。"""
    acc = np.float32(0.0)
    cumulative = np.empty(values.shape[0], dtype=np.float32)
    for i, v in enumerate(values):
        acc = np.float32(acc + np.float32(v))
        cumulative[i] = acc
    return cumulative, acc


def run(exp_dir: str | Path, *, config_path: Path | None = None, logger=None) -> dict:
    exp_dir = Path(exp_dir)
    log = logger.info if logger else print
    cfg = _load_config(exp_dir, config_path)
    dc_cfg = cfg.get("recording", {}).get("detailed_calculation", {})
    if not dc_cfg.get("enabled", True):
        log("单神经元详细计算已禁用，跳过")
        return {"enabled": False}

    out_dir = ensure_dir(exp_dir / "detailed_calculation")
    master = exp_dir / "training_trace.h5"
    with h5py.File(master, "r") as f:
        epochs = _available_epochs(f)
        if not epochs:
            raise RuntimeError("HDF5 中没有 epoch 数据")
        req_epoch = int(dc_cfg.get("epoch", 1))
        epoch = req_epoch if req_epoch in epochs else epochs[0]
        eg = f[f"epoch_{epoch:04d}"]
        batches = sorted(int(k.split("_")[1]) for k in eg.keys() if k.startswith("batch_"))
        req_batch = int(dc_cfg.get("batch", 1))
        batch = req_batch if req_batch in batches else batches[0]
        bg = eg[f"batch_{batch:04d}"]

        X_int16 = f["dataset/X_int16"][:]
        y_all = f["dataset/y"][:]
        mean = f["normalization/mean"][:].astype(np.float32)
        std = f["normalization/std"][:].astype(np.float32)
        W1 = bg["parameter_update/before/W1"][:].astype(np.float32)
        b1 = bg["parameter_update/before/b1"][:].astype(np.float32)
        W2 = bg["parameter_update/before/W2"][:].astype(np.float32)
        b2 = bg["parameter_update/before/b2"][:].astype(np.float32)
        sample_index = bg["forward/sample_index"][:]
        Z1 = bg["forward/Z1"][:]
        H1 = bg["forward/H1"][:]
        logits = bg["forward/logits"][:]
        y_true_batch = bg["forward/y_true"][:]
        y_pred_batch = bg["forward/y_pred"][:]
        X_direct = bg["forward/X"][:] if "X" in bg["forward"] else None

        s = int(dc_cfg.get("sample_in_batch", 0))
        if s >= len(sample_index):
            s = 0
        global_idx = int(sample_index[s])
        x_raw = X_int16[global_idx].astype(np.float32)
        x_norm = ((x_raw - mean) / std).astype(np.float32)
        neuron_ids = [int(v) for v in dc_cfg.get("hidden_neurons", [0, 3, 7, 15])]
        neuron_ids = [j for j in neuron_ids if 0 <= j < W1.shape[0]]

        comparisons = {
            "input_reconstruction": {},
            "hidden_layer": {},
            "output_layer": {},
        }
        if X_direct is not None:
            diff = float(np.max(np.abs(X_direct[s].astype(np.float64)
                                       - x_norm.astype(np.float64))))
            comparisons["input_reconstruction"] = {
                "stored_X_available": True,
                "max_abs_diff_reconstructed_vs_stored": diff,
                "source_stored": "directly_recorded_input_batch",
            }
        else:
            comparisons["input_reconstruction"] = {
                "stored_X_available": False,
                "source_reconstructed": "dataset/X_int16 + normalization + sample_index",
            }

        # ---------------- 隐藏层 -----------------
        for j in neuron_ids:
            w = W1[j].astype(np.float32)
            prod = (x_norm * w).astype(np.float32)
            cum, acc = _sequential_sum_f32(prod)
            z_before_bias = acc
            z_with_bias = np.float32(z_before_bias + b1[j])
            h = np.float32(max(0.0, z_with_bias))
            dot = np.float32(np.dot(x_norm, w))
            stored_z = np.float32(Z1[s, j])
            stored_h = np.float32(H1[s, j])
            df = pd.DataFrame({
                "feature_index": np.arange(len(x_raw), dtype=np.int64),
                "x_raw": x_raw,
                "x_norm_reconstructed": x_norm,
                "w1_j": w,
                "product_x_w": prod,
                "cumulative_sum_f32": cum,
            })
            csv_path = out_dir / f"hidden_neuron_{j:02d}_epoch_{epoch:04d}_batch_{batch:04d}_sample_{s:02d}.csv"
            df.to_csv(csv_path, index=False, encoding="utf-8-sig")
            comparisons["hidden_layer"][f"neuron_{j:02d}"] = {
                "source": "derived_replay_from_directly_recorded_params_and_dataset",
                "bias_b1_j": float(b1[j]),
                "sum_before_bias_sequential_f32": float(z_before_bias),
                "z_with_bias_sequential_f32": float(z_with_bias),
                "numpy_dot_plus_bias_f32": float(np.float32(dot + b1[j])),
                "stored_Z1_direct": float(stored_z),
                "relu_h_sequential": float(h),
                "stored_H1_direct": float(stored_h),
                "abs_diff_sequential_vs_stored_Z1": float(abs(z_with_bias - stored_z)),
                "abs_diff_dot_vs_stored_Z1": float(abs(np.float32(dot + b1[j]) - stored_z)),
                "abs_diff_relu_vs_stored_H1": float(abs(h - stored_h)),
                "csv": csv_path.name,
            }

        # ---------------- 输出层 -----------------
        # 使用直接记录的 H1；展开 16 个隐藏单元到每个类别。
        h_vec = H1[s].astype(np.float32)
        out_rows = []
        out_summary = {}
        for c in range(N_CLASSES):
            w = W2[c].astype(np.float32)
            prod = (h_vec * w).astype(np.float32)
            cum, acc = _sequential_sum_f32(prod)
            z = np.float32(acc + b2[c])
            stored = np.float32(logits[s, c])
            out_summary[f"class_{c}"] = {
                "class_name_en": CLASS_NAMES_EN[c],
                "class_name_cn": CLASS_NAMES_CN[c],
                "bias_b2_c": float(b2[c]),
                "sum_before_bias_sequential_f32": float(acc),
                "logit_sequential_f32": float(z),
                "logit_stored_direct": float(stored),
                "abs_diff_sequential_vs_stored": float(abs(z - stored)),
            }
            for i in range(len(h_vec)):
                out_rows.append({
                    "class_index": c, "class_name": CLASS_NAMES_EN[c],
                    "hidden_index": i, "h1_value": h_vec[i],
                    "w2_c": w[i], "product_h_w": prod[i],
                    "cumulative_sum_f32": cum[i],
                })
        out_df = pd.DataFrame(out_rows)
        out_csv = out_dir / f"output_layer_epoch_{epoch:04d}_batch_{batch:04d}_sample_{s:02d}.csv"
        out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        comparisons["output_layer"] = {
            "source": "derived_replay_using_directly_recorded_H1_and_params",
            "classes": out_summary,
            "csv": out_csv.name,
        }

        # softmax 对比（直接记录 logits 与重放 logits）
        replay_logits = np.array([out_summary[f"class_{c}"]["logit_sequential_f32"]
                                  for c in range(N_CLASSES)], dtype=np.float32)
        def softmax(a):
            a = a.astype(np.float64)
            e = np.exp(a - a.max())
            return e / e.sum()
        comparisons["prediction"] = {
            "y_true": int(y_true_batch[s]),
            "y_pred_direct": int(y_pred_batch[s]),
            "y_pred_replay": int(np.argmax(replay_logits)),
            "softmax_direct_logits": softmax(logits[s]).tolist(),
            "softmax_replay_logits": softmax(replay_logits).tolist(),
        }

    summary = {
        "type": "single_sample_neuron_expansion",
        "created_at": now_iso(),
        "experiment": exp_dir.name,
        "epoch": epoch,
        "batch": batch,
        "sample_in_batch": s,
        "sample_global_row": global_idx,
        "neuron_ids": neuron_ids,
        "formula": {
            "hidden": "z_j = sum_i x_i*w_ij + b_j ; h_j = max(0, z_j)",
            "output": "logit_c = sum_j h_j*w_cj + b_c",
        },
        "comparisons": comparisons,
        "sources": {
            "directly_recorded": ["Z1", "H1", "logits", "y_true", "y_pred",
                                  "W1/b1/W2/b2 before update", "sample_index"],
            "reconstructed": "x_norm from dataset/X_int16 + normalization/mean,std + sample_index",
            "derived": "per-feature products and cumulative sums (float32 sequential replay)",
            "caveat": ("顺序累加是教学用展开；PyTorch Linear 使用 BLAS/GEMM，累加顺序不同，"
                       "所以重放值与直接记录的 Z1 有极小差异，差异已在 summary 中量化。"),
        },
    }
    write_json(out_dir / "summary.json", summary)
    log("详细计算展开完成: epoch=%d batch=%d sample=%d neurons=%s",
        epoch, batch, s, neuron_ids)
    return summary


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else AUDIT_ROOT / "records" / "experiment_001"
    print(json.dumps(run(target), ensure_ascii=False, indent=2))