# -*- coding: utf-8 -*-
"""统一的标签映射与数据加载入口。

**标签映射状态：PROVISIONAL（推定，待验证）**

依据：
  - CSV 没有标签列；
  - 行序分块为 7 类 x (2500 train + 1500 test)，与论文 Table 2 的
    2500/1500 完全一致；
  - 类别名称按论文 Table 2 的顺序 0-6 推定；
  - Figshare 21781463 页面只说明 “normal state and six faults”，
    没有提供独立标签文件或类别顺序。

因此，本文件中的 CLASS_NAMES_* 只能作为实验假设使用。若后续获得作者
代码、Figshare 元数据或原始采集记录，应优先采用外部证据并更新此处。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# 标签映射状态（不要删除，训练脚本会在日志和 model_meta.json 中记录）
# ---------------------------------------------------------------------------
LABEL_MAPPING_STATUS = "provisional"
LABEL_MAPPING_SOURCE = (
    "Tao et al. (2024), Table 2, class order 0-6; "
    "Figshare 21781463 provides no independent label map"
)
LABEL_MAPPING_WARNING = (
    "类别名称按论文 Table 2 顺序推定；块边界和每类样本数与论文一致，"
    "但故障名称映射尚未得到独立验证。"
)

# ---------------------------------------------------------------------------
# 数据规模（由 CSV 审计确认）
# ---------------------------------------------------------------------------
N_CLASSES = 7
TRAIN_PER_CLASS = 2500
TEST_PER_CLASS = 1500
N_TRAIN = N_CLASSES * TRAIN_PER_CLASS   # 17500
N_TEST = N_CLASSES * TEST_PER_CLASS     # 10500
N_TOTAL = N_TRAIN + N_TEST              # 28000
N_FEATURES = 600

# 论文 Table 2 的类别顺序（推定）
CLASS_NAMES_EN = [
    "Healthy",
    "Poor tuning unit",
    "Broken rail",
    "Poor mechanical insulation joint",
    "Poor attenuator",
    "Fault of first capacitor at sending end",
    "Fault of third capacitor at receiving end",
]
CLASS_NAMES_CN = [
    "正常状态",
    "调谐单元不良",
    "断轨",
    "机械绝缘节不良",
    "衰耗器不良",
    "发送端第一个电容故障",
    "接收端第三个电容故障",
]
CLASS_NAMES_SHORT = [
    "Normal",
    "TuningUnit",
    "BrokenRail",
    "Insulation",
    "Attenuator",
    "CapSend",
    "CapReceive",
]


def infer_labels(n: int = N_TOTAL) -> tuple[np.ndarray, np.ndarray]:
    """按文件行序恢复标签与 split。

    行 [0, 17500)      : 7 类 x 2500，训练集
    行 [17500, 28000)  : 7 类 x 1500，测试集
    """
    if n != N_TOTAL:
        raise ValueError(f"expected {N_TOTAL} rows, got {n}")
    y = np.empty(n, dtype=np.int64)
    split = np.empty(n, dtype=object)
    for c in range(N_CLASSES):
        a, b = c * TRAIN_PER_CLASS, (c + 1) * TRAIN_PER_CLASS
        y[a:b] = c
        split[a:b] = "train"
        a2 = N_TRAIN + c * TEST_PER_CLASS
        b2 = N_TRAIN + (c + 1) * TEST_PER_CLASS
        y[a2:b2] = c
        split[a2:b2] = "test"
    return y, split


def load_dataset(data_dir: str | Path = "data") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """加载数据集，返回 (X, y, train_idx, test_idx)。

    X: float32, shape (28000, 600)
    y: int64, shape (28000,)
    优先读取 data/seven_class_int16.npz；不存在时回退到 CSV。
    """
    data_dir = Path(data_dir)
    npz_path = data_dir / "seven_class_int16.npz"
    split_path = data_dir / "split.npz"

    if npz_path.exists():
        with np.load(npz_path) as z:
            X = z["X"].astype(np.float32)
            y = z["y"].astype(np.int64)
    else:
        csv_path = data_dir / "seven_class.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"找不到 {npz_path} 或 {csv_path}。请先运行 src/data_analysis.py。"
            )
        import pandas as pd
        X = pd.read_csv(csv_path, header=None).to_numpy(dtype=np.float32)
        y, _ = infer_labels(len(X))

    if X.shape != (N_TOTAL, N_FEATURES):
        raise ValueError(f"unexpected X shape {X.shape}, expected {(N_TOTAL, N_FEATURES)}")

    if split_path.exists():
        with np.load(split_path) as z:
            train_idx = z["train_idx"].astype(np.int64)
            test_idx = z["test_idx"].astype(np.int64)
    else:
        _, split = infer_labels(len(X))
        train_idx = np.flatnonzero(split == "train")
        test_idx = np.flatnonzero(split == "test")

    return X, y, train_idx, test_idx


def class_name_cn(label: int) -> str:
    if not 0 <= int(label) < N_CLASSES:
        raise ValueError(f"label must be 0..{N_CLASSES - 1}, got {label}")
    return CLASS_NAMES_CN[int(label)]


def class_name_en(label: int) -> str:
    if not 0 <= int(label) < N_CLASSES:
        raise ValueError(f"label must be 0..{N_CLASSES - 1}, got {label}")
    return CLASS_NAMES_EN[int(label)]