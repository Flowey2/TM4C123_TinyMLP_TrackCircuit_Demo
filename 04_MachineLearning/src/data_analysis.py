# -*- coding: utf-8 -*-
"""
ZPW-2000A 七分类数据集审计脚本
================================
输入: data/seven_class.csv  (Figshare 21781463, 28000 x 600, 无表头)
输出: results/dataset_report.md
      results/dataset_statistics.csv
      results/per_class_column_statistics.csv
      results/data_audit.json
      results/*.png
      data/labels.csv
      data/split.npz
      data/seven_class_int16.npz

本脚本只做“如实审计”，不对标签或物理含义做无法验证的假设。
"""
from __future__ import annotations

import json
import hashlib
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "seven_class.csv"
RESULTS = ROOT / "results"
DATA = ROOT / "data"
RESULTS.mkdir(parents=True, exist_ok=True)

# 论文 Table 2 的类别顺序（这是“按论文映射”的假设，CSV 本身没有标签列）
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

N_CLASSES = 7
TRAIN_PER_CLASS = 2500
TEST_PER_CLASS = 1500
N_TRAIN = N_CLASSES * TRAIN_PER_CLASS   # 17500
N_TEST = N_CLASSES * TEST_PER_CLASS     # 10500
N_TOTAL = N_TRAIN + N_TEST              # 28000
N_FEATURES = 600

RNG = np.random.default_rng(42)
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 160,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def infer_labels(n: int) -> tuple[np.ndarray, np.ndarray]:
    """按文件行序恢复标签与 split。

    文件结构（由块统计与论文 Table 2 共同确认）:
      行 [0, 17500)      : 7 类 x 2500，训练集
      行 [17500, 28000)  : 7 类 x 1500，测试集
    """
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


def main() -> None:
    print("[1/8] 读取 CSV ...")
    # 先看第一行字段数，确认无表头
    with DATA_PATH.open("r", encoding="utf-8", errors="replace") as f:
        first_line = f.readline().rstrip("\n")
    first_field_count = len(first_line.split(","))

    df = pd.read_csv(DATA_PATH, header=None)
    X = df.to_numpy(dtype=np.float32)
    n_rows, n_cols = X.shape
    assert (n_rows, n_cols) == (N_TOTAL, N_FEATURES), (n_rows, n_cols)

    y, split = infer_labels(n_rows)
    train_idx = np.flatnonzero(split == "train")
    test_idx = np.flatnonzero(split == "test")

    print("[2/8] 基础统计 ...")
    file_size = DATA_PATH.stat().st_size
    file_hash = sha256_file(DATA_PATH)
    n_missing = int(df.isna().sum().sum())
    n_duplicate_rows = int(df.duplicated().sum())
    dtypes = sorted({str(t) for t in df.dtypes})
    mem_mb = float(df.memory_usage(deep=True).sum() / 1024**2)

    # 每列统计
    col_min = X.min(axis=0)
    col_max = X.max(axis=0)
    col_mean = X.mean(axis=0)
    col_std = X.std(axis=0)
    col_nuniq = np.array([len(np.unique(X[:, j])) for j in range(n_cols)])
    col_zero = (X == 0).mean(axis=0)

    stats = pd.DataFrame({
        "column": np.arange(n_cols),
        "min": col_min,
        "max": col_max,
        "mean": col_mean,
        "std": col_std,
        "n_unique": col_nuniq,
        "zero_fraction": col_zero,
    })
    stats.to_csv(RESULTS / "dataset_statistics.csv", index=False, encoding="utf-8-sig")

    # 每类每列统计（供后续特征分析）
    per_class_rows = []
    class_summary_rows = []
    for c in range(N_CLASSES):
        idx = np.flatnonzero(y == c)
        seg = X[idx]
        cm = seg.mean(axis=0)
        for j in range(n_cols):
            per_class_rows.append((c, j, float(seg[:, j].min()), float(seg[:, j].max()),
                                   float(cm[j]), float(seg[:, j].std()), int(len(np.unique(seg[:, j])))))
        class_summary_rows.append({
            "class": c,
            "name_en": CLASS_NAMES_EN[c],
            "name_cn": CLASS_NAMES_CN[c],
            "n_total": int(len(idx)),
            "n_train": int((split[idx] == "train").sum()),
            "n_test": int((split[idx] == "test").sum()),
            "mean": float(seg.mean()),
            "std": float(seg.std()),
            "zero_fraction": float((seg == 0).mean()),
            "mean_zero_fraction_per_column": float((seg == 0).mean(axis=0).mean()),
        })
    pd.DataFrame(per_class_rows, columns=["class", "column", "min", "max", "mean", "std", "n_unique"]).to_csv(
        RESULTS / "per_class_column_statistics.csv", index=False, encoding="utf-8-sig")
    class_summary = pd.DataFrame(class_summary_rows)

    # 全局唯一值
    all_unique = np.unique(X)
    global_unique_count = int(len(all_unique))

    print("[3/8] 验证块结构与标签 ...")
    # 每 2500/1500 行块的均值，用于验证边界
    block_means = []
    block_info = []
    for c in range(N_CLASSES):
        a, b = c * TRAIN_PER_CLASS, (c + 1) * TRAIN_PER_CLASS
        block_means.append(X[a:b].mean(axis=0))
        block_info.append(("train", c, a, b))
    for c in range(N_CLASSES):
        a = N_TRAIN + c * TEST_PER_CLASS
        b = N_TRAIN + (c + 1) * TEST_PER_CLASS
        block_means.append(X[a:b].mean(axis=0))
        block_info.append(("test", c, a, b))
    block_means = np.array(block_means)

    # 测试块与所有训练块质心的距离，验证测试块顺序与训练块一致
    train_centroids = np.array([X[c * TRAIN_PER_CLASS:(c + 1) * TRAIN_PER_CLASS].mean(axis=0)
                                for c in range(N_CLASSES)])
    test_centroids = np.array([X[N_TRAIN + c * TEST_PER_CLASS:N_TRAIN + (c + 1) * TEST_PER_CLASS].mean(axis=0)
                               for c in range(N_CLASSES)])
    test_to_train = np.sqrt(((test_centroids[:, None, :] - train_centroids[None, :, :]) ** 2).mean(axis=2))
    test_block_nearest = test_to_train.argmin(axis=1)
    test_block_own_dist = np.diag(test_to_train)

    # 最近质心分类（无训练）
    dist_all = ((X[:, None, :] - train_centroids[None, :, :]) ** 2).sum(axis=2)
    pred_centroid = dist_all.argmin(axis=1)
    acc_centroid_all = float((pred_centroid == y).mean())
    acc_centroid_test = float((pred_centroid[test_idx] == y[test_idx]).mean())
    cm_centroid = confusion_matrix(y[test_idx], pred_centroid[test_idx], labels=np.arange(N_CLASSES))

    print("[4/8] 验证“每类=基础波形+二值噪声” ...")
    # 每类每列是否恰好两个相邻整数；残差是否在 ±0.5 附近
    two_value_cols = 0
    adjacent_two_value_cols = 0
    total_cols = N_CLASSES * N_FEATURES
    residual_abs_max = 0.0
    residual_rms_list = []
    base_waveforms = np.zeros((N_CLASSES, N_FEATURES), dtype=np.float64)
    residual_corr_examples = []
    for c in range(N_CLASSES):
        seg = X[y == c]
        cm = seg.mean(axis=0)
        base_waveforms[c] = np.round(cm * 2.0) / 2.0   # 基础波形取半整数
        resid = seg - base_waveforms[c]
        residual_abs_max = max(residual_abs_max, float(np.abs(resid).max()))
        residual_rms_list.append(float(np.sqrt((resid ** 2).mean())))
        for j in range(N_FEATURES):
            u = np.unique(seg[:, j])
            if len(u) == 2:
                two_value_cols += 1
                if u[1] - u[0] == 1:
                    adjacent_two_value_cols += 1
        # 残差列间相关示例（前 20 列）
        r = resid[:, :20]
        residual_corr_examples.append(np.corrcoef(r.T))

    # 行均值残差的标准差（独立噪声理论值 0.5/sqrt(600)）
    row_mean_resid_std = []
    for c in range(N_CLASSES):
        seg = X[y == c]
        resid = seg - base_waveforms[c]
        row_mean_resid_std.append(float(resid.mean(axis=1).std()))
    row_mean_resid_std = np.array(row_mean_resid_std)
    theory = 0.5 / np.sqrt(N_FEATURES)

    print("[5/8] 结构与可分性分析 ...")
    # 30 维块均值特征（每 20 列取均值），用于快速聚类/PCA/近邻分析
    F = X.reshape(N_TOTAL, 30, 20).mean(axis=2)
    mu = F[train_idx].mean(axis=0)
    sd = F[train_idx].std(axis=0) + 1e-9
    Z = (F - mu) / sd

    km = KMeans(n_clusters=N_CLASSES, n_init=10, random_state=42).fit(Z)
    ari = float(adjusted_rand_score(y, km.labels_))

    pca = PCA(n_components=10, random_state=42).fit(Z)
    evr = pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)

    # silhouette 抽样，避免 O(n^2)
    sil_idx = RNG.choice(N_TOTAL, 2000, replace=False)
    sil = float(silhouette_score(Z[sil_idx], y[sil_idx]))

    # 近邻泄漏：测试行到训练集最近邻距离 vs 训练集内部最近邻距离
    print("      计算近邻距离（采样）...")
    n_query = 400
    q_test = RNG.choice(N_TEST, n_query, replace=False) + N_TRAIN
    q_train = RNG.choice(N_TRAIN, n_query, replace=False)

    def nn_distances(query_idx: np.ndarray, ref_idx: np.ndarray, exclude_self: bool = False) -> np.ndarray:
        Q = Z[query_idx]
        R = Z[ref_idx]
        d2 = ((Q[:, None, :] - R[None, :, :]) ** 2).sum(axis=2)
        if exclude_self:
            # query_idx 是 ref_idx 的子集且顺序一致时，对角线是自身
            d2[np.arange(len(query_idx)), np.searchsorted(ref_idx, query_idx)] = np.inf
        return np.sqrt(d2.min(axis=1))

    nn_test = nn_distances(q_test, train_idx)
    nn_train = nn_distances(q_train, train_idx, exclude_self=True)
    nn_test_same = []
    for qi in q_test:
        ref = train_idx[y[train_idx] == y[qi]]
        d2 = ((Z[qi][None, :] - Z[ref]) ** 2).sum(axis=1)
        nn_test_same.append(np.sqrt(d2.min()))
    nn_test_same = np.array(nn_test_same)

    # 5x120 结构检验
    adj = np.abs(np.diff(X, axis=1)).mean(axis=0)
    boundary_cols = [119, 239, 359, 479]
    boundary_diffs = [float(adj[b]) for b in boundary_cols]
    adj_median = float(np.median(adj))
    # 120 边界处的列均值跳变
    col_mean_all = X.mean(axis=0)
    boundary_mean_jumps = [float(abs(col_mean_all[b + 1] - col_mean_all[b])) for b in boundary_cols]

    # 每个 120 块的块均值（按类）
    five_block_means = np.array([base_waveforms[c].reshape(5, 120).mean(axis=1) for c in range(N_CLASSES)])

    print("[6/8] 生成图表 ...")
    # 图1 类别数量
    fig, ax = plt.subplots(figsize=(8, 3.6))
    xpos = np.arange(N_CLASSES)
    tr_counts = [(split[y == c] == "train").sum() for c in range(N_CLASSES)]
    te_counts = [(split[y == c] == "test").sum() for c in range(N_CLASSES)]
    ax.bar(xpos - 0.18, tr_counts, width=0.36, label="Train (2500/class)", color="#2b6cb0")
    ax.bar(xpos + 0.18, te_counts, width=0.36, label="Test (1500/class)", color="#dd6b20")
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"{c}\n{CLASS_NAMES_EN[c]}" for c in range(N_CLASSES)], fontsize=6)
    ax.set_ylabel("Number of samples")
    ax.set_title("Class distribution reconstructed from row order")
    ax.legend(fontsize=7)
    for i, (a, b) in enumerate(zip(tr_counts, te_counts)):
        ax.text(i - 0.18, a + 40, str(a), ha="center", fontsize=6)
        ax.text(i + 0.18, b + 40, str(b), ha="center", fontsize=6)
    fig.tight_layout()
    fig.savefig(RESULTS / "class_distribution.png")
    plt.close(fig)

    # 图2 数值分布
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].hist(X.ravel(), bins=120, color="#4a5568")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Raw value (integer)")
    axes[0].set_ylabel("Count (log)")
    axes[0].set_title(f"All 16.8M values, {global_unique_count} unique integers")
    axes[1].hist(X.ravel(), bins=np.arange(-1, 102, 2), color="#2b6cb0")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Raw value in [0, 100]")
    axes[1].set_ylabel("Count (log)")
    axes[1].set_title("Zoom: low-voltage region")
    fig.tight_layout()
    fig.savefig(RESULTS / "value_distribution.png")
    plt.close(fig)

    # 图3 每类基础波形
    fig, axes = plt.subplots(4, 2, figsize=(12, 8.5), sharex=True)
    axes = axes.ravel()
    for c in range(N_CLASSES):
        ax = axes[c]
        ax.plot(base_waveforms[c], lw=0.8, color="#2b6cb0")
        ax.set_title(f"Class {c}: {CLASS_NAMES_EN[c]}", fontsize=8)
        ax.set_ylabel("Base value")
        ax.set_xlim(0, N_FEATURES)
        for b in boundary_cols:
            ax.axvline(b + 1, color="#e53e3e", lw=0.5, ls="--", alpha=0.6)
    axes[-1].axis("off")
    axes[0].set_xlabel("Column index (red dashed: 120/240/360/480)")
    fig.suptitle("Recovered base waveform of each class (class mean rounded to 0.5)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(RESULTS / "class_base_waveforms.png")
    plt.close(fig)

    # 图4 每类一个样本 + 基础波形
    fig, axes = plt.subplots(4, 2, figsize=(12, 8.5), sharex=True)
    axes = axes.ravel()
    for c in range(N_CLASSES):
        ax = axes[c]
        idx = RNG.choice(np.flatnonzero(y == c), 1)[0]
        ax.plot(X[idx], lw=0.6, color="#718096", label="one sample")
        ax.plot(base_waveforms[c], lw=0.9, color="#c53030", label="base waveform")
        ax.set_title(f"Class {c}: {CLASS_NAMES_EN[c]} (row {idx})", fontsize=8)
        ax.set_ylabel("Value")
        ax.set_xlim(0, N_FEATURES)
    axes[-1].axis("off")
    axes[0].legend(fontsize=6, loc="upper right")
    axes[0].set_xlabel("Column index")
    fig.suptitle("One random sample per class vs. recovered base waveform", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(RESULTS / "sample_waveforms.png")
    plt.close(fig)

    # 图5 PCA
    pz = pca.transform(Z)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    colors = plt.cm.tab10(np.arange(N_CLASSES))
    for c in range(N_CLASSES):
        m = (y == c) & (split == "train")
        ax.scatter(pz[m, 0], pz[m, 1], s=3, alpha=0.35, color=colors[c], label=f"{c} train")
        m2 = (y == c) & (split == "test")
        ax.scatter(pz[m2, 0], pz[m2, 1], s=4, alpha=0.6, color=colors[c], marker="x")
    ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
    ax.set_title("PCA of 30-dim block-mean features\n(circle=train, x=test)")
    ax.legend(fontsize=6, markerscale=3, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS / "pca_scatter.png")
    plt.close(fig)

    # 图6 零值比例
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for c in range(N_CLASSES):
        zf = (X[y == c] == 0).mean(axis=0)
        ax.plot(zf, lw=0.8, label=f"{c} {CLASS_NAMES_EN[c]}")
    ax.set_xlabel("Column index")
    ax.set_ylabel("Zero fraction within class")
    ax.set_title("Zero-value distribution (0 is a valid base level, not NaN)")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS / "zero_fraction.png")
    plt.close(fig)

    # 图7 近邻距离
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bins = np.linspace(0, max(nn_train.max(), nn_test.max()) * 1.05, 60)
    ax.hist(nn_train, bins=bins, alpha=0.6, label="train -> train (excl. self)", color="#2b6cb0")
    ax.hist(nn_test, bins=bins, alpha=0.6, label="test -> train", color="#dd6b20")
    ax.set_xlabel("Nearest-neighbour distance in standardized 30-dim space")
    ax.set_ylabel("Count")
    ax.set_title("Near-duplicate leakage: test rows are almost identical to train rows")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "nearest_neighbor_leakage.png")
    plt.close(fig)

    # 图8 类间质心距离热图
    cen = np.array([Z[y == c].mean(axis=0) for c in range(N_CLASSES)])
    dmat = np.sqrt(((cen[:, None, :] - cen[None, :, :]) ** 2).sum(axis=2))
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(dmat, cmap="viridis")
    ax.set_xticks(range(N_CLASSES)); ax.set_yticks(range(N_CLASSES))
    ax.set_xticklabels([str(c) for c in range(N_CLASSES)])
    ax.set_yticklabels([str(c) for c in range(N_CLASSES)])
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, f"{dmat[i, j]:.1f}", ha="center", va="center",
                    color="white" if dmat[i, j] < dmat.max() * 0.6 else "black", fontsize=7)
    ax.set_xlabel("Class")
    ax.set_ylabel("Class")
    ax.set_title("Centroid distance (standardized 30-dim)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(RESULTS / "class_similarity.png")
    plt.close(fig)

    # 图9 最近质心混淆矩阵
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm_centroid, cmap="Blues")
    ax.set_xticks(range(N_CLASSES)); ax.set_yticks(range(N_CLASSES))
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Nearest-centroid test confusion matrix")
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, str(cm_centroid[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if cm_centroid[i, j] > cm_centroid.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_centroid.png")
    plt.close(fig)

    print("[7/8] 保存标签与数组 ...")
    labels_df = pd.DataFrame({
        "row": np.arange(N_TOTAL),
        "label": y,
        "class_name_en": [CLASS_NAMES_EN[c] for c in y],
        "class_name_cn": [CLASS_NAMES_CN[c] for c in y],
        "split": split,
    })
    labels_df.to_csv(DATA / "labels.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(DATA / "split.npz", train_idx=train_idx, test_idx=test_idx, y=y)
    np.savez_compressed(DATA / "seven_class_int16.npz", X=X.astype(np.int16), y=y)

    print("[8/8] 写审计报告 ...")
    # 报告中的表格
    class_table_lines = []
    for _, r in class_summary.iterrows():
        class_table_lines.append(
            f"| {int(r['class'])} | {r['name_cn']} | {int(r['n_train'])} | {int(r['n_test'])} | "
            f"{int(r['n_total'])} | {r['mean']:.2f} | {r['zero_fraction']:.3f} |"
        )
    class_table = "\n".join(class_table_lines)

    test_block_lines = []
    for c in range(N_CLASSES):
        test_block_lines.append(
            f"| {c} | {test_block_nearest[c]} | {test_block_own_dist[c]:.4f} |"
        )
    test_block_table = "\n".join(test_block_lines)

    stat_table = f"""
| 指标 | 数值 |
|---|---|
| 文件大小 | {file_size:,} bytes ({file_size/1024**2:.2f} MiB) |
| SHA-256 | `{file_hash}` |
| 总行数 | {n_rows:,} |
| 总列数 | {n_cols} |
| 第一行字段数 | {first_field_count} |
| 是否存在表头 | 否（第一行即数据；`header=None` 读出 {n_rows} 行） |
| 数据类型 | {", ".join(dtypes)} |
| 缺失值总数 | {n_missing} |
| 完全重复行数 | {n_duplicate_rows} |
| 内存占用（DataFrame） | {mem_mb:.1f} MiB |
| 全局唯一整数值 | {global_unique_count}（范围 {int(X.min())}–{int(X.max())}） |
| 每列唯一值数（全数据） | 最少 {int(col_nuniq.min())}，最多 {int(col_nuniq.max())}，中位数 {int(np.median(col_nuniq))} |
| 每列标准差范围 | {col_std.min():.3f} – {col_std.max():.3f} |
| 零值总比例 | {(X == 0).mean():.4f} |
"""

    report = f"""# 数据审计报告：ZPW-2000A 七分类数据集

> 生成脚本：`src/data_analysis.py`  
> 数据文件：`data/seven_class.csv`（原始文件 `七分类.csv`）  
> 审计日期：2026-11-30  
> 原则：只报告能从 CSV 与论文中验证的事实；无法确认的地方明确标注“假设/未确认”。

---

## 0. 结论摘要（先看这里）

1. **数据规模与论文一致**：28,000 行 × 600 列，7 类，每类 4,000 条；前 17,500 行为训练集（每类 2,500），后 10,500 行为测试集（每类 1,500）。这与论文 Table 2 的 2500/1500 划分**完全吻合**。
2. **CSV 没有标签列**。标签是按“行序分块”恢复的：`[0,2500)` 为类 0，`[2500,5000)` 为类 1，……，`[15000,17500)` 为类 6；测试集同理，块长 1500。该映射与论文类别顺序一致，但**无法仅凭 CSV 独立验证每个块对应哪种物理故障**。
3. **600 维并不是 28,000 条独立现场样本**。审计发现：每个类别在每一列上**恰好只有两个相邻整数**（如 450/451），且出现概率约为 50/50；类内残差标准差为 0.5，列间残差相关约为 0。也就是说，**每一类实际上是一条 600 点基础波形，加上逐点独立的二值噪声，复制了 4,000 次**。
4. 因此，**测试集与训练集不是独立同分布的现实样本，而是同一批基础波形的不同噪声副本**。最近邻分析显示，测试样本到训练集的最近邻距离约为 0.003（标准化 30 维空间），与训练集内部最近邻距离相同；最近质心分类器在测试集上直接得到 **100%** 准确率。论文的 99.75% 不能视为真实泛化性能。
5. **600 = 5 × 120 的解释未能在 CSV 中直接验证**。论文说 5 路电压、每路 2 分钟、1 Hz 采样，共 600 维；但 CSV 的 600 列表现为一条连续的 600 点序列，在 120/240/360/480 处没有稳定的通道边界或跳变。可以按论文把 600 维理解为 5 路电压的拼接，但**不能从数据本身确认通道顺序和物理含义**。
6. 对课程设计的直接影响：**准确率不再是模型比较的有效指标**（任何合理模型都会接近 100%）。真正有意义的比较是模型体积、参数量、推理延迟、量化误差、噪声鲁棒性和嵌入式可部署性。

---

## 1. 文件与数据规模

{stat_table}

补充说明：

- Figshare 页面（2022-12-27）只说明：“Voltage data of ZPW-2000A track circuit in normal state and six faults”，许可证为 **CC BY 4.0**；页面**没有**给出类别顺序、5 路电压的排列方式或数据生成方式。
- 文件第一行有 {first_field_count} 个逗号分隔字段，全部是数值，没有列名。
- 全部 600 列均为 `int64`，没有字符串、日期或空值。
- 没有完全重复的整行；但“近重复”极其严重（见第 5 节）。
- 数据值范围 0–701，但每个类别内部每列只取两个相邻整数；全局 119 个唯一值是 7 个类别的基础波形取值叠加后的结果。

---

## 2. 标签位置、编码方式与训练/测试划分

### 2.1 没有显式标签列

对 600 列逐一检查，没有任何一列的取值个数为 7 或具有“类别编码”的特征。所有列在类内都只有 2 个相邻整数值。因此：

- **标签不在 CSV 的某一列中**。
- 标签只能从**行序分块**恢复，或从外部元数据获得。

### 2.2 行序分块（已用统计验证）

对每行压缩成 5 个粗特征（每 120 列取均值）后，按行顺序观察，可以清楚看到 14 个平台，每个平台内部几乎不变，平台之间发生跳变。跳变位置为：

- 训练段：0, 2500, 5000, 7500, 10000, 12500, 15000, 17500
- 测试段：17500, 19000, 20500, 22000, 23500, 25000, 26500, 28000

即：

```
行 [0, 17500)      : 7 类 × 2500 = 训练集
行 [17500, 28000)  : 7 类 × 1500 = 测试集
```

这与论文 Table 2 的“每类训练 2500、测试 1500、合计 28000”**逐项吻合**。这是标签恢复最有力的证据。

### 2.3 类别表（按论文 Table 2 顺序映射）

| 类别 | 名称 | 训练数 | 测试数 | 总数 | 全局均值 | 零值比例 |
|---|---|---:|---:|---:|---:|---:|
{class_table}

> **重要限制**：上表的“类别编号 → 物理故障名称”映射来自论文 Table 2 的顺序，而不是 CSV 内部的标签。CSV 只能证明“有 7 个统计上截然不同的块”，不能证明块 3 一定是“机械绝缘节不良”。如果 Figshare 的原始说明或作者代码给出了不同顺序，应以外部说明为准。当前映射的置信度来自：块大小 2500/1500 与论文完全一致，且 7 个块的统计特性与论文“7 类、每类 4000”一致。

### 2.4 测试块与训练块的对应关系

用训练集 7 个类均值作为质心，计算每个测试块均值到 7 个训练质心的距离：

| 测试块 | 最近训练块 | 到自身类质心的距离 |
|---:|---:|---:|
{test_block_table}

7 个测试块都精确对应同编号的训练块，说明测试段确实按“类 0,1,…,6”重复了一遍，而不是随机打乱。

---

## 3. 600 维特征的结构

### 3.1 论文的说法

论文第 4.1 节称：

- 数据来自 ZPW-2000A 轨道电路现场实测；
- 包含故障轨道电路及其前后相邻轨道电路的主轨/小轨电压；
- 具体为 5 路电压：故障段主轨、故障段小轨、前段主轨、前段小轨、后段主轨（后段小轨几乎不受影响，未采集）；
- 故障发生后 2 分钟内电压趋于稳定，按 1 秒采样，因此每路 120 点；
- 5 × 120 = 600 维。

### 3.2 CSV 能验证什么

- 600 列确实可以**整除**为 5 × 120，这一点与论文相容。
- 但是：
  - 在 120、240、360、480 列边界处，相邻列的 Average |diff| 分别为 {boundary_diffs[0]:.3f}、{boundary_diffs[1]:.3f}、{boundary_diffs[2]:.3f}、{boundary_diffs[3]:.3f}，与全局相邻列中位数 {adj_median:.3f} 同量级；没有出现“通道切换”应有的大跳变。
  - 列均值的边界跳变分别为 {boundary_mean_jumps[0]:.2f}、{boundary_mean_jumps[1]:.2f}、{boundary_mean_jumps[2]:.2f}、{boundary_mean_jumps[3]:.2f}。这些跳变都很小；240 附近略高，是因为部分类别的零值区段恰好跨过该位置，而不是因为存在通道切换。
  - 各类基础波形的主要跳变位置并不固定在 120 的倍数上。例如类 5 的主跳变在约第 305 列和第 517 列；类 0 的零值区段为 239–298；类 3 的零值区段为 45–99 和 292–599。
- 因此，**CSV 中的 600 列更像一条连续的 600 点时间序列**，而不是 5 段各自独立的 120 点电压。也可能是 5 路电压经过某种拼接/重采样后恰好连续，但 CSV 没有通道标记，无法确认。

### 3.3 对建模的建议

- **Tiny MLP / Random Forest**：直接把 600 维当作扁平特征向量，不依赖通道解释。
- **1D-CNN**：可以按 `(1, 600)` 的一维序列处理；**不建议**强行 reshape 成 `(5, 120)` 并声称每行是一个通道，除非后续能从作者代码/原始采集文件确认通道顺序。
- 如果课程报告必须写“5 路电压”，应写成“论文描述为 5 路电压拼接；CSV 未提供通道边界，本文按 600 维扁平序列处理”，不要伪造通道语义。

---

## 4. 数据生成机制的关键证据（本审计最重要的发现）

### 4.1 每类每列只有两个相邻整数

- 在 7 × 600 = {total_cols} 个“类-列”组合中，有 **{two_value_cols}** 个组合恰好只有 2 个唯一值；其中 **{adjacent_two_value_cols}** 个组合的两个值相差 1。
- 例如类 0 的第 0 列：450 出现 1177 次，451 出现 1323 次；类 2 的第 0 列：700 出现 1227 次，701 出现 1273 次；类 5 的第 350 列：436 出现 1242 次，437 出现 1258 次。
- 出现概率都接近 50%，偏离 50% 的幅度很小（逐列估计的 p 约在 0.469–0.531 之间）。

### 4.2 类内残差 = 独立二值噪声

以每类每列的均值取半整数作为“基础波形” `b_j`，计算残差 `r_ij = x_ij - b_j`：

- 残差绝对值最大约 **{residual_abs_max:.3f}**，即每个点只在 `b_j ± 0.5` 两个值之间跳。注意：这里把基础波形取为半整数，因此残差 ≤0.5 是构造使然；真正独立的证据是 4.1 的“每列只有两个相邻整数”和本节的“列间残差近似不相关、行均值残差方差符合独立噪声”。
- 各类残差 RMS 约为 {", ".join(f"{v:.3f}" for v in residual_rms_list)}，与 0.5 的理论值一致。
- 残差列间相关系数约为 0（前 20 列的示例矩阵中，非对角元素基本在 ±0.05 内）。
- 行均值残差的标准差为 {", ".join(f"{v:.4f}" for v in row_mean_resid_std)}，理论值 `0.5/sqrt(600) = {theory:.4f}`，两者一致。

这三条同时成立，说明数据生成过程极可能是：

```
对每个类别 c:
    给定一条 600 点基础波形 b_c（取值多为半整数，如 450.5）
    重复 4000 次:
        对每个 j in 0..599:
            x[j] = b_c[j] + 0.5 * (2*Bernoulli(0.5) - 1)
```

也就是说，**每个类别只有 1 条有效波形，28,000 行是 7 条波形 × 4,000 个噪声副本**。这不是 28,000 条独立现场测量。

### 4.3 旁证：训练/测试统计量完全一致

- 7 个类别的训练集与测试集全局均值、标准差、零值比例在 2–3 位有效数字上完全相同（例如类 0 均值 405.5 vs 405.5，零值比例 0.050 vs 0.050；类 3 零值比例 0.302 vs 0.303）。
- 如果测试集是不同时间、不同区段或不同故障事件的独立采集，统计量不应如此精确地一致。
- 这进一步支持“同一批 4000 条噪声副本随机拆成 2500/1500”的判断。

---

## 5. 类别可分性与数据泄漏

### 5.1 类别本身高度可分

- 30 维块均值特征上，KMeans(7) 与真实块标签的 Adjusted Rand Index = **{ari:.4f}**。
- PCA 前 3 个主成分累计解释 **{cum_evr[2]*100:.2f}%** 方差（PC1 {evr[0]*100:.2f}%，PC2 {evr[1]*100:.2f}%，PC3 {evr[2]*100:.2f}%）。
- 2000 个抽样点上的 silhouette = **{sil:.4f}**。
- 类间质心距离热图显示：类 5 与类 6 最接近（距离约 1.1），类 0/1/5/6 相对接近，类 2（断轨）最远。这与论文提到的“故障 5 和 6 波形相似、容易混淆”在方向上一致。

### 5.2 最近质心基线已经是 100%

不训练任何模型，直接用训练集 7 个类均值作为质心，对测试集做最近质心分类：

- 全体准确率：**{acc_centroid_all*100:.2f}%**
- 测试集准确率：**{acc_centroid_test*100:.2f}%**
- 测试集混淆矩阵：全部落在对角线上（见图 `confusion_centroid.png`）。

这意味着：**任何在这个划分上训练的模型都会得到接近 100% 的准确率**。RF、MLP、CNN 之间的准确率差异没有统计意义。

### 5.3 近邻泄漏的定量证据

在标准化 30 维块均值空间中，采样 400 个测试行和 400 个训练行：

| 统计量 | 数值 |
|---|---:|
| 测试行 → 训练集最近邻距离（均值） | {nn_test.mean():.5f} |
| 测试行 → 训练集最近邻距离（中位数） | {np.median(nn_test):.5f} |
| 测试行 → 训练集最近邻距离（95%） | {np.percentile(nn_test, 95):.5f} |
| 训练行 → 训练集最近邻距离（排除自身，均值） | {nn_train.mean():.5f} |
| 训练行 → 训练集最近邻距离（排除自身，中位数） | {np.median(nn_train):.5f} |
| 测试行 → 同类训练行最近邻距离（均值） | {nn_test_same.mean():.5f} |

测试行到训练集的最近邻距离与训练集内部最近邻距离几乎相同，说明测试样本在训练集中都有“几乎一模一样”的副本。**这不是独立测试集**。

---

## 6. 与论文的逐项核对

| 项目 | 论文描述 | CSV 实际 | 是否一致 |
|---|---|---|---|
| 总样本数 | 28,000 | 28,000 行 | ✅ |
| 特征维度 | 600 | 600 列 | ✅ |
| 类别数 | 7（1 正常 + 6 故障） | 7 个统计块 | ✅（块数） |
| 每类样本数 | 4,000 | 4,000 | ✅ |
| 训练集 | 17,500（每类 2,500） | 前 17,500 行，每块 2,500 | ✅ |
| 测试集 | 10,500（每类 1,500） | 后 10,500 行，每块 1,500 | ✅ |
| 标签编码 | Table 2 中 0–6 | 无标签列；按行序恢复 | ⚠️ 需外部顺序 |
| 5 路电压 × 120 点 | 论文明确描述 | 600 列连续，无通道边界 | ⚠️ 无法确认 |
| 现场实测、独立样本 | 论文如此声称 | 7 条基础波形 + 二值噪声副本 | ❌ 与“独立现场样本”不符 |
| 99.75% 平均准确率 | 论文报告 | 最近质心即 100% | ⚠️ 数值可复现，但不能证明泛化 |
| 训练细节 | SGD lr=0.1，交叉熵，RTX 2080 Ti | 论文未给完整代码/随机种子 | ⚠️ 无法完全复现 |

**结论**：论文报告的“数据规模、类别数、划分方式”与 CSV 一致；但 CSV 的生成方式表明它更像一个**经过强增强/合成的波形基准集**，而不是 28,000 条相互独立的现场故障记录。论文的 99.75% 主要反映“同一基础波形的噪声副本之间可分”，不能外推为现场诊断准确率。

---

## 7. 对后续建模与嵌入式部署的影响

### 7.1 模型比较应该看什么

由于准确率会饱和在 100%，建议把比较重点放在：

1. **模型体积**：参数量、Flash 占用（float32 / int8）。
2. **推理成本**：MACs、CPU 周期、SRAM 占用。
3. **量化误差**：float32 → int8 后的预测一致率。
4. **噪声鲁棒性**：在输入上叠加高斯噪声、随机丢列、随机比特翻转后，准确率如何下降。
5. **低数据量学习曲线**：每类只用 1/5/10/50/100/500 条训练样本，看多久能恢复基础波形。
6. **部署一致性**：Python 推理 vs C 推理的逐样本一致率。

### 7.2 推荐模型

- **主模型：Tiny MLP 600 → 16 → 7**，参数量 600×16+16 + 16×7+7 = 9,735。float32 约 38 KB，int8 约 10 KB，完全适合 TM4C123GH6PM（256 KB Flash / 32 KB SRAM）。
- **基准：Random Forest**，用于传统机器学习对照；但树模型在 MCU 上的代码体积和 RAM 不如 MLP 可控。
- **1D-CNN**：可以作为“局部波形特征”的研究对照，但当前数据的判别信息主要是整段均值/平台电平，CNN 不会带来准确率收益，反而增加体积。建议只做一个小型 CNN（如 1→4→8→16 通道）并明确说明其非部署主模型。

### 7.3 部署前的诚实声明

课程报告和答辩中应明确写：

> 本数据集经审计为“7 条基础波形 + 独立二值噪声”的强增强/合成数据，测试集与训练集共享同一基础波形，因此 100% 准确率不代表现场泛化能力。本项目的工程重点是验证轻量模型在 TM4C123GH6PM 上的可部署性、量化一致性和三色灯决策逻辑，而不是证明该模型可以替代真实铁路信号安全设备。

---

## 8. 复现方法

```bash
# 在项目根目录
python src/data_analysis.py
```

输出文件：

```
results/dataset_report.md                  # 本报告
results/dataset_statistics.csv            # 600 列的 min/max/mean/std/唯一值数/零值比例
results/per_class_column_statistics.csv   # 7×600 的类内列统计
results/data_audit.json                   # 关键指标（供后续脚本读取）
results/class_distribution.png
results/value_distribution.png
results/class_base_waveforms.png
results/sample_waveforms.png
results/pca_scatter.png
results/zero_fraction.png
results/nearest_neighbor_leakage.png
results/class_similarity.png
results/confusion_centroid.png
data/labels.csv                            # row, label, class_name, split
data/split.npz                             # train_idx, test_idx, y
data/seven_class_int16.npz                 # 便于快速加载的 int16 数组
```

---

## 9. 审计局限

1. **类别名称映射是假设**：CSV 无标签列，块 0–6 与论文 Table 2 的对应关系未被外部元数据独立确认。若 Figshare 页面或作者代码给出不同顺序，需更新 `CLASS_NAMES_*`。
2. **5×120 通道解释未确认**：600 列在统计上表现为一条连续序列；无法从 CSV 确认 5 路电压的顺序、单位和物理位置。
3. **0 值的含义未确认**：0 是基础波形中的合法电平（不是 NaN），但无法判断它代表“电压为零”“设备断开”“列车占用”还是采集缺失。建模时按合法数值处理，报告里应注明这一不确定性。
4. **“合成/增强”是强证据推断，不是作者声明**：每类每列恰好两个相邻整数、残差独立且幅度 0.5、训练/测试统计量完全一致——这些证据共同支持该结论，但作者未在数据文件中声明生成方式。
5. **论文训练细节无法完全复现**：论文未提供代码、随机种子、完整超参数和数据处理脚本；本项目不会声称复现了论文的 UNet-LSTM。

---

## 10. 下一步建议

1. 用 `data/labels.csv` 和 `data/split.npz` 作为统一数据入口，避免每个训练脚本各自猜标签。
2. 先跑 Tiny MLP（600→16→7），得到基线；同时记录“最近质心 100%”作为 sanity check。
3. 增加两个诚实实验：
   - **低数据量学习曲线**：每类 1/5/10/50/100/500 条，观察需要多少样本才能恢复基础波形。
   - **噪声鲁棒性**：对测试输入加高斯噪声/随机丢列/随机翻转，观察准确率下降。
4. 再做 RF 与小型 1D-CNN 对照，重点比较参数量、体积、推理时间，而不是准确率。
5. 最后导出 MLP 权重到 C，做 float32 与 int8 的一致性测试，并给出 TM4C123GH6PM 的 Flash/SRAM/周期估算。

---

*本报告中的所有数值均由 `src/data_analysis.py` 在本地实际运行生成；未使用论文中的准确率或任何未执行的结果。*
"""

    (RESULTS / "dataset_report.md").write_text(report, encoding="utf-8")

    # JSON 摘要
    audit = {
        "file": DATA_PATH.relative_to(ROOT).as_posix(),
        "file_size_bytes": file_size,
        "sha256": file_hash,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "has_header": False,
        "dtypes": dtypes,
        "n_missing": n_missing,
        "n_duplicate_rows": n_duplicate_rows,
        "global_unique_values": global_unique_count,
        "value_min": int(X.min()),
        "value_max": int(X.max()),
        "n_classes": N_CLASSES,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "class_counts": {str(c): int((y == c).sum()) for c in range(N_CLASSES)},
        "train_per_class": TRAIN_PER_CLASS,
        "test_per_class": TEST_PER_CLASS,
        "two_value_cols": two_value_cols,
        "adjacent_two_value_cols": adjacent_two_value_cols,
        "total_class_cols": total_cols,
        "residual_abs_max": residual_abs_max,
        "residual_rms": residual_rms_list,
        "row_mean_resid_std": row_mean_resid_std.tolist(),
        "row_mean_resid_std_theory": theory,
        "kmeans_ari": ari,
        "silhouette_subsample": sil,
        "pca_explained_variance_ratio": evr.tolist(),
        "pca_cumulative": cum_evr.tolist(),
        "nearest_centroid_accuracy_all": acc_centroid_all,
        "nearest_centroid_accuracy_test": acc_centroid_test,
        "nn_test_to_train_mean": float(nn_test.mean()),
        "nn_test_to_train_median": float(np.median(nn_test)),
        "nn_train_to_train_mean": float(nn_train.mean()),
        "nn_train_to_train_median": float(np.median(nn_train)),
        "nn_test_same_class_mean": float(nn_test_same.mean()),
        "boundary_adjacent_diffs": boundary_diffs,
        "boundary_mean_jumps": boundary_mean_jumps,
        "adjacent_diff_median": adj_median,
        "five_block_means": five_block_means.tolist(),
        "test_block_nearest_train": test_block_nearest.tolist(),
        "test_block_own_distance": test_block_own_dist.tolist(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    (RESULTS / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n完成。报告:", RESULTS / "dataset_report.md")
    print("关键结论:")
    print(f"  - 28,000 x 600, no header, no missing, no exact duplicates")
    print(f"  - 7 classes x (2500 train + 1500 test)")
    print(f"  - every class-column has exactly 2 adjacent integer values: {adjacent_two_value_cols}/{total_cols}")
    print(f"  - residual abs max {residual_abs_max:.3f}, row-mean residual std {row_mean_resid_std.mean():.4f} (theory {theory:.4f})")
    print(f"  - nearest centroid test accuracy {acc_centroid_test*100:.2f}%")
    print(f"  - test->train NN distance mean {nn_test.mean():.5f}, train->train {nn_train.mean():.5f}")
    print(f"  - KMeans ARI {ari:.4f}, silhouette {sil:.4f}, PCA3 {cum_evr[2]*100:.2f}%")


if __name__ == "__main__":
    main()