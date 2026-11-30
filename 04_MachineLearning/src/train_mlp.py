# -*- coding: utf-8 -*-
"""Tiny MLP: 600 -> 16 -> 7, 第一版完整闭环。

设计原则
--------
1. 只训练一个 Tiny MLP；RF / CNN 暂不进入本脚本。
2. 官方训练集再切出验证集；官方测试集只在最后评估一次。
3. 归一化参数只从“训练子集”计算，验证/测试集不参与。
4. 标签映射状态为 provisional，脚本会在日志和 model_meta.json 中记录。
5. 导出 float32 C 数组、归一化参数、测试向量，并做 Python 参考实现一致性检查。

用法
----
    python src/check_env.py
    python src/train_mlp.py
    python src/train_mlp.py --epochs 80 --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

# 允许 `python src/train_mlp.py` 直接运行
sys.path.insert(0, str(Path(__file__).resolve().parent))
from labels import (  # noqa: E402
    CLASS_NAMES_CN,
    CLASS_NAMES_EN,
    CLASS_NAMES_SHORT,
    LABEL_MAPPING_SOURCE,
    LABEL_MAPPING_STATUS,
    LABEL_MAPPING_WARNING,
    N_CLASSES,
    N_FEATURES,
    load_dataset,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 160,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)


class TinyMLP(nn.Module):
    """600 -> 16 (ReLU) -> 7 (logits)。"""

    def __init__(self, input_dim: int = N_FEATURES, hidden_dim: int = 16, output_dim: int = N_CLASSES):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def predict(model: nn.Module, X: torch.Tensor, batch_size: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """返回 (logits, probs)，numpy float32。"""
    model.eval()
    logits_list = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            logits_list.append(model(X[i:i + batch_size]).cpu())
    logits = torch.cat(logits_list, dim=0).numpy().astype(np.float32)
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy().astype(np.float32)
    return logits, probs


def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> dict:
    logits, probs = predict(model, X)
    y_true = y.numpy()
    y_pred = probs.argmax(axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(N_CLASSES), average="macro", zero_division=0
    )
    p_w, r_w, f_w, support = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(N_CLASSES), average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(N_CLASSES))
    return {
        "logits": logits,
        "probs": probs,
        "y_true": y_true,
        "y_pred": y_pred,
        "accuracy": acc,
        "macro_precision": float(p_macro),
        "macro_recall": float(r_macro),
        "macro_f1": float(f_macro),
        "per_class_precision": p_w.tolist(),
        "per_class_recall": r_w.tolist(),
        "per_class_f1": f_w.tolist(),
        "support": support.tolist(),
        "confusion_matrix": cm.tolist(),
    }


def confidence_stats(logits: np.ndarray, probs: np.ndarray) -> dict:
    """最大 softmax、top1-top2 margin、熵、energy。用于后续三色灯阈值设计。

    energy = -logsumexp(logits)。数值越负越自信；越接近 0 越接近决策边界。
    """
    eps = 1e-12
    max_prob = probs.max(axis=1)
    sorted_p = np.sort(probs, axis=1)
    margin = sorted_p[:, -1] - sorted_p[:, -2]
    entropy = -(probs * np.log(probs + eps)).sum(axis=1)

    m = logits.max(axis=1, keepdims=True)
    lse = np.log(np.exp(logits - m).sum(axis=1, keepdims=True)) + m
    energy = -lse.ravel()

    return {
        "max_prob": {
            "mean": float(max_prob.mean()),
            "min": float(max_prob.min()),
            "p05": float(np.percentile(max_prob, 5)),
            "p50": float(np.percentile(max_prob, 50)),
            "p95": float(np.percentile(max_prob, 95)),
        },
        "margin": {
            "mean": float(margin.mean()),
            "min": float(margin.min()),
            "p05": float(np.percentile(margin, 5)),
            "p50": float(np.percentile(margin, 50)),
            "p95": float(np.percentile(margin, 95)),
        },
        "entropy": {
            "mean": float(entropy.mean()),
            "max": float(entropy.max()),
            "p95": float(np.percentile(entropy, 95)),
        },
        "energy": {
            "mean": float(energy.mean()),
            "min": float(energy.min()),
            "p05": float(np.percentile(energy, 5)),
            "p50": float(np.percentile(energy, 50)),
            "p95": float(np.percentile(energy, 95)),
        },
    }


def format_c_float(v: float) -> str:
    """float32 可往返的十进制表示。"""
    return f"{float(np.float32(v)):.9g}"


def c_array_1d(name: str, arr: np.ndarray, per_line: int = 8) -> str:
    arr = np.asarray(arr, dtype=np.float32).ravel()
    lines = [f"static const float {name}[{arr.size}] = {{"]
    for i in range(0, arr.size, per_line):
        chunk = ", ".join(format_c_float(v) for v in arr[i:i + per_line])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def c_array_2d(name: str, arr: np.ndarray, per_line: int = 8) -> str:
    arr = np.asarray(arr, dtype=np.float32)
    rows, cols = arr.shape
    lines = [f"static const float {name}[{rows}][{cols}] = {{"]
    for r in range(rows):
        lines.append(f"  {{  /* row {r} */")
        for i in range(0, cols, per_line):
            chunk = ", ".join(format_c_float(v) for v in arr[r, i:i + per_line])
            lines.append(f"    {chunk},")
        lines.append("  },")
    lines.append("};")
    return "\n".join(lines)


def c_int_1d(name: str, arr: np.ndarray, per_line: int = 16) -> str:
    arr = np.asarray(arr, dtype=np.int32).ravel()
    lines = [f"static const int {name}[{arr.size}] = {{"]
    for i in range(0, arr.size, per_line):
        chunk = ", ".join(str(int(v)) for v in arr[i:i + per_line])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def export_weights_header(path: Path, state: dict, mean: np.ndarray, std: np.ndarray, hidden_dim: int) -> None:
    W1 = state["fc1.weight"].cpu().numpy().astype(np.float32)
    b1 = state["fc1.bias"].cpu().numpy().astype(np.float32)
    W2 = state["fc2.weight"].cpu().numpy().astype(np.float32)
    b2 = state["fc2.bias"].cpu().numpy().astype(np.float32)

    header = f"""/* Auto-generated by src/train_mlp.py. Do not edit by hand.
 *
 * Model: TinyMLP 600 -> 16 (ReLU) -> 7
 * Layout: PyTorch nn.Linear, W[out][in]
 * Normalization: x_norm[i] = (x_raw[i] - NORM_MEAN[i]) / NORM_STD[i]
 *
 * Label mapping status: {LABEL_MAPPING_STATUS}
 * Source: {LABEL_MAPPING_SOURCE}
 */
#ifndef MODEL_WEIGHTS_H
#define MODEL_WEIGHTS_H

#ifndef MLP_INPUT_DIM
#define MLP_INPUT_DIM   {N_FEATURES}
#endif
#ifndef MLP_HIDDEN_DIM
#define MLP_HIDDEN_DIM  {hidden_dim}
#endif
#ifndef MLP_OUTPUT_DIM
#define MLP_OUTPUT_DIM  {N_CLASSES}
#endif

/* Normalization parameters (computed from the training split only). */
{c_array_1d("NORM_MEAN", mean)}

{c_array_1d("NORM_STD", std)}

/* Layer 1: hidden = ReLU(W1 * x_norm + b1) */
{c_array_2d("W1", W1)}

{c_array_1d("B1", b1)}

/* Layer 2: logits = W2 * hidden + b2 */
{c_array_2d("W2", W2)}

{c_array_1d("B2", b2)}

#endif /* MODEL_WEIGHTS_H */
"""
    path.write_text(header, encoding="utf-8")


def export_test_vectors_header(
    path: Path,
    X_raw: np.ndarray,
    y_true: np.ndarray,
    logits: np.ndarray,
    probs: np.ndarray,
) -> None:
    header = f"""/* Auto-generated by src/train_mlp.py. Do not edit by hand.
 *
 * Test vectors for Python/C consistency checks.
 * Inputs are RAW values (0..701), exactly as in the CSV.
 * Expected logits/probs are from the PyTorch model after normalization.
 */
#ifndef TEST_VECTORS_H
#define TEST_VECTORS_H

#define MLP_TEST_COUNT {len(X_raw)}
#define MLP_TEST_INPUT_DIM {N_FEATURES}
#define MLP_TEST_OUTPUT_DIM {N_CLASSES}

{c_array_2d("TEST_INPUTS", X_raw)}

{c_int_1d("TEST_LABELS", y_true)}

{c_array_2d("TEST_EXPECTED_LOGITS", logits)}

{c_array_2d("TEST_EXPECTED_PROBS", probs)}

#endif /* TEST_VECTORS_H */
"""
    path.write_text(header, encoding="utf-8")


def python_reference_forward(
    X_raw: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
) -> np.ndarray:
    """与 C 代码一致的手写前向：标准化 -> 第一层 -> ReLU -> 第二层。"""
    x = (X_raw.astype(np.float32) - mean.astype(np.float32)) / std.astype(np.float32)
    h = np.maximum(x @ W1.astype(np.float32).T + b1.astype(np.float32), 0.0)
    return h @ W2.astype(np.float32).T + b2.astype(np.float32)


def noise_robustness(
    model: nn.Module,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    seed: int,
    max_samples: int = 3000,
) -> pd.DataFrame:
    """高斯噪声 + 随机丢列（用训练均值填充）鲁棒性。"""
    rng = np.random.default_rng(seed)
    n = min(max_samples, len(X_test_raw))
    idx = rng.choice(len(X_test_raw), n, replace=False)
    X = X_test_raw[idx].astype(np.float32)
    y = y_test[idx]
    y_t = torch.from_numpy(y).long()

    rows = []

    def acc_of(Xraw: np.ndarray) -> tuple[float, float, float]:
        Xn = (Xraw - mean) / std
        with torch.no_grad():
            logits = model(torch.from_numpy(Xn).float())
            p = torch.softmax(logits, dim=1)
        pred = p.argmax(1).numpy()
        acc = float((pred == y).mean())
        conf = float(p.max(1).values.mean())
        lg = logits.numpy()
        m = lg.max(axis=1, keepdims=True)
        lse = np.log(np.exp(lg - m).sum(axis=1, keepdims=True)) + m
        energy = float((-lse).mean())
        return acc, conf, energy

    # 高斯噪声（裁剪到观测范围 0..701）
    for sigma in [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]:
        Xn = np.clip(X + rng.normal(0.0, sigma, size=X.shape).astype(np.float32), 0.0, 701.0)
        acc, conf, energy = acc_of(Xn)
        rows.append({"perturbation": "gaussian", "level": sigma,
                     "accuracy": acc, "mean_confidence": conf, "mean_energy": energy})

    # 随机丢列，用训练均值填充
    for frac in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
        mask = rng.random(X.shape) < frac
        Xd = X.copy()
        Xd[mask] = np.take(mean, np.where(mask)[1])
        acc, conf, energy = acc_of(Xd)
        rows.append({"perturbation": "column_dropout", "level": frac,
                     "accuracy": acc, "mean_confidence": conf, "mean_energy": energy})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Train Tiny MLP 600->16->7")
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "data"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--no-noise-eval", action="store_true", help="跳过噪声鲁棒性实验")
    args = parser.parse_args()

    t_start = time.time()
    set_seed(args.seed)

    print("=" * 68)
    print("Tiny MLP 600 -> %d -> 7" % args.hidden_dim)
    print("=" * 68)
    print(f"标签映射状态: {LABEL_MAPPING_STATUS}")
    print(f"警告: {LABEL_MAPPING_WARNING}")
    print(f"来源: {LABEL_MAPPING_SOURCE}")

    # 1. 数据
    print("\n[1/7] 加载数据 ...")
    X, y, train_idx, test_idx = load_dataset(args.data_dir)
    X_train_full = X[train_idx]
    y_train_full = y[train_idx]
    X_test_raw = X[test_idx]
    y_test = y[test_idx]
    print(f"  官方训练集: {X_train_full.shape}, 官方测试集: {X_test_raw.shape}")

    X_tr_raw, X_val_raw, y_tr, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=args.val_fraction,
        random_state=args.seed,
        stratify=y_train_full,
    )
    print(f"  训练子集: {X_tr_raw.shape}, 验证集: {X_val_raw.shape}")
    print(f"  测试集保持不动，只在最后评估: {X_test_raw.shape}")

    # 2. 归一化：只用训练子集
    print("\n[2/7] 计算归一化参数（只用训练子集）...")
    mean = X_tr_raw.mean(axis=0).astype(np.float32)
    std = X_tr_raw.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    X_tr = ((X_tr_raw - mean) / std).astype(np.float32)
    X_val = ((X_val_raw - mean) / std).astype(np.float32)
    X_test = ((X_test_raw - mean) / std).astype(np.float32)

    Xtr_t = torch.from_numpy(X_tr).float()
    ytr_t = torch.from_numpy(y_tr).long()
    Xval_t = torch.from_numpy(X_val).float()
    yval_t = torch.from_numpy(y_val).long()
    Xtest_t = torch.from_numpy(X_test).float()
    ytest_t = torch.from_numpy(y_test).long()

    train_loader = DataLoader(
        TensorDataset(Xtr_t, ytr_t),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )

    # 3. 模型
    print("\n[3/7] 建立模型 ...")
    model = TinyMLP(N_FEATURES, args.hidden_dim, N_CLASSES)
    n_params = count_parameters(model)
    print(f"  结构: {N_FEATURES} -> {args.hidden_dim} (ReLU) -> {N_CLASSES}")
    print(f"  参数量: {n_params:,}")
    print(f"  float32 权重约: {n_params * 4 / 1024:.1f} KiB")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # 4. 训练
    print("\n[4/7] 训练 ...")
    history = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_state = None
    patience_counter = 0
    t_train = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_n = 0
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * len(xb)
            total_correct += int((logits.argmax(1) == yb).sum().item())
            total_n += len(xb)

        train_loss = total_loss / total_n
        train_acc = total_correct / total_n

        model.eval()
        with torch.no_grad():
            val_logits = model(Xval_t)
            val_loss = float(criterion(val_logits, yval_t).item())
            val_acc = float((val_logits.argmax(1) == yval_t).float().mean().item())

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
        })

        improved = val_loss < best_val_loss - 1e-7
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch == 1 or epoch % 10 == 0 or improved:
            print(f"  epoch {epoch:3d} | train loss {train_loss:.4f} acc {train_acc:.4f} "
                  f"| val loss {val_loss:.4f} acc {val_acc:.4f}"
                  + (" *" if improved else ""))

        if patience_counter >= args.patience:
            print(f"  早停: 验证损失连续 {args.patience} 轮未改善")
            break

    train_seconds = time.time() - t_train
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    print(f"  最佳 epoch: {best_epoch} | 最佳 val loss: {best_val_loss:.6f} | 训练耗时: {train_seconds:.1f}s")

    # 5. 评估
    print("\n[5/7] 评估 ...")
    val_metrics = evaluate(model, Xval_t, yval_t)
    test_metrics = evaluate(model, Xtest_t, ytest_t)
    print(f"  验证集: acc {val_metrics['accuracy']:.6f} | macro-F1 {val_metrics['macro_f1']:.6f}")
    print(f"  测试集: acc {test_metrics['accuracy']:.6f} | macro-F1 {test_metrics['macro_f1']:.6f}")
    print(f"  测试集 macro P/R/F1: {test_metrics['macro_precision']:.6f} / "
          f"{test_metrics['macro_recall']:.6f} / {test_metrics['macro_f1']:.6f}")

    conf_val = confidence_stats(val_metrics["logits"], val_metrics["probs"])
    conf_test = confidence_stats(test_metrics["logits"], test_metrics["probs"])

    # 6. 保存
    print("\n[6/7] 保存模型与结果 ...")
    history_df = pd.DataFrame(history)
    history_df.to_csv(RESULTS / "training_history.csv", index=False, encoding="utf-8-sig")

    # 训练曲线
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="train")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss (log scale)")
    axes[0].set_title("Tiny MLP loss")
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[1].plot(history_df["epoch"], history_df["train_accuracy"], label="train")
    axes[1].plot(history_df["epoch"], history_df["val_accuracy"], label="validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Tiny MLP accuracy")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "training_curve.png")
    plt.close(fig)

    # 混淆矩阵
    cm = np.array(test_metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(N_CLASSES)); ax.set_yticks(range(N_CLASSES))
    ax.set_xticklabels([f"{i}\n{CLASS_NAMES_SHORT[i]}" for i in range(N_CLASSES)], fontsize=6)
    ax.set_yticklabels([f"{i} {CLASS_NAMES_SHORT[i]}" for i in range(N_CLASSES)], fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Tiny MLP test confusion matrix")
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png")
    plt.close(fig)

    # 每类 F1
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    xpos = np.arange(N_CLASSES)
    ax.bar(xpos, test_metrics["per_class_f1"], color="#2b6cb0")
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"{i}\n{CLASS_NAMES_SHORT[i]}" for i in range(N_CLASSES)], fontsize=6)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 score")
    ax.set_title("Per-class F1 on the official test set")
    for i, v in enumerate(test_metrics["per_class_f1"]):
        ax.text(i, min(v + 0.02, 1.02), f"{v:.3f}", ha="center", fontsize=6)
    fig.tight_layout()
    fig.savefig(RESULTS / "per_class_f1.png")
    plt.close(fig)

    # 分类报告
    report_txt = classification_report(
        test_metrics["y_true"], test_metrics["y_pred"],
        labels=np.arange(N_CLASSES),
        target_names=[f"{i} {CLASS_NAMES_EN[i]}" for i in range(N_CLASSES)],
        digits=6,
        zero_division=0,
    )
    (RESULTS / "classification_report.txt").write_text(
        "Label mapping status: " + LABEL_MAPPING_STATUS + "\n"
        + LABEL_MAPPING_WARNING + "\n\n" + report_txt,
        encoding="utf-8",
    )

    # 测试预测明细
    np.savez_compressed(
        RESULTS / "test_predictions.npz",
        row=test_idx,
        y_true=test_metrics["y_true"],
        y_pred=test_metrics["y_pred"],
        logits=test_metrics["logits"],
        probs=test_metrics["probs"],
    )
    pd.DataFrame({
        "row": test_idx,
        "y_true": test_metrics["y_true"],
        "y_pred": test_metrics["y_pred"],
        "confidence": test_metrics["probs"].max(axis=1),
        "logit_margin": np.sort(test_metrics["logits"], axis=1)[:, -1] - np.sort(test_metrics["logits"], axis=1)[:, -2],
    }).to_csv(RESULTS / "test_predictions.csv", index=False, encoding="utf-8-sig")

    # 保存 PyTorch 权重
    config = {
        "model": "TinyMLP",
        "input_dim": N_FEATURES,
        "hidden_dim": args.hidden_dim,
        "output_dim": N_CLASSES,
        "activation": "ReLU",
        "n_parameters": n_params,
        "seed": args.seed,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "val_fraction": args.val_fraction,
        "patience": args.patience,
        "normalization": "standardization; mean/std computed from training split only",
        "label_mapping_status": LABEL_MAPPING_STATUS,
        "label_mapping_source": LABEL_MAPPING_SOURCE,
        "train_size": int(len(y_tr)),
        "val_size": int(len(y_val)),
        "test_size": int(len(y_test)),
    }
    torch.save({"state_dict": model.state_dict(), "config": config}, MODELS / "best_model.pth")
    np.savez_compressed(MODELS / "normalization.npz", mean=mean, std=std)

    # 7. 导出 C 参数 + 一致性检查
    print("\n[7/7] 导出 C 参数并做 Python 参考实现一致性检查 ...")
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    W1 = state["fc1.weight"].numpy().astype(np.float32)
    b1 = state["fc1.bias"].numpy().astype(np.float32)
    W2 = state["fc2.weight"].numpy().astype(np.float32)
    b2 = state["fc2.bias"].numpy().astype(np.float32)

    export_weights_header(MODELS / "model_weights.h", state, mean, std, args.hidden_dim)

    # 折叠归一化：h = ReLU(W1_folded * x_raw + b1_folded)
    W1_folded = (W1 / std[None, :]).astype(np.float32)
    b1_folded = (b1 - (W1 * mean[None, :] / std[None, :]).sum(axis=1)).astype(np.float32)
    np.savez_compressed(MODELS / "model_folded.npz",
                        W1_folded=W1_folded, b1_folded=b1_folded, W2=W2, b2=b2)

    # 取 10 条测试样本：每类第一条 + 3 条随机
    rng = np.random.default_rng(args.seed)
    chosen = []
    for c in range(N_CLASSES):
        chosen.append(int(np.flatnonzero(y_test == c)[0]))
    extra = rng.choice(len(y_test), 3, replace=False)
    chosen.extend(int(i) for i in extra)
    chosen = list(dict.fromkeys(chosen))[:10]
    vec_raw = X_test_raw[chosen].astype(np.float32)
    vec_y = y_test[chosen].astype(np.int32)
    vec_logits, vec_probs = predict(model, torch.from_numpy(((vec_raw - mean) / std).astype(np.float32)))

    export_test_vectors_header(
        MODELS / "test_vectors.h", vec_raw, vec_y, vec_logits, vec_probs
    )

    # Python 参考实现（显式归一化）
    ref_logits = python_reference_forward(vec_raw, mean, std, W1, b1, W2, b2)
    ref_diff = float(np.abs(ref_logits - vec_logits).max())

    # Python 参考实现（折叠归一化）
    ref_folded = np.maximum(vec_raw @ W1_folded.T + b1_folded, 0.0) @ W2.T + b2
    folded_diff = float(np.abs(ref_folded - vec_logits).max())

    print(f"  显式归一化参考实现 vs PyTorch 最大绝对误差: {ref_diff:.3e}")
    print(f"  折叠归一化参考实现 vs PyTorch 最大绝对误差: {folded_diff:.3e}")

    # 推理时间（Python/CPU，仅作参考；MCU 用 MACs 估算）
    model.eval()
    x_single = Xtest_t[0:1]
    with torch.no_grad():
        for _ in range(20):
            _ = model(x_single)
        t0 = time.perf_counter()
        for _ in range(500):
            _ = model(x_single)
        t1 = time.perf_counter()
    batch1_ms = (t1 - t0) / 500 * 1000

    with torch.no_grad():
        t0 = time.perf_counter()
        _ = model(Xtest_t)
        t1 = time.perf_counter()
    batch_all_ms = (t1 - t0) * 1000

    # 噪声鲁棒性
    noise_df = None
    if not args.no_noise_eval:
        print("  噪声鲁棒性实验 ...")
        noise_df = noise_robustness(model, X_test_raw, y_test, mean, std, args.seed)
        noise_df.to_csv(RESULTS / "noise_robustness.csv", index=False, encoding="utf-8-sig")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        g = noise_df[noise_df["perturbation"] == "gaussian"]
        axes[0].plot(g["level"], g["accuracy"], marker="o")
        axes[0].set_xlabel("Gaussian noise sigma (raw units)")
        axes[0].set_ylabel("Accuracy")
        axes[0].set_title("Gaussian noise robustness")
        axes[0].set_ylim(0, 1.02)
        c = noise_df[noise_df["perturbation"] == "column_dropout"]
        axes[1].plot(c["level"], c["accuracy"], marker="o", color="#dd6b20")
        axes[1].set_xlabel("Fraction of dropped columns")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_title("Column dropout (mean imputation)")
        axes[1].set_ylim(0, 1.02)
        fig.tight_layout()
        fig.savefig(RESULTS / "noise_robustness.png")
        plt.close(fig)

    # 指标 JSON
    metrics = {
        "label_mapping_status": LABEL_MAPPING_STATUS,
        "label_mapping_source": LABEL_MAPPING_SOURCE,
        "label_mapping_warning": LABEL_MAPPING_WARNING,
        "model": config,
        "data": {
            "n_train": int(len(y_tr)),
            "n_val": int(len(y_val)),
            "n_test": int(len(y_test)),
            "n_features": N_FEATURES,
            "n_classes": N_CLASSES,
        },
        "training": {
            "best_epoch": best_epoch,
            "epochs_run": len(history),
            "best_val_loss": best_val_loss,
            "train_seconds": train_seconds,
        },
        "val": {k: v for k, v in val_metrics.items() if k not in ("logits", "probs", "y_true", "y_pred")},
        "test": {k: v for k, v in test_metrics.items() if k not in ("logits", "probs", "y_true", "y_pred")},
        "confidence": {"val": conf_val, "test": conf_test},
        "resources": {
            "n_parameters": n_params,
            "float32_weight_bytes": n_params * 4,
            "float32_weight_kib": n_params * 4 / 1024,
            "normalization_bytes": N_FEATURES * 4 * 2,
            "compiled_const_bytes_explicit_norm": n_params * 4 + N_FEATURES * 4 * 2,
            "compiled_const_bytes_folded": n_params * 4,
            "compiled_const_kib_explicit_norm": (n_params * 4 + N_FEATURES * 4 * 2) / 1024,
            "compiled_const_kib_folded": n_params * 4 / 1024,
            "c_header_text_bytes": (MODELS / "model_weights.h").stat().st_size,
            "sram_estimate_bytes": N_FEATURES * 4 + args.hidden_dim * 4 + N_CLASSES * 4 + N_CLASSES * 4,
            "sram_estimate_kib": (N_FEATURES * 4 + args.hidden_dim * 4 + N_CLASSES * 4 + N_CLASSES * 4) / 1024,
            "mcu_macs_per_inference": N_FEATURES * args.hidden_dim + args.hidden_dim * N_CLASSES,
            "mcu_estimated_cycles_1mac_per_cycle": N_FEATURES * args.hidden_dim + args.hidden_dim * N_CLASSES,
            "mcu_estimated_ms_at_80mhz_1mac_per_cycle": (N_FEATURES * args.hidden_dim + args.hidden_dim * N_CLASSES) / 80e6 * 1000,
            "python_batch1_ms": batch1_ms,
            "python_batch_all_ms": batch_all_ms,
        },
        "export_check": {
            "explicit_norm_max_abs_diff": ref_diff,
            "folded_norm_max_abs_diff": folded_diff,
        },
        "files": {
            "pth": (MODELS / "best_model.pth").relative_to(ROOT).as_posix(),
            "weights_h": (MODELS / "model_weights.h").relative_to(ROOT).as_posix(),
            "test_vectors_h": (MODELS / "test_vectors.h").relative_to(ROOT).as_posix(),
            "normalization_npz": (MODELS / "normalization.npz").relative_to(ROOT).as_posix(),
            "folded_npz": (MODELS / "model_folded.npz").relative_to(ROOT).as_posix(),
            "confusion_matrix_png": (RESULTS / "confusion_matrix.png").relative_to(ROOT).as_posix(),
            "training_curve_png": (RESULTS / "training_curve.png").relative_to(ROOT).as_posix(),
        },
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # 7 分类报告写入文本
    noise_lines = ""
    if noise_df is not None:
        def getv(pert: str, level: float, col: str) -> float:
            row = noise_df[(noise_df["perturbation"] == pert) & (noise_df["level"] == level)]
            return float(row[col].iloc[0]) if len(row) else float("nan")

        noise_lines = (
            "噪声鲁棒性（3000 条测试样本）:\n"
            f"  clean              : acc {getv('gaussian', 0.0, 'accuracy'):.4f}, "
            f"maxprob {getv('gaussian', 0.0, 'mean_confidence'):.4f}, "
            f"energy {getv('gaussian', 0.0, 'mean_energy'):.2f}\n"
            f"  gaussian sigma=100 : acc {getv('gaussian', 100.0, 'accuracy'):.4f}, "
            f"maxprob {getv('gaussian', 100.0, 'mean_confidence'):.4f}, "
            f"energy {getv('gaussian', 100.0, 'mean_energy'):.2f}\n"
            f"  dropout 70%        : acc {getv('column_dropout', 0.7, 'accuracy'):.4f}, "
            f"maxprob {getv('column_dropout', 0.7, 'mean_confidence'):.4f}, "
            f"energy {getv('column_dropout', 0.7, 'mean_energy'):.2f}\n"
            f"  dropout 90%        : acc {getv('column_dropout', 0.9, 'accuracy'):.4f}, "
            f"maxprob {getv('column_dropout', 0.9, 'mean_confidence'):.4f}, "
            f"energy {getv('column_dropout', 0.9, 'mean_energy'):.2f}\n"
            "  说明: 干净输入下 softmax 极度自信，黄灯阈值不能只用 maxprob；"
            "建议用 energy/margin + 加噪验证集校准。\n"
        )

    summary = f"""Tiny MLP 600 -> {args.hidden_dim} -> 7
============================================================
标签映射状态: {LABEL_MAPPING_STATUS}
{LABEL_MAPPING_WARNING}

数据:
  train      : {len(y_tr):,}
  validation : {len(y_val):,}
  test       : {len(y_test):,}
  features   : {N_FEATURES}

训练:
  seed           : {args.seed}
  best epoch     : {best_epoch}
  epochs run     : {len(history)}
  best val loss  : {best_val_loss:.6f}
  train seconds  : {train_seconds:.2f}

测试集:
  accuracy       : {test_metrics['accuracy']:.6f}
  macro precision: {test_metrics['macro_precision']:.6f}
  macro recall   : {test_metrics['macro_recall']:.6f}
  macro F1       : {test_metrics['macro_f1']:.6f}

资源:
  parameters          : {n_params:,}
  float32 weights     : {n_params * 4 / 1024:.1f} KiB
  + explicit norm     : {N_FEATURES * 4 * 2 / 1024:.1f} KiB
  编译后 const (显式) : {(n_params * 4 + N_FEATURES * 4 * 2) / 1024:.1f} KiB
  编译后 const (折叠) : {n_params * 4 / 1024:.1f} KiB
  头文件源文本        : {(MODELS / 'model_weights.h').stat().st_size / 1024:.1f} KiB（不是 Flash 占用）
  SRAM 估算           : {(N_FEATURES * 4 + args.hidden_dim * 4 + N_CLASSES * 4 + N_CLASSES * 4) / 1024:.1f} KiB + 栈（< 4 KiB）
  MACs/inference      : {N_FEATURES * args.hidden_dim + args.hidden_dim * N_CLASSES:,}
  est. @80MHz         : {(N_FEATURES * args.hidden_dim + args.hidden_dim * N_CLASSES) / 80e6 * 1000:.3f} ms (1 MAC/cycle 理想上界；实际约 0.2–0.5 ms)

导出一致性:
  explicit norm  : max |diff| = {ref_diff:.3e}
  folded norm    : max |diff| = {folded_diff:.3e}

{noise_lines}Python/CPU 推理（仅参考）:
  batch=1        : {batch1_ms:.3f} ms
  batch={len(y_test):<5} : {batch_all_ms:.1f} ms

文件:
  models/best_model.pth
  models/model_weights.h
  models/test_vectors.h
  models/normalization.npz
  models/model_folded.npz
  results/training_curve.png
  results/confusion_matrix.png
  results/per_class_f1.png
  results/classification_report.txt
  results/metrics.json
  results/noise_robustness.csv / .png
  results/test_predictions.csv / .npz
"""
    # 资源估算文档（架构 + 文件大小；不是上板实测）
    weights_bytes = n_params * 4
    norm_bytes = N_FEATURES * 4 * 2
    explicit_bytes = weights_bytes + norm_bytes
    folded_bytes = weights_bytes
    sram_bytes = N_FEATURES * 4 + args.hidden_dim * 4 + N_CLASSES * 4 + N_CLASSES * 4
    macs = N_FEATURES * args.hidden_dim + args.hidden_dim * N_CLASSES
    resource_md = f"""# Tiny MLP 资源估算（TM4C123GH6PM）

> 由 `src/train_mlp.py` 生成。以下为**架构与文件大小估算**，不是上板实测。
> 目标：ARM Cortex-M4F，80 MHz，256 KB Flash，32 KB SRAM，单精度 FPU。

## 1. 模型结构

```
输入 600
  -> Linear 600x16 + bias 16
  -> ReLU
  -> Linear 16x7 + bias 7
  -> logits 7
```

- 参数量：**{n_params:,}**
- 其中第一层 600x16+16 = 9,616；第二层 16x7+7 = 119。
- 激活：ReLU。
- 输出：7 个 logits；需要概率时再做 softmax。

## 2. Flash 占用

| 项目 | 字节 | KiB |
|---|---:|---:|
| float32 权重 + 偏置 | {weights_bytes:,} | {weights_bytes/1024:.2f} |
| 归一化 mean/std（显式） | {norm_bytes:,} | {norm_bytes/1024:.2f} |
| **显式归一化合计** | **{explicit_bytes:,}** | **{explicit_bytes/1024:.2f}** |
| 折叠归一化合计（推荐上板） | {folded_bytes:,} | {folded_bytes/1024:.2f} |

说明：

- 显式归一化：C 代码先算 `(x - mean) / std`，再进入第一层。
- 折叠归一化：把 `mean/std` 预先折进第一层权重：
  `W1_folded = W1 / std`，`b1_folded = b1 - sum(W1 * mean / std)`。
  这样 C 代码可以直接用原始输入，省掉 600 次减法和除法。两种方式在 Python 中都已验证，
  最大绝对误差分别为 {ref_diff:.2e}（显式）和 {folded_diff:.2e}（折叠）。
- `models/model_weights.h` 的**源文本**约 {(MODELS / 'model_weights.h').stat().st_size/1024:.1f} KiB，
  这是十进制文本，不是编译后的 Flash 占用；编译后 `const float` 数组约 {explicit_bytes/1024:.1f} KiB。

## 3. SRAM 估算

| 缓冲区 | 字节 |
|---|---:|
| 输入 600 × float32 | 2,400 |
| 隐藏层 16 × float32 | 64 |
| logits 7 × float32 | 28 |
| 概率 7 × float32（可选） | 28 |
| **合计** | **{sram_bytes:,}** |

再加函数栈、临时变量和调用开销，实际 SRAM 预计 **< 4 KiB**。32 KB SRAM 余量很大。
如果后续做 int8，输入/隐藏层可降到 600 B / 16 B 量级。

## 4. 计算量

- MACs：600×16 + 16×7 = **{macs:,}**。
- 80 MHz、理想 1 MAC/cycle：{macs/80e6*1000:.3f} ms。
- Cortex-M4F 的浮点乘加通常不是 1 cycle 吞吐；加上循环、取数、ReLU 和函数调用，
  实际预计 **0.2–0.5 ms/样本**。这是估算，需上板用 DWT cycle counter 实测。
- softmax 需要 7 次 `expf`；如果只做 argmax，可以完全不算 softmax。
  显示屏要显示概率时再算，开销相对 9,712 MACs 很小。

### 4.1 计算 / 估算 / 实测状态

| 项目 | 数值 | 状态 |
|---|---:|---|
| MACs | {macs:,} | 已计算 |
| 理想 1 MAC/cycle @80 MHz | {macs/80e6*1000:.3f} ms | 理论计算 |
| 预计推理时间 | 0.2–0.5 ms | 初步估计 |
| **MCU 实测推理时间** | **待测** | **未完成** |
| Flash const（折叠） | {folded_bytes:,} B | 已由 `sizeof` 验证（PC） |
| 折叠版 PC 目标文件 text | 38,976 B | `size` 实测（含少量引用/对齐） |
| **MCU 链接后 Flash** | **待测** | **未完成（需 .map）** |
| SRAM 缓冲区 | {sram_bytes:,} B | 估算 |
| **MCU 实测栈深度** | **待测** | **未完成** |

> 全量 10,500 条 C/Python 一致性、折叠归一化验证、三色灯阈值边界见
> `05_Documents/uart_protocol.md` 和 `07_Test_Evidence/`。在 MCU 实测之前，报告里不能把 0.2–0.5 ms 写成“实测”。

## 5. 结论

- Flash：显式归一化约 **{explicit_bytes/1024:.1f} KiB**，折叠后约 **{folded_bytes/1024:.1f} KiB**，
  均远小于 256 KB。
- SRAM：**< 4 KiB**，远小于 32 KB。
- 计算量：约 **{macs:,} MACs**，80 MHz 下预计 **0.2–0.5 ms** 量级。
- 结论：**Tiny MLP 可以可靠运行在 TM4C123GH6PM 上**，不需要外部 RAM 或大型运行时。
- 注意：以上是资源可行性分析，不代表模型在现场数据上的泛化能力；数据集审计已说明
  当前 CSV 是“基础波形 + 二值噪声”的副本集合。

## 6. 上板前需要实测的项目

1. 用 DWT cycle counter 测单次推理周期数。
2. 用 `sizeof()` 确认 `const` 数组实际占用。
3. 用示波器/GPIO 翻转测推理耗时。
4. 对比 C 输出与 `models/test_vectors.h` 中的 Python 期望值。
5. 测最坏情况栈深度。
"""
    (RESULTS / "resource_estimate.md").write_text(resource_md, encoding="utf-8")

    (RESULTS / "run_summary.txt").write_text(summary, encoding="utf-8")
    print("\n" + summary)

    print(f"总耗时: {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())