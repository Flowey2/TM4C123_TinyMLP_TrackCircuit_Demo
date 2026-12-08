# -*- coding: utf-8 -*-
"""从真实记录生成 14 类图表（不生成任何模拟数据）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
AUDIT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import ORIGINAL_SRC, ensure_dir, now_iso, write_json  # noqa: E402

if str(ORIGINAL_SRC) not in sys.path:
    sys.path.insert(0, str(ORIGINAL_SRC))

from labels import CLASS_NAMES_SHORT  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 160,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
})


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def _last_epoch_group(exp_dir: Path):
    master_path = exp_dir / "training_trace.h5"
    index_path = exp_dir / "trace_index.json"
    handle = None
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            idx = json.load(f)
        vols = sorted((exp_dir / "trace").glob("epoch_*.h5"))
        if vols:
            handle = h5py.File(vols[-1], "r")
            keys = [k for k in handle.keys() if k.startswith("epoch_")]
            if keys:
                return handle, handle[keys[0]], vols[-1].name
    handle = h5py.File(master_path, "r")
    keys = sorted([k for k in handle.keys() if k.startswith("epoch_")])
    if not keys:
        handle.close()
        return None, None, None
    return handle, handle[keys[-1]], master_path.name


def _checkpoint_norms(exp_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted((exp_dir / "checkpoints").glob("epoch_*.npz")):
        try:
            with np.load(p) as z:
                row = {"epoch": int(p.stem.split("_")[1])}
                for name in ("W1", "b1", "W2", "b2"):
                    arr = z[f"model_{name}"].astype(np.float64)
                    row[f"norm_{name}"] = float(np.sqrt(np.sum(arr * arr)))
                rows.append(row)
        except Exception:
            continue
    return pd.DataFrame(rows)


def _save(fig, path: Path, index: list, name: str, desc: str, source: str) -> None:
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    index.append({"file": path.name, "description": desc, "source": source})


def run(exp_dir: str | Path, *, logger=None) -> dict:
    exp_dir = Path(exp_dir)
    log = logger.info if logger else print
    fig_dir = ensure_dir(exp_dir / "figures")
    history = _read_csv(exp_dir / "training_history.csv")
    batch = _read_csv(exp_dir / "batch_metrics.csv")
    metrics_path = exp_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    index: list[dict] = []

    # 1. Loss
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.plot(history["epoch"], history["train_loss"], label="train")
    ax.plot(history["epoch"], history["val_loss"], label="validation")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss (log scale)")
    ax.set_title("Loss vs epoch (real training record)")
    ax.legend()
    _save(fig, fig_dir / "01_loss_curve.png", index, "01_loss_curve.png",
          "每个 epoch 的训练/验证交叉熵", "training_history.csv (直接采集)")

    # 2. Accuracy
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.plot(history["epoch"], history["train_accuracy"], label="train")
    ax.plot(history["epoch"], history["val_accuracy"], label="validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.02)
    ax.set_title("Accuracy vs epoch (real training record)")
    ax.legend()
    _save(fig, fig_dir / "02_accuracy_curve.png", index, "02_accuracy_curve.png",
          "每个 epoch 的训练/验证准确率", "training_history.csv (直接采集)")

    # 3. Batch loss
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    x = np.arange(len(batch))
    ax.scatter(x, batch["mean_loss"], s=1.5, alpha=0.25, label="batch loss")
    epoch_mean = batch.groupby("epoch")["mean_loss"].mean()
    ax.plot(np.arange(len(batch)).reshape(len(batch)), batch["mean_loss"], lw=0)
    # epoch 均值叠加在 epoch 中点上
    centers = batch.groupby("epoch").apply(lambda d: d.index.to_numpy().mean(),
                                           include_groups=False)
    ax.plot(centers.to_numpy(), epoch_mean.to_numpy(), color="#dd6b20", lw=1.2,
            label="epoch mean")
    ax.set_yscale("log")
    ax.set_xlabel("Global batch index (all epochs)")
    ax.set_ylabel("Batch mean loss (log)")
    ax.set_title("Every recorded batch loss")
    ax.legend(markerscale=4)
    _save(fig, fig_dir / "03_batch_loss.png", index, "03_batch_loss.png",
          "所有 batch 的平均 loss", "batch_metrics.csv (直接采集)")

    # 4. LR
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.step(history["epoch"], history["lr"], where="post")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate")
    ax.set_title("Learning rate actually used")
    _save(fig, fig_dir / "04_learning_rate.png", index, "04_learning_rate.png",
          "实际学习率（本实验为常数 1e-3）", "training_history.csv (直接采集)")

    # 5. Gradient norm
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    ax.scatter(x, batch["grad_norm_global"], s=1.5, alpha=0.25, label="batch global grad norm")
    ax.plot(centers.to_numpy(), history["grad_norm_global"].to_numpy(),
            color="#2f855a", lw=1.2, label="epoch RMS (recorded)")
    ax.set_yscale("log")
    ax.set_xlabel("Global batch index")
    ax.set_ylabel("Gradient L2 norm (log)")
    ax.set_title("Gradient norm over training")
    ax.legend(markerscale=4)
    _save(fig, fig_dir / "05_gradient_norm.png", index, "05_gradient_norm.png",
          "梯度全局范数", "batch_metrics.csv + training_history.csv (直接采集)")

    # 6. Weight norms
    ck = _checkpoint_norms(exp_dir)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.5))
    if len(ck):
        axes[0].plot(ck["epoch"], ck["norm_W1"], label="W1 (600x16)")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("L2 norm")
        axes[0].set_title("First-layer weight norm")
        axes[0].legend()
        for name in ("W2", "b1", "b2"):
            axes[1].plot(ck["epoch"], ck[f"norm_{name}"], label=name)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("L2 norm")
        axes[1].set_title("Other parameter norms")
        axes[1].legend()
    _save(fig, fig_dir / "06_weight_norm.png", index, "06_weight_norm.png",
          "每个 epoch 检查点中的参数范数", "checkpoints/epoch_*.npz (直接采集)")

    # 7. Update magnitude
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    ax.scatter(x, batch["update_norm_global"], s=1.5, alpha=0.25, label="batch parameter-update norm")
    ax.plot(centers.to_numpy(), history["update_norm_global"].to_numpy(),
            color="#805ad5", lw=1.2, label="epoch norm (recorded)")
    ax.set_yscale("log")
    ax.set_xlabel("Global batch index")
    ax.set_ylabel("||theta_after - theta_before|| (log)")
    ax.set_title("Parameter update magnitude per batch")
    ax.legend(markerscale=4)
    _save(fig, fig_dir / "07_update_magnitude.png", index, "07_update_magnitude.png",
          "每个 batch 的参数更新幅度", "batch_metrics.csv (直接采集)")

    # 读取最后一个 epoch 的张量
    handle, eg, vol_name = None, None, None
    grad_vals, h1_vals = np.zeros(0), np.zeros(0)
    try:
        handle, eg, vol_name = _last_epoch_group(exp_dir)
        if eg is not None:
            gparts, hparts = [], []
            for bname in sorted(k for k in eg.keys() if k.startswith("batch_")):
                g = eg[bname]["backward/dW1"][:].astype(np.float32).ravel()
                if g.size:
                    gparts.append(g[::max(1, g.size // 4000)])
                h = eg[bname]["forward/H1"][:].astype(np.float32).ravel()
                if h.size:
                    hparts.append(h)
            if gparts:
                grad_vals = np.concatenate(gparts)
            if hparts:
                h1_vals = np.concatenate(hparts)
    except Exception as exc:
        log("读取最后一个 epoch 张量失败: %s", exc)

    # 8. Gradient histogram
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.5))
    if grad_vals.size:
        axes[0].hist(grad_vals, bins=80, color="#2b6cb0")
        axes[0].set_yscale("log")
        axes[0].set_xlabel("dL/dW1 value")
        axes[0].set_ylabel("Count (log)")
        axes[0].set_title("Gradient distribution (last epoch, sampled)")
        axes[1].hist(np.abs(grad_vals), bins=80, color="#2c7a7b")
        axes[1].set_yscale("log")
        axes[1].set_xlabel("|dL/dW1|")
        axes[1].set_title("Absolute gradient distribution")
    _save(fig, fig_dir / "08_gradient_histogram.png", index, "08_gradient_histogram.png",
          "最后一个 epoch 的 W1 梯度分布", f"{vol_name} (直接采集，抽样显示)")

    # 9. Weight histogram
    wpath = exp_dir / "final_model" / "best_model_weights.npz"
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.5))
    if wpath.exists():
        with np.load(wpath) as z:
            W1 = z["fc1.weight"].ravel()
            W2 = z["fc2.weight"].ravel()
        axes[0].hist(W1, bins=80, color="#2b6cb0")
        axes[0].set_yscale("log")
        axes[0].set_title(f"W1 distribution (n={W1.size})")
        axes[0].set_xlabel("weight value")
        axes[1].hist(W2, bins=40, color="#9b2c2c")
        axes[1].set_title(f"W2 distribution (n={W2.size})")
        axes[1].set_xlabel("weight value")
    _save(fig, fig_dir / "09_weight_histogram.png", index, "09_weight_histogram.png",
          "最佳模型权重分布", "final_model/best_model_weights.npz (直接保存)")

    # 10. Activation distribution
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.5))
    if h1_vals.size:
        axes[0].hist(h1_vals, bins=80, color="#6b46c1")
        axes[0].set_yscale("log")
        axes[0].set_xlabel("H1 activation")
        axes[0].set_ylabel("Count (log)")
        axes[0].set_title("Hidden activation distribution (last epoch)")
        nonzero = h1_vals[h1_vals > 0]
        axes[1].hist(nonzero, bins=80, color="#b7791f")
        axes[1].set_yscale("log")
        axes[1].set_xlabel("H1 > 0")
        axes[1].set_title(f"Active ReLU values ({nonzero.size}/{h1_vals.size})")
    _save(fig, fig_dir / "10_activation_distribution.png", index,
          "10_activation_distribution.png", "隐藏层 ReLU 激活分布",
          f"{vol_name} (直接采集)")

    # 11. Logits distribution
    pred_path = exp_dir / "final_model" / "test_predictions.npz"
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    if pred_path.exists():
        with np.load(pred_path) as z:
            logits = z["logits"].astype(np.float64)
            y_true = z["y_true"]
        maxlog = logits.max(axis=1)
        data = [maxlog[y_true == c] for c in range(len(CLASS_NAMES_SHORT))]
        try:
            axes[0].boxplot(data, tick_labels=[f"{i}\n{CLASS_NAMES_SHORT[i][:8]}" for i in range(len(data))])
        except TypeError:
            axes[0].boxplot(data, labels=[f"{i}\n{CLASS_NAMES_SHORT[i][:8]}" for i in range(len(data))])
        axes[0].set_ylabel("max logit")
        axes[0].set_title("Top-1 logit by true class (test set)")
        axes[1].hist(logits.ravel(), bins=100, color="#2c5282")
        axes[1].set_yscale("log")
        axes[1].set_xlabel("logit value")
        axes[1].set_ylabel("Count (log)")
        axes[1].set_title("All test logits distribution")
    _save(fig, fig_dir / "11_logits_distribution.png", index,
          "11_logits_distribution.png", "输出层 logits 分布",
          "final_model/test_predictions.npz (直接采集)")

    # 12. Confusion matrix
    cm = None
    if pred_path.exists():
        with np.load(pred_path) as z:
            y_true, y_pred = z["y_true"], z["y_pred"]
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(CLASS_NAMES_SHORT)))
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    if cm is not None:
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(cm)))
        ax.set_yticks(range(len(cm)))
        ax.set_xticklabels([f"{i}\n{CLASS_NAMES_SHORT[i][:8]}" for i in range(len(cm))],
                           fontsize=6)
        ax.set_yticklabels([f"{i} {CLASS_NAMES_SHORT[i][:10]}" for i in range(len(cm))],
                           fontsize=6)
        for i in range(len(cm)):
            for j in range(len(cm)):
                ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Test confusion matrix (real record)")
    _save(fig, fig_dir / "12_confusion_matrix.png", index,
          "12_confusion_matrix.png", "官方测试集七分类混淆矩阵",
          "final_model/test_predictions.npz (直接采集)")

    # 13. Per-class accuracy
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    per_recall = metrics.get("test", {}).get("per_class_recall", [])
    per_f1 = metrics.get("test", {}).get("per_class_f1", [])
    if per_recall:
        xpos = np.arange(len(per_recall))
        ax.bar(xpos - 0.18, per_recall, width=0.36, label="recall (accuracy)")
        if per_f1:
            ax.bar(xpos + 0.18, per_f1, width=0.36, label="F1")
        ax.set_xticks(xpos)
        ax.set_xticklabels([f"{i}\n{CLASS_NAMES_SHORT[i][:8]}" for i in xpos], fontsize=6)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("Per-class recall and F1 on test set")
        ax.legend()
    _save(fig, fig_dir / "13_per_class_accuracy.png", index,
          "13_per_class_accuracy.png", "每个类别的准确率/召回率与 F1",
          "metrics.json (由测试集直接计算)")

    # 14. Train vs test
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    labels = ["train (last epoch)", "validation (best)", "test (official)"]
    vals = [float(history["train_accuracy"].iloc[-1]),
            float(history["val_accuracy"].max()),
            float(metrics.get("test", {}).get("accuracy", np.nan))]
    axes[0].bar(labels, vals, color=["#2b6cb0", "#2f855a", "#c05621"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Train / validation / test accuracy")
    for i, v in enumerate(vals):
        axes[0].text(i, min(v + 0.01, 1.03), f"{v:.4f}", ha="center", fontsize=7)
    axes[1].plot(history["epoch"], history["train_loss"], label="train loss")
    axes[1].plot(history["epoch"], history["val_loss"], label="val loss")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss (log)")
    axes[1].set_title("Loss curves (same record)")
    axes[1].legend()
    _save(fig, fig_dir / "14_train_vs_test.png", index, "14_train_vs_test.png",
          "训练集/验证集/测试集表现对比",
          "training_history.csv + metrics.json (直接采集)")

    if handle is not None:
        handle.close()

    payload = {
        "created_at": now_iso(),
        "experiment": exp_dir.name,
        "n_figures": len(index),
        "figures": index,
        "note": "所有图表只读取本次实验的 CSV/HDF5/最终模型，不含模拟数据。",
    }
    write_json(fig_dir / "figure_index.json", payload)
    log("生成图表 %d 张 -> %s", len(index), fig_dir)
    return payload


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else AUDIT_ROOT / "records" / "experiment_001"
    print(json.dumps(run(target), ensure_ascii=False, indent=2))