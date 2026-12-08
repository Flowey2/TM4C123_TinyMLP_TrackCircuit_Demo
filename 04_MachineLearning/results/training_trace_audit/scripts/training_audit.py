# -*- coding: utf-8 -*-
"""Tiny MLP 训练全过程记录 / 审计入口。

用法（在 training_trace_audit 目录下）
------------------------------------
    python scripts/training_audit.py full --experiment experiment_001
    python scripts/training_audit.py baseline --experiment experiment_001
    python scripts/training_audit.py record  --experiment experiment_001
    python scripts/training_audit.py verify  --experiment experiment_001
    python scripts/training_audit.py postprocess --experiment experiment_001
    python scripts/training_audit.py recover --experiment experiment_001

关键原则
--------
原始 train_mlp.py 不做任何修改。本文件导入原始 TinyMLP / set_seed /
load_dataset / CrossEntropyLoss / Adam / evaluate，逐行镜像原始训练循环，
只在 backward 之后、optimizer.step() 之后读取张量。所有观测动作不消耗随机数。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
AUDIT_ROOT = SCRIPT_DIR.parent
WORKSPACE = AUDIT_ROOT.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    ANOMALY_FILENAME,
    AUDIT_ROOT as COMMON_AUDIT_ROOT,
    ORIGINAL_DATA,
    ORIGINAL_MODELS,
    ORIGINAL_RESULTS,
    ORIGINAL_SRC,
    RECORDS_DIR,
    RECORDER_VERSION,
    combine_stats,
    ensure_dir,
    environment_snapshot,
    format_bytes,
    now_iso,
    param_numpy,
    sha256_array,
    sha256_file,
    state_to_numpy,
    tensor_stats,
    write_json,
)
from environment_report import dataset_manifest, write_environment_report  # noqa: E402
from trace_recorder import TrainingTraceRecorder  # noqa: E402

if str(ORIGINAL_SRC) not in sys.path:
    sys.path.insert(0, str(ORIGINAL_SRC))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset, TensorDataset  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from labels import (  # noqa: E402
    LABEL_MAPPING_SOURCE,
    LABEL_MAPPING_STATUS,
    LABEL_MAPPING_WARNING,
    N_CLASSES,
    N_FEATURES,
    load_dataset,
)
from train_mlp import (  # noqa: E402
    TinyMLP,
    confidence_stats,
    count_parameters,
    evaluate,
    set_seed,
)

DEFAULT_CONFIG = AUDIT_ROOT / "config" / "audit_config.json"
GRAD_NAMES = ("dW1", "db1", "dW2", "db2", "dH1", "dZ1")
PARAM_NAMES = ("W1", "b1", "W2", "b2")


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def setup_logging(experiment_dir: Path, tag: str) -> logging.Logger:
    log_dir = ensure_dir(experiment_dir / "logs")
    logger = logging.getLogger(f"training_trace_audit.{tag}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_dir / f"audit_{tag}_{time.strftime('%Y%m%d_%H%M%S')}.log",
                             encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.propagate = False
    return logger


class IndexedDataset(Dataset):
    """与 TensorDataset 完全相同的取值，额外返回样本在训练子集中的局部下标。

    DataLoader 的 RandomSampler 只依赖数据集长度，因此 shuffle 顺序与
    TensorDataset 完全一致；额外返回的 index 不参与前向计算。
    """

    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        self.X = X
        self.y = y

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return self.X[i], self.y[i], int(i)


def snapshot_params(model: nn.Module) -> dict[str, np.ndarray]:
    return {
        "W1": param_numpy(model.fc1.weight),
        "b1": param_numpy(model.fc1.bias),
        "W2": param_numpy(model.fc2.weight),
        "b2": param_numpy(model.fc2.bias),
    }


def optimizer_full_state(optimizer) -> dict:
    """完整 Adam 状态，转成 numpy，供检查点/验证使用。"""
    sd = optimizer.state_dict()
    names = ("W1", "b1", "W2", "b2")
    out: dict[str, dict] = {}
    for pid, state in sd["state"].items():
        name = names[pid] if pid < len(names) else f"p{pid}"
        out[name] = {}
        for key, value in state.items():
            if hasattr(value, "detach"):
                out[name][key] = value.detach().cpu().numpy().astype(np.float64, copy=True)
            else:
                out[name][key] = int(value)
    return out


def compute_epoch_optimizer_state(optimizer) -> dict:
    return optimizer_full_state(optimizer)


class FingerprintCollector:
    """baseline 模式下用于证明“未记录训练”与“记录训练”完全一致。"""

    def __init__(self):
        self.data: dict = {
            "created_at": now_iso(),
            "recorder_version": RECORDER_VERSION,
            "initial_state": {},
            "epochs": [],
            "best_state": {},
            "history": {},
        }
        self._batch_hasher = hashlib.sha256()
        self._loss_hasher = hashlib.sha256()
        self._n_batches = 0

    def set_initial(self, model: nn.Module) -> None:
        st = state_to_numpy(model.state_dict())
        self.data["initial_state"] = {
            k: {"shape": list(v.shape), "sha256": sha256_array(v),
                "l2_norm": float(np.sqrt(np.sum(v.astype(np.float64) ** 2)))}
            for k, v in st.items()
        }

    def start_epoch(self) -> None:
        self._batch_hasher = hashlib.sha256()
        self._loss_hasher = hashlib.sha256()
        self._n_batches = 0

    def add_batch(self, xb: np.ndarray, loss_value: float) -> None:
        self._batch_hasher.update(np.ascontiguousarray(xb, dtype=np.float32).tobytes())
        self._loss_hasher.update(np.asarray([loss_value], dtype=np.float32).tobytes())
        self._n_batches += 1

    def end_epoch(self, history: dict) -> None:
        self.data["epochs"].append({
            "epoch": int(history["epoch"]),
            "n_batches": self._n_batches,
            "batch_content_sha256": self._batch_hasher.hexdigest(),
            "batch_loss_sha256": self._loss_hasher.hexdigest(),
            "train_loss": float(history["train_loss"]),
            "train_accuracy": float(history["train_accuracy"]),
            "val_loss": float(history["val_loss"]),
            "val_accuracy": float(history["val_accuracy"]),
        })

    def finish(self, best_state: dict, history: list[dict]) -> None:
        st = state_to_numpy(best_state)
        self.data["best_state"] = {
            k: {"shape": list(v.shape), "sha256": sha256_array(v)} for k, v in st.items()
        }
        self.data["history"] = {
            "n_epochs": len(history),
            "sha256": sha256_array(np.asarray([
                [h["train_loss"], h["train_accuracy"], h["val_loss"], h["val_accuracy"]]
                for h in history], dtype=np.float64)),
        }
        self.data["finished_at"] = now_iso()


def load_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def effective_config(cfg: dict, args) -> dict:
    cfg = json.loads(json.dumps(cfg))  # 深拷贝
    tr = cfg.setdefault("training", {})
    if args.epochs is not None:
        tr["epochs"] = args.epochs
    if args.batch_size is not None:
        tr["batch_size"] = args.batch_size
    if args.seed is not None:
        tr["seed"] = args.seed
    cfg.setdefault("recording", {})["truncated"] = bool(
        args.limit_batches is not None or args.epochs is not None)
    return cfg


def should_store_input(epoch: int, cfg: dict) -> bool:
    mode = str(cfg.get("store_input_matrix", "sampled_epochs"))
    if mode == "all":
        return True
    if mode == "none":
        return False
    interval = max(1, int(cfg.get("input_matrix_epoch_interval", 5)))
    return epoch == 1 or (epoch - 1) % interval == 0


def build_dataset_meta(data: dict, cfg: dict) -> dict:
    return {
        "experiment": cfg.get("experiment_name"),
        "created_at": now_iso(),
        "dataset_manifest": data["manifest"],
        "input_dim": N_FEATURES,
        "n_classes": N_CLASSES,
        "n_total": int(len(data["X"])),
        "n_train_full": int(len(data["X_train_full"])),
        "n_train_subset": int(len(data["y_tr"])),
        "n_val": int(len(data["y_val"])),
        "n_test": int(len(data["y_test"])),
        "split_method": ("official split.npz / labels.infer_labels, then "
                         "train_test_split(test_size=val_fraction, random_state=seed, "
                         "stratify=y_train_full)"),
        "normalization": "standardization; mean/std computed from training split only",
        "label_mapping_status": LABEL_MAPPING_STATUS,
        "label_mapping_source": LABEL_MAPPING_SOURCE,
        "label_mapping_warning": LABEL_MAPPING_WARNING,
        "training": cfg.get("training", {}),
        "model": cfg.get("model", {}),
    }


def prepare_data(cfg: dict, logger: logging.Logger) -> dict:
    tr = cfg["training"]
    seed = int(tr["seed"])
    val_fraction = float(tr["val_fraction"])
    logger.info("加载数据: %s", ORIGINAL_DATA)
    X, y, train_idx, test_idx = load_dataset(ORIGINAL_DATA)
    X_train_full = X[train_idx]
    y_train_full = y[train_idx]
    X_test_raw = X[test_idx]
    y_test = y[test_idx]
    logger.info("官方训练集 %s，官方测试集 %s", X_train_full.shape, X_test_raw.shape)

    # 与原始代码完全相同的调用（保持训练数据/顺序不变）
    X_tr_raw, X_val_raw, y_tr, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=val_fraction,
        random_state=seed,
        stratify=y_train_full,
    )
    # 只为“重建/索引”额外求一次位置下标；sklearn 的划分只依赖长度和 y，不使用全局 RNG。
    idx_tr, idx_val = train_test_split(
        np.arange(len(X_train_full)), test_size=val_fraction,
        random_state=seed, stratify=y_train_full,
    )
    if not (np.array_equal(X_tr_raw, X_train_full[idx_tr])
            and np.array_equal(X_val_raw, X_train_full[idx_val])):
        raise RuntimeError("train_test_split 位置下标与数据不一致，拒绝继续")
    train_subset_global_idx = train_idx[idx_tr].astype(np.int64)
    val_subset_global_idx = train_idx[idx_val].astype(np.int64)
    logger.info("训练子集 %s，验证集 %s，测试集保持不变 %s",
                X_tr_raw.shape, X_val_raw.shape, X_test_raw.shape)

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

    manifest = dataset_manifest(ORIGINAL_DATA)

    # 数据集副本（int16 可无损保存则用 int16，否则退回 float32）
    X_int16 = X.astype(np.int16)
    if not np.array_equal(X, X_int16.astype(np.float32)):
        X_int16 = X
    return {
        "X": X, "y": y, "train_idx": train_idx, "test_idx": test_idx,
        "X_train_full": X_train_full, "y_train_full": y_train_full,
        "X_test_raw": X_test_raw, "y_test": y_test,
        "X_tr_raw": X_tr_raw, "X_val_raw": X_val_raw, "y_tr": y_tr, "y_val": y_val,
        "mean": mean, "std": std,
        "X_tr": X_tr, "X_val": X_val, "X_test": X_test,
        "Xtr_t": Xtr_t, "ytr_t": ytr_t, "Xval_t": Xval_t, "yval_t": yval_t,
        "Xtest_t": Xtest_t, "ytest_t": ytest_t,
        "train_subset_global_idx": train_subset_global_idx,
        "val_subset_global_idx": val_subset_global_idx,
        "X_int16": X_int16,
        "manifest": manifest,
    }


def make_loader(data: dict, cfg: dict, *, indexed: bool):
    tr = cfg["training"]
    if indexed:
        ds = IndexedDataset(data["Xtr_t"], data["ytr_t"])
    else:
        ds = TensorDataset(data["Xtr_t"], data["ytr_t"])
    return DataLoader(ds, batch_size=int(tr["batch_size"]), shuffle=True,
                      num_workers=0, drop_last=False)


def make_model(cfg: dict) -> nn.Module:
    mcfg = cfg["model"]
    return TinyMLP(int(mcfg["input_dim"]), int(mcfg["hidden_dim"]), int(mcfg["output_dim"]))


def register_observers(model: nn.Module) -> tuple[dict, list]:
    """只读 forward/backward hooks，捕获 Z1/H1/dH1/dZ1。"""
    captured: dict[str, torch.Tensor] = {}
    handles = []

    def fwd_z1(module, inputs, output):
        captured["Z1"] = output.detach()

    def fwd_h1(module, inputs, output):
        captured["H1"] = output.detach()

    def bwd_dh1(module, grad_input, grad_output):
        captured["dH1"] = grad_input[0].detach()

    def bwd_dz1(module, grad_input, grad_output):
        captured["dZ1"] = grad_input[0].detach()

    handles.append(model.fc1.register_forward_hook(fwd_z1))
    handles.append(model.act.register_forward_hook(fwd_h1))
    handles.append(model.fc2.register_full_backward_hook(bwd_dh1))
    handles.append(model.act.register_full_backward_hook(bwd_dz1))
    return captured, handles


def remove_observers(handles: list) -> None:
    for h in handles:
        try:
            h.remove()
        except Exception:
            pass


def val_forward(model: nn.Module, Xval_t: torch.Tensor, yval_t: torch.Tensor,
                criterion) -> dict:
    model.eval()
    with torch.no_grad():
        val_logits = model(Xval_t)
        val_loss = float(criterion(val_logits, yval_t).item())
        val_acc = float((val_logits.argmax(1) == yval_t).float().mean().item())
        probs = torch.softmax(val_logits, dim=1).cpu().numpy().astype(np.float32)
        y_pred = val_logits.argmax(1).cpu().numpy().astype(np.int64)
    y_true = yval_t.cpu().numpy().astype(np.int64)
    return {
        "logits": val_logits.cpu().numpy().astype(np.float32),
        "probs": probs, "y_true": y_true, "y_pred": y_pred,
        "loss": val_loss, "accuracy": val_acc,
        "confusion_matrix": confusion_matrix(y_true, y_pred,
                                             labels=np.arange(N_CLASSES)),
    }


def classification_report_dict(test_metrics: dict) -> dict:
    return {k: v for k, v in test_metrics.items()
            if k not in ("logits", "probs", "y_true", "y_pred")}


# ---------------------------------------------------------------------------
# 训练主循环（baseline 与 record 共用）
# ---------------------------------------------------------------------------
def train_once(*, cfg: dict, exp_dir: Path, mode: str, logger: logging.Logger,
               limit_batches: int | None = None,
               truncate: bool = False) -> dict:
    tr = cfg["training"]
    seed = int(tr["seed"])
    epochs = int(tr["epochs"])
    lr = float(tr["lr"])
    weight_decay = float(tr["weight_decay"])
    patience = int(tr["patience"])
    hidden_dim = int(cfg["model"]["hidden_dim"])

    t_start = time.time()
    set_seed(seed)

    data = prepare_data(cfg, logger)
    loader = make_loader(data, cfg, indexed=(mode == "record"))
    model = make_model(cfg)
    n_params = count_parameters(model)
    if n_params != 9735:
        logger.warning("参数量 %d 与文档中的 9735 不一致", n_params)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    logger.info("模型: %d -> %d (ReLU) -> %d，参数量 %d",
                N_FEATURES, hidden_dim, N_CLASSES, n_params)
    logger.info("优化器 Adam(lr=%g, weight_decay=%g)，损失 CrossEntropyLoss，batch=%d，epochs=%d，seed=%d",
                lr, weight_decay, int(tr["batch_size"]), epochs, seed)

    recorder = None
    fingerprint = None
    captured, handles = {}, []
    if mode == "record":
        recorder = TrainingTraceRecorder(exp_dir, cfg, logger, truncate=truncate)
        recorder.set_normalization(data["mean"], data["std"])
        env = environment_snapshot()
        dataset_meta = build_dataset_meta(data, cfg)
        recorder.begin(initial_state=model.state_dict(), mean=data["mean"], std=data["std"],
                       dataset={
                           "X_int16": data["X_int16"], "y": data["y"],
                           "train_idx": data["train_idx"], "test_idx": data["test_idx"],
                           "train_subset_idx": data["train_subset_global_idx"],
                           "val_subset_idx": data["val_subset_global_idx"],
                       },
                       dataset_meta=dataset_meta, environment=env, config=cfg)
        captured, handles = register_observers(model)
    else:
        fingerprint = FingerprintCollector()
        fingerprint.set_initial(model)

    history: list[dict] = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_state = None
    patience_counter = 0
    t_train = time.time()
    epoch_grad_norm = None
    epoch_param_norm = None
    epoch_update_norm = None
    interrupted: BaseException | None = None
    store_x = False

    try:
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            total_correct = 0
            total_n = 0
            grad_norm_sq = 0.0
            update_norm_sq = 0.0
            last_grad_norm = None
            epoch_t0 = time.perf_counter()
            if recorder is not None:
                store_x = should_store_input(epoch, cfg.get("recording", {}))
                recorder.start_epoch(epoch, store_x=store_x)
            if fingerprint is not None:
                fingerprint.start_epoch()

            n_batches_this_epoch = 0
            for batch_idx, batch in enumerate(loader, start=1):
                if mode == "record":
                    xb, yb, local_idx = batch
                else:
                    xb, yb = batch
                    local_idx = None
                n_batches_this_epoch += 1

                t_batch = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()

                loss_value = float(loss.item())
                xb_np = xb.detach().cpu().numpy().astype(np.float32, copy=False)
                if fingerprint is not None:
                    fingerprint.add_batch(xb_np, loss_value)

                record_now = (recorder is not None and recorder.enabled
                              and not recorder.store.disabled)
                if record_now:
                    grad_np = {}
                    for name, param in (("dW1", model.fc1.weight), ("db1", model.fc1.bias),
                                        ("dW2", model.fc2.weight), ("db2", model.fc2.bias)):
                        if param.grad is None:
                            raise RuntimeError(f"梯度 {name} 不存在")
                        grad_np[name] = param_numpy(param.grad)
                    grad_np["dH1"] = np.ascontiguousarray(
                        captured["dH1"].cpu().numpy(), dtype=np.float32)
                    grad_np["dZ1"] = np.ascontiguousarray(
                        captured["dZ1"].cpu().numpy(), dtype=np.float32)
                    params_before = snapshot_params(model)
                    with torch.no_grad():
                        sample_loss = F.cross_entropy(
                            logits.detach(), yb, reduction="none").cpu().numpy().astype(np.float32)
                        y_pred_np = logits.argmax(1).cpu().numpy().astype(np.int64)
                        correct_np = (y_pred_np == yb.cpu().numpy())
                    sample_idx = data["train_subset_global_idx"][local_idx.numpy()]
                    z1_np = np.ascontiguousarray(captured["Z1"].cpu().numpy(), dtype=np.float32)
                    h1_np = np.ascontiguousarray(captured["H1"].cpu().numpy(), dtype=np.float32)
                    logits_np = np.ascontiguousarray(logits.detach().cpu().numpy(), dtype=np.float32)

                optimizer.step()

                if record_now:
                    params_after = snapshot_params(model)
                    batch_seconds = time.perf_counter() - t_batch
                    gstats = {k: tensor_stats(v) for k, v in grad_np.items()}
                    gnorm = combine_stats(gstats)["l2_norm"]
                    if gnorm is not None and np.isfinite(gnorm):
                        grad_norm_sq += gnorm ** 2
                        last_grad_norm = gnorm
                    u_norm_sq = 0.0
                    for name in PARAM_NAMES:
                        u = params_after[name].astype(np.float64) - params_before[name].astype(np.float64)
                        u_norm_sq += float(np.sum(u * u))
                    update_norm_sq += u_norm_sq
                    recorder.record_batch(
                        epoch=epoch, batch_idx=batch_idx,
                        xb=xb_np, yb=yb.cpu().numpy(), sample_index=sample_idx,
                        z1=z1_np, h1=h1_np, logits=logits_np, y_pred=y_pred_np,
                        loss_value=loss_value, sample_loss=sample_loss, correct=correct_np,
                        grads=grad_np, params_before=params_before,
                        params_after=params_after, optimizer=optimizer, lr=lr,
                        batch_seconds=batch_seconds,
                    )
                else:
                    batch_seconds = time.perf_counter() - t_batch

                total_loss += loss_value * len(xb)
                total_correct += int((logits.argmax(1) == yb).sum().item())
                total_n += len(xb)
                if limit_batches is not None and n_batches_this_epoch >= limit_batches:
                    break

            train_loss = total_loss / total_n
            train_acc = total_correct / total_n
            val = val_forward(model, data["Xval_t"], data["yval_t"], criterion)
            val_loss, val_acc = val["loss"], val["accuracy"]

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

            epoch_seconds = time.perf_counter() - epoch_t0
            param_snapshot = snapshot_params(model)
            epoch_grad_norm = float(np.sqrt(grad_norm_sq)) if grad_norm_sq > 0 else None
            epoch_update_norm = float(np.sqrt(update_norm_sq)) if update_norm_sq > 0 else None
            epoch_param_norm = float(np.sqrt(sum(
                np.sum(param_snapshot[n].astype(np.float64) ** 2) for n in PARAM_NAMES)))

            if recorder is not None:
                recorder.record_epoch(
                    epoch=epoch, history=history[-1],
                    val_logits=val["logits"], val_probs=val["probs"],
                    y_val=val["y_true"], y_pred=val["y_pred"],
                    confusion_matrix=val["confusion_matrix"],
                    optimizer=optimizer, params_after=param_snapshot,
                    epoch_seconds=epoch_seconds,
                    grad_norm_global=epoch_grad_norm,
                    param_norm_global=epoch_param_norm,
                    update_norm_global=epoch_update_norm,
                    is_best=improved,
                )
            if fingerprint is not None:
                fingerprint.end_epoch(history[-1])

            if epoch == 1 or epoch % 10 == 0 or improved:
                logger.info("epoch %3d | train loss %.6f acc %.6f | val loss %.6f acc %.6f%s",
                            epoch, train_loss, train_acc, val_loss, val_acc,
                            " *" if improved else "")
            if patience_counter >= patience:
                logger.info("早停：验证损失连续 %d 轮未改善", patience)
                break
    except BaseException as exc:
        interrupted = exc
        logger.exception("训练被中断: %s", exc)
        if recorder is not None:
            try:
                recorder.finish(best_state=best_state or model.state_dict(),
                                best_epoch=best_epoch,
                                best_val_loss=best_val_loss if best_epoch > 0 else float("nan"),
                                history=history,
                                test_metrics={"accuracy": float("nan"), "macro_precision": float("nan"),
                                              "macro_recall": float("nan"), "macro_f1": float("nan"),
                                              "logits": np.zeros((0, N_CLASSES), dtype=np.float32),
                                              "probs": np.zeros((0, N_CLASSES), dtype=np.float32),
                                              "y_true": np.zeros(0, dtype=np.int64),
                                              "y_pred": np.zeros(0, dtype=np.int64),
                                              "confusion_matrix": [[0] * N_CLASSES for _ in range(N_CLASSES)]},
                                config=cfg, error=exc)
            except Exception:
                logger.exception("中断时收尾记录器失败")
        raise
    finally:
        remove_observers(handles)

    train_seconds = time.time() - t_train
    if best_state is None:
        raise RuntimeError("训练没有产生最佳模型（可能 epochs=0）")
    model.load_state_dict(best_state)
    model.eval()
    logger.info("最佳 epoch: %d | 最佳 val loss: %.6f | 训练耗时: %.1fs",
                best_epoch, best_val_loss, train_seconds)

    logger.info("评估验证集/官方测试集 ...")
    val_metrics = evaluate(model, data["Xval_t"], data["yval_t"])
    test_metrics = evaluate(model, data["Xtest_t"], data["ytest_t"])
    logger.info("验证集 acc %.6f macro-F1 %.6f", val_metrics["accuracy"], val_metrics["macro_f1"])
    logger.info("测试集 acc %.6f macro-F1 %.6f", test_metrics["accuracy"], test_metrics["macro_f1"])

    result = {
        "history": history, "best_epoch": best_epoch, "best_val_loss": best_val_loss,
        "best_state": best_state, "n_params": n_params, "train_seconds": train_seconds,
        "val_metrics": val_metrics, "test_metrics": test_metrics,
        "seed": seed, "data": data, "config": cfg,
        "n_batches_last_epoch": n_batches_this_epoch,
    }

    if recorder is not None:
        conf = {"val": confidence_stats(val_metrics["logits"], val_metrics["probs"]),
                "test": confidence_stats(test_metrics["logits"], test_metrics["probs"])}
        last_history = history[-1]
        final_cfg = {
            "model": "TinyMLP",
            "input_dim": int(cfg["model"]["input_dim"]),
            "hidden_dim": int(hidden_dim),
            "output_dim": int(cfg["model"]["output_dim"]),
            "activation": "ReLU",
            "n_parameters": n_params,
            "seed": seed,
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "batch_size": int(tr["batch_size"]),
            "lr": lr,
            "weight_decay": weight_decay,
            "val_fraction": float(tr["val_fraction"]),
            "patience": patience,
            "normalization": "standardization; mean/std computed from training split only",
            "label_mapping_status": LABEL_MAPPING_STATUS,
            "label_mapping_source": LABEL_MAPPING_SOURCE,
            "train_size": int(len(data["y_tr"])),
            "val_size": int(len(data["y_val"])),
            "test_size": int(len(data["y_test"])),
        }
        # 记录测试集/验证集指标
        test_payload = dict(test_metrics)
        test_payload["confusion_matrix"] = np.asarray(test_metrics["confusion_matrix"])
        recorder.record_test(test_payload)
        write_json(exp_dir / "metrics.json", {
            "experiment": exp_dir.name,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "epochs_run": len(history),
            "train_seconds": train_seconds,
            "n_parameters": n_params,
            "val": classification_report_dict(val_metrics),
            "test": classification_report_dict(test_metrics),
            "confidence": conf,
            "label_mapping_status": LABEL_MAPPING_STATUS,
            "label_mapping_source": LABEL_MAPPING_SOURCE,
            "label_mapping_warning": LABEL_MAPPING_WARNING,
            "data": {"n_train": len(data["y_tr"]), "n_val": len(data["y_val"]),
                     "n_test": len(data["y_test"]), "n_features": N_FEATURES,
                     "n_classes": N_CLASSES},
            "training": {"best_epoch": best_epoch, "epochs_run": len(history),
                         "best_val_loss": best_val_loss, "train_seconds": train_seconds},
            "source": "directly_recorded_training_and_evaluation",
        })
        # 保存测试预测（除 HDF5 外再给一份 CSV/NPZ 便于查看）
        np.savez_compressed(exp_dir / "test_predictions.npz",
                            y_true=test_metrics["y_true"], y_pred=test_metrics["y_pred"],
                            logits=test_metrics["logits"], probs=test_metrics["probs"])
        import pandas as pd
        pd.DataFrame({
            "y_true": test_metrics["y_true"], "y_pred": test_metrics["y_pred"],
            "confidence": test_metrics["probs"].max(axis=1),
        }).to_csv(exp_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
        recorder.finish(best_state=best_state, best_epoch=best_epoch,
                        best_val_loss=best_val_loss, history=history,
                        test_metrics=test_metrics, config=final_cfg)
        logger.info("记录完成，最终模型: %s", exp_dir / "final_model" / "best_model.pth")

    if fingerprint is not None:
        fingerprint.finish(best_state, history)
        write_json(exp_dir / "verification" / "baseline_fingerprint.json", fingerprint.data)
        import pandas as pd
        pd.DataFrame(history).to_csv(exp_dir / "verification" / "baseline_history.csv",
                                     index=False, encoding="utf-8-sig")
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in best_state.items()},
                    "config": {"seed": seed, "best_epoch": best_epoch}},
                   exp_dir / "verification" / "baseline_best_model.pth")
        write_json(exp_dir / "verification" / "baseline_metrics.json", {
            "best_epoch": best_epoch, "best_val_loss": best_val_loss,
            "epochs_run": len(history), "train_seconds": train_seconds,
            "val": classification_report_dict(val_metrics),
            "test": classification_report_dict(test_metrics),
            "n_batches_last_epoch": n_batches_this_epoch,
            "mode": "baseline_no_recording",
            "truncated": bool(truncate),
        })

    return result


# ---------------------------------------------------------------------------
# 子命令
# ---------------------------------------------------------------------------
def cmd_baseline(args) -> int:
    cfg = effective_config(load_config(Path(args.config)), args)
    exp_dir = ensure_dir(Path(args.records_dir) / args.experiment)
    logger = setup_logging(exp_dir, "baseline")
    logger.info("=" * 70)
    logger.info("BASELINE 模式：不启用任何记录（用于证明记录器不改变训练结果）")
    logger.info("=" * 70)
    train_once(cfg=cfg, exp_dir=exp_dir, mode="baseline", logger=logger,
               limit_batches=args.limit_batches, truncate=bool(args.limit_batches))
    return 0


def _clean_record_artifacts(exp_dir: Path) -> None:
    """覆盖重跑时保留 baseline 指纹，只清理 record 产生的文件。"""
    keep = {"verification", "logs"}
    for item in exp_dir.iterdir():
        if item.name in keep:
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
    rec_fp = exp_dir / "verification" / "recorded_fingerprint.json"
    if rec_fp.exists():
        rec_fp.unlink()


def cmd_record(args) -> int:
    cfg = effective_config(load_config(Path(args.config)), args)
    exp_dir = Path(args.records_dir) / args.experiment
    if exp_dir.exists() and any(exp_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"实验目录已存在且非空: {exp_dir}\n如需覆盖请加 --overwrite")
    if args.overwrite and exp_dir.exists():
        _clean_record_artifacts(exp_dir)
    exp_dir = ensure_dir(exp_dir)
    logger = setup_logging(exp_dir, "record")
    logger.info("=" * 70)
    logger.info("RECORD 模式：逐 batch 记录前向/反向/参数更新")
    logger.info("实验目录: %s", exp_dir)
    logger.info("=" * 70)
    write_environment_report(exp_dir, extra={"phase": "record_start"})
    train_once(cfg=cfg, exp_dir=exp_dir, mode="record", logger=logger,
               limit_batches=args.limit_batches,
               truncate=bool(args.limit_batches or args.epochs is not None))
    return 0


def _load_fingerprint(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _compare(a, b, path="") -> list[dict]:
    """递归比较指纹；返回不一致项。"""
    diffs = []
    if type(a) is not type(b):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            return [{"path": path, "reason": "type_mismatch", "a": str(type(a)),
                     "b": str(type(b))}]
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            diffs.append({"path": path, "reason": "key_mismatch",
                          "a": sorted(a.keys()), "b": sorted(b.keys())})
        for key in sorted(set(a.keys()) & set(b.keys())):
            diffs.extend(_compare(a[key], b[key], f"{path}.{key}" if path else key))
    elif isinstance(a, list):
        if len(a) != len(b):
            diffs.append({"path": path, "reason": "length_mismatch",
                          "a": len(a), "b": len(b)})
        for i, (x, y) in enumerate(zip(a, b)):
            diffs.extend(_compare(x, y, f"{path}[{i}]"))
    elif isinstance(a, float) and isinstance(b, float):
        if not (a == b or (np.isnan(a) and np.isnan(b))):
            diffs.append({"path": path, "reason": "value_mismatch", "a": a, "b": b})
    else:
        if a != b:
            diffs.append({"path": path, "reason": "value_mismatch", "a": a, "b": b})
    return diffs


def _state_compare(state_a: dict, state_b: dict) -> dict:
    out = {}
    for key in sorted(set(state_a.keys()) & set(state_b.keys())):
        a = state_a[key].detach().cpu().numpy()
        b = state_b[key].detach().cpu().numpy()
        out[key] = {
            "shape_equal": a.shape == b.shape,
            "bitwise_equal": bool(np.array_equal(a, b)),
            "max_abs_diff": float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))),
        }
    return out


def cmd_verify(args) -> int:
    exp_dir = Path(args.records_dir) / args.experiment
    logger = setup_logging(exp_dir, "verify")
    base_fp_path = exp_dir / "verification" / "baseline_fingerprint.json"
    rec_fp_path = exp_dir / "verification" / "recorded_fingerprint.json"
    report: dict = {"created_at": now_iso(), "experiment": exp_dir.name,
                    "checks": {}, "conclusion": {}}
    if not base_fp_path.exists() or not rec_fp_path.exists():
        raise SystemExit("缺少指纹文件，请先运行 baseline 和 record")

    base_fp = _load_fingerprint(base_fp_path)
    rec_fp = _load_fingerprint(rec_fp_path)
    diffs = _compare(base_fp.get("initial_state"), rec_fp.get("initial_state"),
                     "initial_state")
    diffs += _compare(base_fp.get("epochs"), rec_fp.get("epochs"), "epochs")
    diffs += _compare(base_fp.get("best_state"), rec_fp.get("best_state"), "best_state")
    diffs += _compare(base_fp.get("history"), rec_fp.get("history"), "history")
    report["checks"]["baseline_vs_recorded"] = {
        "initial_state_equal": not any(d["path"].startswith("initial_state") for d in diffs),
        "per_epoch_equal": not any(d["path"].startswith("epochs") for d in diffs),
        "best_state_equal": not any(d["path"].startswith("best_state") for d in diffs),
        "history_equal": not any(d["path"].startswith("history") for d in diffs),
        "n_differences": len(diffs),
        "differences": diffs[:50],
        "baseline_epochs": len(base_fp.get("epochs", [])),
        "recorded_epochs": len(rec_fp.get("epochs", [])),
    }

    # 与原项目已有产物对比
    orig_model_path = ORIGINAL_MODELS / "best_model.pth"
    new_model_path = exp_dir / "final_model" / "best_model.pth"
    orig_norm_path = ORIGINAL_MODELS / "normalization.npz"
    new_norm_path = exp_dir / "final_model" / "normalization.npz"
    orig_hist_path = ORIGINAL_RESULTS / "training_history.csv"
    new_hist_path = exp_dir / "training_history.csv"
    extras: dict = {}

    if orig_model_path.exists() and new_model_path.exists():
        orig = torch.load(orig_model_path, map_location="cpu", weights_only=False)
        new = torch.load(new_model_path, map_location="cpu", weights_only=False)
        cmp = _state_compare(orig["state_dict"], new["state_dict"])
        extras["model_weights_vs_original"] = {
            "per_tensor": cmp,
            "all_bitwise_equal": all(v["bitwise_equal"] for v in cmp.values()),
            "max_abs_diff": max(v["max_abs_diff"] for v in cmp.values()),
            "original_sha256": sha256_file(orig_model_path),
            "new_sha256": sha256_file(new_model_path),
        }

    if orig_norm_path.exists() and new_norm_path.exists():
        with np.load(orig_norm_path) as a, np.load(new_norm_path) as b:
            extras["normalization_vs_original"] = {
                "mean_bitwise_equal": bool(np.array_equal(a["mean"], b["mean"])),
                "std_bitwise_equal": bool(np.array_equal(a["std"], b["std"])),
                "mean_max_abs_diff": float(np.max(np.abs(a["mean"].astype(np.float64) - b["mean"].astype(np.float64)))),
                "std_max_abs_diff": float(np.max(np.abs(a["std"].astype(np.float64) - b["std"].astype(np.float64)))),
            }

    if orig_hist_path.exists() and new_hist_path.exists():
        import pandas as pd
        try:
            oh = pd.read_csv(orig_hist_path, encoding="utf-8-sig")
            nh = pd.read_csv(new_hist_path, encoding="utf-8-sig")
            common = ["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr"]
            n = min(len(oh), len(nh))
            maxdiff = {}
            for col in common:
                if col in oh.columns and col in nh.columns:
                    maxdiff[col] = float(np.max(np.abs(
                        oh[col].to_numpy()[:n].astype(np.float64)
                        - nh[col].to_numpy()[:n].astype(np.float64))))
            extras["training_history_vs_original"] = {
                "original_epochs": int(len(oh)), "new_epochs": int(len(nh)),
                "max_abs_diff": maxdiff,
                "all_equal_within_1e-12": all(v <= 1e-12 for v in maxdiff.values()),
            }
        except Exception as exc:
            extras["training_history_vs_original"] = {"error": str(exc)}

    # 测试预测对比
    orig_pred = ORIGINAL_RESULTS / "test_predictions.npz"
    new_pred = exp_dir / "final_model" / "test_predictions.npz"
    if orig_pred.exists() and new_pred.exists():
        with np.load(orig_pred) as a, np.load(new_pred) as b:
            extras["test_predictions_vs_original"] = {
                "y_true_equal": bool(np.array_equal(a["y_true"], b["y_true"])),
                "y_pred_equal": bool(np.array_equal(a["y_pred"], b["y_pred"])),
                "logits_max_abs_diff": float(np.max(np.abs(
                    a["logits"].astype(np.float64) - b["logits"].astype(np.float64)))),
                "probs_max_abs_diff": float(np.max(np.abs(
                    a["probs"].astype(np.float64) - b["probs"].astype(np.float64)))),
            }

    report["checks"]["recorded_vs_original_artifacts"] = extras
    all_ok = (not diffs
              and extras.get("model_weights_vs_original", {}).get("all_bitwise_equal", False)
              and extras.get("normalization_vs_original", {}).get("mean_bitwise_equal", False)
              and extras.get("normalization_vs_original", {}).get("std_bitwise_equal", False))
    report["conclusion"] = {
        "recorder_preserves_training": len(diffs) == 0,
        "new_model_bitwise_equals_original": extras.get(
            "model_weights_vs_original", {}).get("all_bitwise_equal", False),
        "overall_pass": bool(all_ok),
        "note": ("overall_pass 为 true 表示：记录开关前后训练完全一致，且新模型参数与原项目 "
                 "best_model.pth 逐位相同。若为 false，报告中逐项列出差异，绝不修改旧模型来掩盖。"),
    }
    write_json(exp_dir / "verification" / "equivalence_report.json", report)
    logger.info("一致性结论: %s", report["conclusion"])
    print(json.dumps(report["conclusion"], ensure_ascii=False, indent=2))
    return 0 if all_ok else 2


def cmd_postprocess(args) -> int:
    exp_dir = Path(args.records_dir) / args.experiment
    logger = setup_logging(exp_dir, "postprocess")
    logger.info("开始后处理：梯度检查、单神经元展开、图表、报告")
    import gradient_checker
    import detailed_calculation
    import training_visualizer
    import report_generator

    gradient_checker.run(exp_dir, config_path=Path(args.config), logger=logger)
    detailed_calculation.run(exp_dir, config_path=Path(args.config), logger=logger)
    training_visualizer.run(exp_dir, logger=logger)
    report_generator.run(exp_dir, logger=logger)
    logger.info("后处理完成（SHA256/归档请运行 archive 子命令）")
    return 0


def cmd_archive(args) -> int:
    exp_dir = Path(args.records_dir) / args.experiment
    # 归档阶段不再写实验目录内的日志文件，避免“清单生成时日志仍在追加”。
    logger = logging.getLogger("training_trace_audit.archive")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(sh)
    logger.propagate = False
    import archive_manager
    archive_manager.run(exp_dir, logger=logger, create_zip=not args.no_zip)
    result = archive_manager.verify(exp_dir, logger=logger)
    if not result["ok"]:
        logger.error("完整性检查未通过: %s", result["bad"])
        return 2
    return 0


def cmd_recover(args) -> int:
    import tensor_storage
    exp_dir = Path(args.records_dir) / args.experiment
    logger = setup_logging(exp_dir, "recover")
    result = tensor_storage.repair_master(exp_dir)
    result["last_written"] = tensor_storage.last_written_position(exp_dir)
    result["recovered_at"] = now_iso()
    write_json(exp_dir / "recovery_report.json", result)
    logger.info("恢复检查完成: %s", result.get("repaired_links"))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_full(args) -> int:
    exp_dir = Path(args.records_dir) / args.experiment
    base_fp = exp_dir / "verification" / "baseline_fingerprint.json"
    rec_fp = exp_dir / "verification" / "recorded_fingerprint.json"
    py = sys.executable
    script = str(Path(__file__).resolve())
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    def run_stage(stage_args: list[str]) -> None:
        cmd = [py, script, *stage_args]
        print("\n>>> " + " ".join(cmd))
        rc = subprocess.run(cmd, cwd=str(AUDIT_ROOT), env=env).returncode
        if rc == 2 and stage_args and stage_args[0] == "verify":
            print("!!! 一致性验证未完全通过（详见 verification/equivalence_report.json），"
                  "继续生成审计报告，不掩盖差异。")
            return
        if rc != 0:
            raise SystemExit(f"阶段失败（退出码 {rc}）: {' '.join(stage_args)}")

    if args.force_baseline or not base_fp.exists():
        run_stage(["baseline", "--experiment", args.experiment,
                   "--records-dir", args.records_dir, "--config", args.config]
                  + (["--limit-batches", str(args.limit_batches)] if args.limit_batches else [])
                  + (["--epochs", str(args.epochs)] if args.epochs else []))
    else:
        print("复用已有 baseline 指纹:", base_fp)
    if args.force_record or not rec_fp.exists():
        run_stage(["record", "--experiment", args.experiment,
                   "--records-dir", args.records_dir, "--config", args.config]
                  + (["--overwrite"] if (args.overwrite or args.force_record) else [])
                  + (["--limit-batches", str(args.limit_batches)] if args.limit_batches else [])
                  + (["--epochs", str(args.epochs)] if args.epochs else []))
    else:
        print("复用已有 record 指纹:", rec_fp)
    run_stage(["verify", "--experiment", args.experiment,
               "--records-dir", args.records_dir])
    run_stage(["postprocess", "--experiment", args.experiment,
               "--records-dir", args.records_dir, "--config", args.config])
    run_stage(["archive", "--experiment", args.experiment,
               "--records-dir", args.records_dir]
              + (["--no-zip"] if args.no_zip else []))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tiny MLP 训练全过程记录与审计")
    p.add_argument("mode", choices=["baseline", "record", "verify", "postprocess",
                                    "archive", "full", "recover"])
    p.add_argument("--experiment", default="experiment_001")
    p.add_argument("--records-dir", default=str(RECORDS_DIR))
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--epochs", type=int, default=None,
                   help="覆盖配置中的 epochs（仅用于小规模测试）")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--limit-batches", type=int, default=None,
                   help="每个 epoch 只跑前 N 个 batch（小规模测试；会产生 truncated 标记）")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--force-baseline", action="store_true")
    p.add_argument("--force-record", action="store_true")
    p.add_argument("--no-zip", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "baseline":
        return cmd_baseline(args)
    if args.mode == "record":
        return cmd_record(args)
    if args.mode == "verify":
        return cmd_verify(args)
    if args.mode == "postprocess":
        return cmd_postprocess(args)
    if args.mode == "archive":
        return cmd_archive(args)
    if args.mode == "recover":
        return cmd_recover(args)
    if args.mode == "full":
        return cmd_full(args)
    raise SystemExit(2)


if __name__ == "__main__":
    raise SystemExit(main())