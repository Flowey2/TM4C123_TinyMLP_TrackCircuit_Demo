# -*- coding: utf-8 -*-
"""训练记录器：把观测到的训练过程写入 HDF5、CSV、检查点和异常报告。

重要约束
--------
* 本模块只读取训练张量，不做任何 in-place 修改，不消耗随机数；
* 所有记录动作都通过 safe_* 包装，记录失败只停记录，不中断训练；
* 数据来源在 HDF5 属性/ metadata 中逐项标明。
"""
from __future__ import annotations

import csv
import hashlib
import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from common import (
    ANOMALY_FILENAME,
    RECORDER_VERSION,
    combine_stats,
    ensure_dir,
    format_bytes,
    now_iso,
    param_numpy,
    sha256_array,
    sha256_file,
    state_to_numpy,
    tensor_stats,
    write_json,
)
from tensor_storage import StorageBudgetExceeded, TraceStore

BATCH_CSV_COLUMNS = [
    "epoch", "batch", "n_samples", "mean_loss", "batch_accuracy", "lr",
    "grad_norm_W1", "grad_norm_b1", "grad_norm_W2", "grad_norm_b2", "grad_norm_global",
    "grad_abs_max", "grad_mean", "grad_nan", "grad_inf",
    "update_norm_W1", "update_norm_b1", "update_norm_W2", "update_norm_b2",
    "update_norm_global", "update_abs_max",
    "param_norm_W1", "param_norm_b1", "param_norm_W2", "param_norm_b2",
    "loss_nan", "loss_inf", "weight_nan", "weight_inf",
    "batch_seconds", "recording_enabled", "epoch_batch_order_sha256",
]


class TrainingTraceRecorder:
    def __init__(self, experiment_dir: str | Path, config: dict, logger,
                 *, truncate: bool = False):
        self.exp_dir = ensure_dir(experiment_dir)
        self.cfg = config
        self.log = logger
        self.recording_cfg = config.get("recording", {})
        self.enabled = bool(self.recording_cfg.get("enabled", True))
        self.anomalies: list[dict] = []
        self._anomaly_counts: dict[str, int] = {}
        self._truncated = bool(truncate)
        self._started_at = now_iso()
        self._closed = False
        self._batch_rows_written = 0
        self._history_rows: list[dict] = []
        self._batch_csv_path = self.exp_dir / "batch_metrics.csv"
        self._history_csv_path = self.exp_dir / "training_history.csv"
        self._batch_csv_file = None
        self._batch_csv_writer = None
        self._init_csvs()

        self.store = TraceStore(self.exp_dir, self.recording_cfg, logger,
                                anomaly_cb=self.add_anomaly)
        self.store_path = self.exp_dir / "training_trace.h5"

        self._fingerprint: dict[str, Any] = {
            "created_at": now_iso(),
            "recorder_version": RECORDER_VERSION,
            "initial_state": {},
            "epochs": [],
            "best_state": {},
            "history": {},
        }
        self._epoch_batch_hasher = hashlib.sha256()
        self._epoch_loss_hasher = hashlib.sha256()
        self._epoch_batch_count = 0
        self._optimizer_full_every = int(
            self.recording_cfg.get("optimizer_state_full_every_batches", 50))
        self._grad_explosion_threshold = float(
            self.recording_cfg.get("grad_explosion_threshold", 1.0e3))
        self._grad_vanishing_threshold = float(
            self.recording_cfg.get("grad_vanishing_threshold", 1.0e-10))
        self._batch_store_x = False

    # ------------------------------------------------------------------ CSV
    def _init_csvs(self) -> None:
        with open(self._batch_csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=BATCH_CSV_COLUMNS)
            writer.writeheader()
        self._batch_csv_file = open(self._batch_csv_path, "a", newline="", encoding="utf-8-sig")
        self._batch_csv_writer = csv.DictWriter(
            self._batch_csv_file, fieldnames=BATCH_CSV_COLUMNS)
        with open(self._history_csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr",
                "epoch_seconds", "grad_norm_global", "param_norm_global",
                "update_norm_global", "recording_enabled",
            ])

    # ------------------------------------------------------------------ 异常
    def _flush_anomaly_report(self) -> None:
        report = {
            "experiment": self.exp_dir.name,
            "updated_at": now_iso(),
            "recorder_version": RECORDER_VERSION,
            "count": len(self.anomalies),
            "counts_by_type": dict(self._anomaly_counts),
            "anomalies": self.anomalies,
        }
        try:
            write_json(self.exp_dir / ANOMALY_FILENAME, report)
        except Exception:
            self.log.exception("写异常报告失败")

    def add_anomaly(self, anomaly_type: str, message: str, *, epoch: int | None = None,
                    batch: int | None = None, exc: BaseException | None = None,
                    severity: str = "warning") -> None:
        entry = {
            "time": now_iso(),
            "type": anomaly_type,
            "severity": severity,
            "message": message,
            "epoch": epoch,
            "batch": batch,
            "traceback": "".join(traceback.format_exception(exc)) if exc is not None else None,
        }
        self.anomalies.append(entry)
        self._anomaly_counts[anomaly_type] = self._anomaly_counts.get(anomaly_type, 0) + 1
        self.log.warning("异常[%s] epoch=%s batch=%s: %s", anomaly_type, epoch, batch, message)
        self._flush_anomaly_report()

    def _safe(self, fn, *args, **kwargs):
        if not self.enabled or self.store.disabled:
            return None
        try:
            return fn(*args, **kwargs)
        except StorageBudgetExceeded as exc:
            self.enabled = False
            self.add_anomaly("storage_budget_exceeded", str(exc), severity="critical")
            self.store.disable(str(exc))
            return None
        except Exception as exc:  # 记录器故障绝不能改变训练
            self.enabled = False
            self.add_anomaly("recorder_failure", str(exc), exc=exc, severity="critical")
            self.store.disable(f"recorder failure: {exc}")
            return None

    # ------------------------------------------------------------------ 开始
    def begin(self, *, initial_state: dict, mean: np.ndarray, std: np.ndarray,
              dataset: dict, dataset_meta: dict, environment: dict,
              config: dict) -> None:
        initial_np = state_to_numpy(initial_state)
        self._fingerprint["initial_state"] = {
            name: {
                "shape": list(arr.shape),
                "sha256": sha256_array(arr),
                "l2_norm": float(np.sqrt(np.sum(arr.astype(np.float64) ** 2))),
            } for name, arr in initial_np.items()
        }
        named_initial = {
            "W1": initial_np.get("W1", initial_np.get("fc1.weight")),
            "b1": initial_np.get("b1", initial_np.get("fc1.bias")),
            "W2": initial_np.get("W2", initial_np.get("fc2.weight")),
            "b2": initial_np.get("b2", initial_np.get("fc2.bias")),
        }
        self._safe(self.store.write_global,
                   dataset=dataset, normalization={"mean": mean, "std": std},
                   initial_state=named_initial, dataset_meta=dataset_meta)
        meta = {
            "experiment": self.exp_dir.name,
            "recorder_version": RECORDER_VERSION,
            "started_at": self._started_at,
            "truncated": self._truncated,
            "config": config,
            "environment": environment,
            "data_provenance": {
                "directly_recorded": [
                    "每个 batch 的 sample_index、Z1、H1、logits、y_true、y_pred",
                    "batch mean loss、逐样本 loss、分类正确标记",
                    "dW1/db1/dW2/db2/dH1/dZ1",
                    "参数更新前/后的 W1、b1、W2、b2",
                    "lr、参数范数、更新幅度、梯度统计",
                    "优化器 step 与状态统计（完整张量按配置抽样/每 epoch 边界）",
                    "每个 epoch 的验证集前向结果、检查点和训练指标",
                    "官方测试集一次性前向结果",
                ],
                "reconstructable": [
                    "未直接保存的 batch 输入 X：可由 dataset/X_int16 + normalization + "
                    "sample_index 精确重建，HDF5 中标记 X_source",
                    "probs 可由 logits 通过 softmax 重建",
                ],
                "derived": [
                    "梯度/参数/更新统计量由直接采集的张量计算",
                    "图表由 CSV/HDF5 记录绘制",
                ],
                "independent_validation": [
                    "有限差分梯度检查：独立于训练过程，使用最佳检查点与本独立样本",
                ],
                "never_fabricated": "所有图表/报告只读取真实运行记录；不会生成模拟数据冒充训练结果。",
            },
            "original_files_modified": False,
            "original_training_note": (
                "原始 train_mlp.py 未被修改。本脚本导入其 TinyMLP、set_seed、load_dataset、"
                "CrossEntropyLoss、Adam 与评估函数，在独立训练循环中逐行镜像原始流程并加入只读观测。"
            ),
        }
        self._safe(write_json, self.exp_dir / "metadata.json", meta)
        self._safe(write_json, self.exp_dir / "config.json", config)
        self._safe(write_json, self.exp_dir / "dataset_manifest.json",
                   dataset_meta.get("dataset_manifest", {}))
        self._safe(write_json, self.exp_dir / "environment_runtime.json", environment)
        self._flush_anomaly_report()
        self.log.info("记录器已启动，实验目录: %s", self.exp_dir)

    def start_epoch(self, epoch: int, *, store_x: bool) -> None:
        self._batch_store_x = bool(store_x)
        self._epoch_batch_hasher = hashlib.sha256()
        self._epoch_loss_hasher = hashlib.sha256()
        self._epoch_batch_count = 0
        self._safe(self.store.start_epoch, epoch)

    # ------------------------------------------------------------------ Batch
    def record_batch(self, *, epoch: int, batch_idx: int, xb, yb, sample_index,
                     z1, h1, logits, y_pred, loss_value, sample_loss, correct,
                     grads: dict, params_before: dict, params_after: dict,
                     optimizer, lr: float, batch_seconds: float) -> None:
        """记录一个 batch；grads/params 必须已是 numpy float32 副本。"""
        if not self.enabled or self.store.disabled:
            return
        try:
            # 指纹（与记录器是否继续写入 HDF5 无关，用于一致性验证）
            self._epoch_batch_hasher.update(np.ascontiguousarray(xb).tobytes())
            self._epoch_loss_hasher.update(
                np.asarray([loss_value], dtype=np.float32).tobytes())
            self._epoch_batch_count += 1

            grad_stats = {k: tensor_stats(v) for k, v in grads.items()}
            grad_global = combine_stats(grad_stats)
            update_stats, norm_before, norm_after = {}, {}, {}
            update_global_norm = 0.0
            update_abs_max = 0.0
            for name in ("W1", "b1", "W2", "b2"):
                u = (params_after[name].astype(np.float64)
                     - params_before[name].astype(np.float64))
                st = tensor_stats(u)
                update_stats[name] = st
                norm_before[name] = tensor_stats(params_before[name])
                norm_after[name] = tensor_stats(params_after[name])
                if st["l2_norm"]:
                    update_global_norm += st["l2_norm"] ** 2
                if st["abs_max"]:
                    update_abs_max = max(update_abs_max, st["abs_max"])
            update_global_norm = float(np.sqrt(update_global_norm))

            weight_nan = any(norm_after[n]["has_nan"] for n in norm_after)
            weight_inf = any(norm_after[n]["has_inf"] for n in norm_after)
            loss_nan = not np.isfinite(loss_value)
            loss_inf = bool(np.isinf(loss_value))
            grad_nan = grad_global["has_nan"]
            grad_inf = grad_global["has_inf"]

            # 异常检测（只记录，不干预训练）
            if loss_nan or loss_inf:
                self.add_anomaly("non_finite_loss", f"batch loss={loss_value}",
                                 epoch=epoch, batch=batch_idx, severity="critical")
            if grad_nan or grad_inf:
                self.add_anomaly("non_finite_gradient",
                                 f"grad_nan={grad_nan}, grad_inf={grad_inf}",
                                 epoch=epoch, batch=batch_idx, severity="critical")
            if weight_nan or weight_inf:
                self.add_anomaly("non_finite_weight",
                                 f"weight_nan={weight_nan}, weight_inf={weight_inf}",
                                 epoch=epoch, batch=batch_idx, severity="critical")
            gnorm = grad_global["l2_norm"]
            if gnorm is not None and np.isfinite(gnorm):
                if gnorm > self._grad_explosion_threshold:
                    self.add_anomaly("gradient_explosion",
                                     f"global grad norm={gnorm:.6g} > "
                                     f"{self._grad_explosion_threshold:g}",
                                     epoch=epoch, batch=batch_idx)
                elif gnorm < self._grad_vanishing_threshold:
                    self.add_anomaly("gradient_vanishing_suspected",
                                     f"global grad norm={gnorm:.6g} < "
                                     f"{self._grad_vanishing_threshold:g}",
                                     epoch=epoch, batch=batch_idx)

            # 优化器状态
            opt_stats, opt_full = self._optimizer_payload(optimizer)
            full_state = None
            if (self._optimizer_full_every > 0
                    and batch_idx % self._optimizer_full_every == 0):
                full_state = opt_full

            row = {
                "epoch": int(epoch), "batch": int(batch_idx),
                "n_samples": int(len(yb)),
                "mean_loss": float(loss_value),
                "batch_accuracy": float(np.mean(np.asarray(correct, dtype=np.float64))),
                "lr": float(lr),
                "grad_norm_W1": grad_stats["dW1"]["l2_norm"],
                "grad_norm_b1": grad_stats["db1"]["l2_norm"],
                "grad_norm_W2": grad_stats["dW2"]["l2_norm"],
                "grad_norm_b2": grad_stats["db2"]["l2_norm"],
                "grad_norm_global": gnorm,
                "grad_abs_max": grad_global["abs_max"],
                "grad_mean": float(np.mean([grad_stats[k]["mean"] for k in grad_stats
                                            if grad_stats[k]["mean"] is not None])),
                "grad_nan": int(grad_nan), "grad_inf": int(grad_inf),
                "update_norm_W1": update_stats["W1"]["l2_norm"],
                "update_norm_b1": update_stats["b1"]["l2_norm"],
                "update_norm_W2": update_stats["W2"]["l2_norm"],
                "update_norm_b2": update_stats["b2"]["l2_norm"],
                "update_norm_global": update_global_norm,
                "update_abs_max": update_abs_max,
                "param_norm_W1": norm_after["W1"]["l2_norm"],
                "param_norm_b1": norm_after["b1"]["l2_norm"],
                "param_norm_W2": norm_after["W2"]["l2_norm"],
                "param_norm_b2": norm_after["b2"]["l2_norm"],
                "loss_nan": int(loss_nan), "loss_inf": int(loss_inf),
                "weight_nan": int(weight_nan), "weight_inf": int(weight_inf),
                "batch_seconds": float(batch_seconds),
                "recording_enabled": int(self.enabled),
                "epoch_batch_order_sha256": self._epoch_batch_hasher.hexdigest()[:16],
            }
            self._batch_csv_writer.writerow(row)
            self._batch_csv_file.flush()
            self._batch_rows_written += 1

            payload = {
                "n_samples": int(len(yb)),
                "forward": {
                    "X": np.asarray(xb, dtype=np.float32) if self._batch_store_x else None,
                    "sample_index": np.asarray(sample_index, dtype=np.int64),
                    "Z1": np.asarray(z1, dtype=np.float32),
                    "H1": np.asarray(h1, dtype=np.float32),
                    "logits": np.asarray(logits, dtype=np.float32),
                    "y_true": np.asarray(yb, dtype=np.int64),
                    "y_pred": np.asarray(y_pred, dtype=np.int64),
                },
                "loss": {
                    "mean": float(loss_value),
                    "sample": np.asarray(sample_loss, dtype=np.float32),
                    "correct": np.asarray(correct, dtype=bool),
                },
                "backward": {"stats": grad_stats, **{
                    name: np.asarray(value, dtype=np.float32) for name, value in grads.items()
                }},
                "parameter_update": {
                    "before": params_before, "after": params_after,
                    "lr": float(lr), "update_stats": update_stats,
                    "norm_before": norm_before, "norm_after": norm_after,
                },
                "optimizer_state": {
                    "step": int(optimizer.state[next(iter(
                        optimizer.param_groups[0]["params"]))].get("step", 0)),
                    "stats": opt_stats,
                    "full": full_state,
                },
            }
            self._safe(self.store.write_batch, epoch, batch_idx, payload)
        except Exception as exc:
            self.enabled = False
            self.add_anomaly("recorder_failure", str(exc), epoch=epoch,
                             batch=batch_idx, exc=exc, severity="critical")
            self.store.disable(f"recorder failure: {exc}")

    @staticmethod
    def _optimizer_payload(optimizer) -> tuple[dict, dict]:
        sd = optimizer.state_dict()
        names = {}
        for i, group in enumerate(sd["param_groups"]):
            for p_idx, p in enumerate(group["params"]):
                names[p] = ("W1", "b1", "W2", "b2")[p] if p < 4 else f"p{p}"
        stats: dict[str, dict] = {}
        full: dict[str, dict] = {}
        for pid, state in sd["state"].items():
            name = names.get(pid, f"p{pid}")
            stats[name] = {}
            full[name] = {}
            for key, value in state.items():
                if isinstance(value, np.ndarray):
                    value = np.asarray(value)
                elif hasattr(value, "detach"):
                    value = param_numpy(value)
                else:
                    stats[name][key] = {"value": int(value)}
                    continue
                stats[name][key] = tensor_stats(value)
                full[name][key] = value
        return stats, full

    # ------------------------------------------------------------------ Epoch
    def record_epoch(self, *, epoch: int, history: dict, val_logits: np.ndarray,
                     val_probs: np.ndarray, y_val: np.ndarray, y_pred: np.ndarray,
                     confusion_matrix: np.ndarray, optimizer, params_after: dict,
                     epoch_seconds: float, grad_norm_global: float | None,
                     param_norm_global: float | None,
                     update_norm_global: float | None,
                     is_best: bool) -> None:
        validation = {
            "logits": val_logits, "probs": val_probs, "y_true": y_val,
            "y_pred": y_pred, "confusion_matrix": confusion_matrix,
        }
        opt_full = self._optimizer_payload(optimizer)[1]
        self._safe(self.store.write_epoch, epoch, history=history,
                   validation=validation, optimizer_full=opt_full,
                   final_params_after=params_after,
                   extra={"is_best": bool(is_best),
                          "epoch_seconds": float(epoch_seconds),
                          "batch_order_sha256": self._epoch_batch_hasher.hexdigest(),
                          "batch_loss_sha256": self._epoch_loss_hasher.hexdigest()})
        self._safe(self.store.end_epoch, epoch)

        self._history_rows.append({
            **{k: history[k] for k in ("epoch", "train_loss", "train_accuracy",
                                       "val_loss", "val_accuracy", "lr")},
            "epoch_seconds": float(epoch_seconds),
            "grad_norm_global": grad_norm_global,
            "param_norm_global": param_norm_global,
            "update_norm_global": update_norm_global,
            "recording_enabled": int(self.enabled),
        })
        with open(self._history_csv_path, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow([
                epoch, history["train_loss"], history["train_accuracy"],
                history["val_loss"], history["val_accuracy"], history["lr"],
                float(epoch_seconds), grad_norm_global, param_norm_global,
                update_norm_global, int(self.enabled),
            ])

        self._fingerprint["epochs"].append({
            "epoch": int(epoch),
            "n_batches": int(self._epoch_batch_count),
            "batch_content_sha256": self._epoch_batch_hasher.hexdigest(),
            "batch_loss_sha256": self._epoch_loss_hasher.hexdigest(),
            "train_loss": float(history["train_loss"]),
            "train_accuracy": float(history["train_accuracy"]),
            "val_loss": float(history["val_loss"]),
            "val_accuracy": float(history["val_accuracy"]),
        })

        self._safe(self.save_checkpoint, epoch, params_after, optimizer, history,
                   is_best=is_best)

    # ------------------------------------------------------------------ 检查点
    def save_checkpoint(self, epoch: int, params: dict, optimizer, history: dict,
                        *, is_best: bool = False) -> Path:
        ckpt_dir = ensure_dir(self.exp_dir / "checkpoints")
        path = ckpt_dir / f"epoch_{epoch:04d}.npz"
        opt_full = self._optimizer_payload(optimizer)[1]
        arrays = {f"model_{name}": value for name, value in params.items()}
        for name, states in opt_full.items():
            for key, value in states.items():
                if isinstance(value, np.ndarray):
                    arrays[f"optimizer_{key}_{name}"] = value
        np.savez_compressed(path, **arrays)
        info = {
            "epoch": int(epoch),
            "is_best": bool(is_best),
            "size_bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
            "created_at": now_iso(),
            "history": history,
            "source": "directly_recorded_checkpoint_at_epoch_end",
        }
        write_json(path.with_suffix(".json"), info)
        return path

    # ------------------------------------------------------------------ 测试
    def record_test(self, test: dict) -> None:
        self._safe(self.store.write_test_evaluation, test)

    # ------------------------------------------------------------------ 结束
    def finish(self, *, best_state: dict, best_epoch: int, best_val_loss: float,
               history: list[dict], test_metrics: dict, config: dict,
               error: BaseException | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._batch_csv_file is not None:
                self._batch_csv_file.flush()
                self._batch_csv_file.close()
                self._batch_csv_file = None
        except Exception:
            self.log.exception("关闭 batch CSV 失败")

        best_np = state_to_numpy(best_state)
        self._fingerprint["best_state"] = {
            name: {"shape": list(arr.shape), "sha256": sha256_array(arr)}
            for name, arr in best_np.items()
        }
        self._fingerprint["history"] = {
            "n_epochs": len(history),
            "sha256": sha256_array(np.asarray([
                [h["train_loss"], h["train_accuracy"], h["val_loss"], h["val_accuracy"]]
                for h in history], dtype=np.float64)),
        }
        self._fingerprint["finished_at"] = now_iso()
        self._fingerprint["recording_complete"] = bool(self.enabled and not self.store.disabled)

        try:
            self._save_final_artifacts(best_state=best_state, best_epoch=best_epoch,
                                       best_val_loss=best_val_loss, config=config,
                                       test_metrics=test_metrics)
        except Exception as exc:
            self.add_anomaly("final_model_save_failure", str(exc), exc=exc,
                             severity="critical")

        if error is not None:
            self.add_anomaly("training_interrupted", str(error), exc=error,
                             severity="critical")

        write_json(self.exp_dir / "verification" / "recorded_fingerprint.json",
                   self._fingerprint)
        self._safe(write_json, self.exp_dir / "fingerprint.json", self._fingerprint)
        self._safe(self.store.finalize, complete=bool(self.enabled and not self.store.disabled),
                   extra={"best_epoch": int(best_epoch), "best_val_loss": float(best_val_loss),
                          "truncated": self._truncated})
        self._flush_anomaly_report()
        self.log.info("记录器结束。HDF5=%s，异常=%d",
                      format_bytes(self.store.total_bytes()), len(self.anomalies))

    def _save_final_artifacts(self, *, best_state: dict, best_epoch: int,
                              best_val_loss: float, config: dict,
                              test_metrics: dict) -> None:
        import torch
        from tensor_storage import inspect_volumes  # noqa: F401  (便于未来恢复)

        final_dir = ensure_dir(self.exp_dir / "final_model")
        state_np = state_to_numpy(best_state)
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in best_state.items()},
                    "config": config}, final_dir / "best_model.pth")
        torch.save({k: v.detach().cpu() for k, v in best_state.items()},
                   final_dir / "best_model_state.pt")
        np.savez_compressed(final_dir / "best_model_weights.npz", **state_np)
        np.savez_compressed(final_dir / "normalization.npz",
                            mean=self._normalization["mean"],
                            std=self._normalization["std"])

        # 使用原始项目的导出函数，保证与旧模型格式一致（只写新目录）
        try:
            from train_mlp import export_weights_header
            export_weights_header(
                final_dir / "model_weights.h",
                {k: v.detach().cpu() for k, v in best_state.items()},
                self._normalization["mean"], self._normalization["std"], config["hidden_dim"],
            )
            W1 = state_np["fc1.weight"]
            b1 = state_np["fc1.bias"]
            W2 = state_np["fc2.weight"]
            b2 = state_np["fc2.bias"]
            mean = self._normalization["mean"]
            std = self._normalization["std"]
            W1_folded = (W1 / std[None, :]).astype(np.float32)
            b1_folded = (b1 - (W1 * mean[None, :] / std[None, :]).sum(axis=1)).astype(np.float32)
            np.savez_compressed(final_dir / "model_folded.npz",
                                W1_folded=W1_folded, b1_folded=b1_folded,
                                W2=W2.astype(np.float32), b2=b2.astype(np.float32))
        except Exception as exc:
            self.add_anomaly("export_failure", str(exc), exc=exc)

        np.savez_compressed(
            final_dir / "test_predictions.npz",
            y_true=test_metrics["y_true"], y_pred=test_metrics["y_pred"],
            logits=test_metrics["logits"], probs=test_metrics["probs"],
        )
        import pandas as pd
        pd.DataFrame({
            "y_true": test_metrics["y_true"],
            "y_pred": test_metrics["y_pred"],
            "confidence": test_metrics["probs"].max(axis=1),
            "logit_margin": (np.sort(test_metrics["logits"], axis=1)[:, -1]
                             - np.sort(test_metrics["logits"], axis=1)[:, -2]),
        }).to_csv(final_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

        metrics = {
            "experiment": self.exp_dir.name,
            "best_epoch": int(best_epoch),
            "best_val_loss": float(best_val_loss),
            "test": {k: v for k, v in test_metrics.items()
                     if k not in ("logits", "probs", "y_true", "y_pred")},
            "test_accuracy": float(test_metrics["accuracy"]),
            "config": config,
            "source": "directly_recorded_at_end_of_training",
        }
        write_json(final_dir / "metrics.json", metrics)
        self.log.info("最终模型已保存到 %s", final_dir)

    # 由 training_audit 注入归一化参数（避免重复读取）
    def set_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        self._normalization = {"mean": np.asarray(mean, dtype=np.float32),
                               "std": np.asarray(std, dtype=np.float32)}