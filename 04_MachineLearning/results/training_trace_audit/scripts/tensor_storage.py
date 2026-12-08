# -*- coding: utf-8 -*-
"""HDF5 张量存储层。

设计要点
--------
* 主文件 training_trace.h5 保存元数据、数据集副本、初始参数、测试评估；
* 默认按 Epoch 分卷：trace/epoch_XXXX.h5，主文件用 ExternalLink 链接；
* 大数组使用 gzip 压缩 + chunk；
* 每写 N 个 batch flush 一次；
* 每个数据组写入 source 属性，明确“直接采集 / 可重建 / 派生”；
* 预算超限或磁盘不足时抛出异常，由上层停止记录（训练继续），不会静默丢数据。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from common import (
    AUDIT_FORMAT,
    RECORDER_VERSION,
    ensure_dir,
    format_bytes,
    now_iso,
    sha256_file,
    tensor_stats,
    write_json,
)


class StorageBudgetExceeded(RuntimeError):
    """记录预算或磁盘空间不足。"""


class TraceStore:
    def __init__(self, experiment_dir: str | Path, recording_cfg: dict, logger,
                 anomaly_cb=None):
        self.exp_dir = ensure_dir(experiment_dir)
        self.trace_dir = ensure_dir(self.exp_dir / "trace")
        self.cfg = dict(recording_cfg or {})
        self.log = logger
        self.anomaly_cb = anomaly_cb or (lambda *a, **k: None)

        self.per_epoch = str(self.cfg.get("volume_mode", "per_epoch")) == "per_epoch"
        self.compression = self.cfg.get("compression", "gzip")
        self.comp_level = int(self.cfg.get("compression_level", 4))
        self.compress_min_bytes = int(self.cfg.get("compress_min_bytes", 512))
        self.max_bytes = int(self.cfg.get("max_record_bytes", 3_000_000_000))
        self.min_free = int(self.cfg.get("min_free_bytes", 1_200_000_000))
        self.flush_every = max(1, int(self.cfg.get("flush_every_batches", 20)))
        self.disk_check_every = max(1, int(self.cfg.get("disk_check_every_batches", 50)))

        self.master_path = self.exp_dir / "training_trace.h5"
        self._master = h5py.File(self.master_path, "w", libver="latest")
        self._master.attrs["format"] = AUDIT_FORMAT
        self._master.attrs["recorder_version"] = RECORDER_VERSION
        self._master.attrs["created_at"] = now_iso()
        self._master.attrs["complete"] = False
        self._master.attrs["disabled"] = False

        self._epoch_file: h5py.File | None = None
        self._epoch_group: h5py.Group | None = None
        self._epoch: int | None = None
        self._batches_in_epoch = 0
        self._disabled = False
        self._disabled_reason: str | None = None
        self._volume_hashes: dict[str, dict] = {}
        self._closed = False
        self._last_budget_check = 0
        self._prev_batch_group: h5py.Group | None = None
        self._last_params_after: dict[str, np.ndarray] | None = None

    # ------------------------------------------------------------------ 基础
    @property
    def disabled(self) -> bool:
        return self._disabled

    def _write_array(self, group: h5py.Group, name: str, arr: np.ndarray,
                     *, compress: bool | None = None) -> h5py.Dataset:
        a = np.ascontiguousarray(arr)
        use_compress = compress
        if use_compress is None:
            use_compress = (self.compression == "gzip"
                            and a.size * a.itemsize >= self.compress_min_bytes)
        kwargs: dict[str, Any] = {}
        if use_compress:
            kwargs = {
                "compression": "gzip",
                "compression_opts": self.comp_level,
                "shuffle": True,
                "chunks": True,
            }
        return group.create_dataset(name, data=a, **kwargs)

    def _write_stats(self, group: h5py.Group, stats: dict) -> None:
        for key, value in stats.items():
            if isinstance(value, list) or isinstance(value, tuple):
                group.attrs[key] = np.asarray(value)
            elif value is None:
                group.attrs[key] = "null"
            else:
                group.attrs[key] = value

    def _volume_path(self, epoch: int) -> Path:
        return self.trace_dir / f"epoch_{epoch:04d}.h5"

    def _file_bytes(self, path: Path) -> int:
        try:
            return int(path.stat().st_size)
        except FileNotFoundError:
            return 0

    def total_bytes(self) -> int:
        total = self._file_bytes(self.master_path)
        for p in self.trace_dir.glob("epoch_*.h5"):
            total += self._file_bytes(p)
        return total

    def free_bytes(self) -> int:
        return int(shutil.disk_usage(self.exp_dir).free)

    def check_budget(self, *, force: bool = False) -> None:
        if self._disabled:
            raise StorageBudgetExceeded(self._disabled_reason or "recording disabled")
        if not force and self._batches_in_epoch - self._last_budget_check < self.disk_check_every:
            return
        self._last_budget_check = self._batches_in_epoch
        used = self.total_bytes()
        free = self.free_bytes()
        if used > self.max_bytes:
            raise StorageBudgetExceeded(
                f"记录体积 {format_bytes(used)} 超过上限 {format_bytes(self.max_bytes)}")
        if free < self.min_free:
            raise StorageBudgetExceeded(
                f"磁盘剩余 {format_bytes(free)} 低于阈值 {format_bytes(self.min_free)}")

    # ------------------------------------------------------------------ 全局
    def write_global(self, *, dataset: dict, normalization: dict,
                     initial_state: dict, dataset_meta: dict) -> None:
        m = self._master

        meta = m.create_group("meta")
        meta.attrs["recorder_version"] = RECORDER_VERSION
        meta.attrs["format"] = AUDIT_FORMAT
        meta.attrs["created_at"] = now_iso()
        for key, value in dataset_meta.items():
            if isinstance(value, (str, int, float, bool)):
                meta.attrs[key] = value
            else:
                meta.attrs[key] = json.dumps(value, ensure_ascii=False)

        ds = m.create_group("dataset")
        X = dataset["X_int16"]
        self._write_array(ds, "X_int16", X)
        ds["X_int16"].attrs["source"] = "directly_copied_from_original_dataset_npz"
        ds["X_int16"].attrs["meaning"] = "raw feature matrix; rows x 600; int16"
        self._write_array(ds, "y", dataset["y"])
        ds["y"].attrs["source"] = "directly_copied_from_original_dataset_npz"
        self._write_array(ds, "train_idx", dataset["train_idx"])
        self._write_array(ds, "test_idx", dataset["test_idx"])
        self._write_array(ds, "train_subset_idx", dataset["train_subset_idx"])
        self._write_array(ds, "val_subset_idx", dataset["val_subset_idx"])
        ds.attrs["source"] = "directly_copied_from_original_data_loader"
        ds.attrs["note"] = ("train_subset_idx / val_subset_idx 是训练子集和验证集在 28000 行"
                            "原始数据中的全局行号，用于精确重建每个 batch 的输入。")

        norm = m.create_group("normalization")
        self._write_array(norm, "mean", normalization["mean"])
        self._write_array(norm, "std", normalization["std"])
        norm.attrs["source"] = "directly_recorded_from_training_script"
        norm.attrs["formula"] = "x_norm = (x_raw - mean) / std"
        norm.attrs["computed_from"] = "training split only (val/test excluded)"

        init = m.create_group("initial_parameters")
        for name in ("W1", "b1", "W2", "b2"):
            self._write_array(init, name, initial_state[name])
        init.attrs["source"] = "directly_recorded_before_first_optimizer_step"
        m.flush()
        self.log.info("HDF5 全局数据写入完成: %s (%s)", self.master_path,
                      format_bytes(self._file_bytes(self.master_path)))

    # ------------------------------------------------------------------ Epoch
    def start_epoch(self, epoch: int) -> None:
        self.check_budget(force=True)
        if self.per_epoch:
            path = self._volume_path(epoch)
            self._epoch_file = h5py.File(path, "w", libver="latest")
            root = self._epoch_file.create_group(f"epoch_{epoch:04d}")
        else:
            self._epoch_file = None
            root = self._master.create_group(f"epoch_{epoch:04d}")
        root.attrs["epoch"] = int(epoch)
        root.attrs["started_at"] = now_iso()
        root.attrs["source"] = "directly_recorded_during_training"
        self._epoch_group = root
        self._epoch = int(epoch)
        self._batches_in_epoch = 0
        self._last_budget_check = 0
        self._prev_batch_group = None
        self._last_params_after = None

    def _require_epoch(self) -> h5py.Group:
        if self._epoch_group is None:
            raise RuntimeError("start_epoch() has not been called")
        return self._epoch_group

    def write_batch(self, epoch: int, batch_idx: int, payload: dict) -> None:
        root = self._require_epoch()
        bg = root.create_group(f"batch_{batch_idx:04d}")
        bg.attrs["epoch"] = int(epoch)
        bg.attrs["batch"] = int(batch_idx)
        bg.attrs["n_samples"] = int(payload["n_samples"])
        bg.attrs["recorded_at"] = now_iso()
        bg.attrs["source"] = "directly_recorded_during_training"
        self._link_previous_after(batch_idx)

        fw = bg.create_group("forward")
        fw.attrs["source"] = "directly_recorded_from_forward_hooks"
        if payload["forward"].get("X") is not None:
            self._write_array(fw, "X", payload["forward"]["X"])
            fw.attrs["X_source"] = "directly_recorded_input_batch"
        else:
            fw.attrs["X_source"] = "reconstructable_from_dataset_X_int16_and_normalization"
        self._write_array(fw, "sample_index", payload["forward"]["sample_index"])
        fw["sample_index"].attrs["source"] = "directly_recorded_from_indexed_dataset"
        fw["sample_index"].attrs["meaning"] = "global row index in the 28000-row dataset"
        for name in ("Z1", "H1", "logits"):
            self._write_array(fw, name, payload["forward"][name])
        self._write_array(fw, "y_true", payload["forward"]["y_true"])
        self._write_array(fw, "y_pred", payload["forward"]["y_pred"])

        ls = bg.create_group("loss")
        ls.attrs["mean_loss"] = float(payload["loss"]["mean"])
        ls.attrs["loss_function"] = "torch.nn.CrossEntropyLoss (mean over batch)"
        ls.attrs["source"] = "directly_recorded_batch_loss; sample_loss uses reduction=none on the same logits"
        self._write_array(ls, "sample_loss", payload["loss"]["sample"])
        self._write_array(ls, "correct", payload["loss"]["correct"])

        bw = bg.create_group("backward")
        bw.attrs["source"] = "directly_recorded_gradients_after_loss_backward"
        for name in ("dW1", "db1", "dW2", "db2", "dH1", "dZ1"):
            self._write_array(bw, name, payload["backward"][name])
        stats_g = bw.create_group("stats")
        stats_g.attrs["source"] = "derived_summary_of_directly_recorded_gradients"
        for name, st in payload["backward"]["stats"].items():
            sg = stats_g.create_group(name)
            self._write_stats(sg, st)

        pu = bg.create_group("parameter_update")
        pu.attrs["source"] = "directly_recorded_before_and_after_optimizer_step"
        pu.attrs["optimizer"] = "torch.optim.Adam"
        pu.attrs["lr"] = float(payload["parameter_update"]["lr"])
        before = pu.create_group("before")
        after = pu.create_group("after")
        for name in ("W1", "b1", "W2", "b2"):
            self._write_array(before, name, payload["parameter_update"]["before"][name])
        # after 不重复写 W1（占体积 99%）：下一 batch 的 before 与它逐位相同，
        # 在写入下一 batch 时创建 HDF5 SoftLink；最后一个 batch 在 write_epoch 中直接写入。
        after.attrs["storage"] = "soft_link_or_last_batch_direct"
        after.attrs["source"] = ("exact_same_in_memory_tensor_as_next_batch_before; "
                                 "last batch is directly recorded")
        self._prev_batch_group = bg
        self._last_params_after = payload["parameter_update"]["after"]
        ustats = pu.create_group("update_stats")
        ustats.attrs["definition"] = "after - before (per parameter tensor)"
        for name, st in payload["parameter_update"]["update_stats"].items():
            sg = ustats.create_group(name)
            self._write_stats(sg, st)
        norm_before = pu.create_group("norm_before")
        norm_after = pu.create_group("norm_after")
        for name in ("W1", "b1", "W2", "b2"):
            self._write_stats(norm_before.create_group(name),
                              payload["parameter_update"]["norm_before"][name])
            self._write_stats(norm_after.create_group(name),
                              payload["parameter_update"]["norm_after"][name])

        opt = bg.create_group("optimizer_state")
        opt.attrs["optimizer"] = "Adam(lr, betas=(0.9,0.999), eps=1e-8, weight_decay)"
        opt.attrs["step"] = int(payload["optimizer_state"]["step"])
        opt.attrs["source"] = "directly_read_from_optimizer_state_dict_after_step"
        ostats = opt.create_group("stats")
        for name, st in payload["optimizer_state"]["stats"].items():
            sg = ostats.create_group(name)
            for state_name, values in st.items():
                self._write_stats(sg.create_group(state_name), values)
        full = payload["optimizer_state"].get("full")
        if full:
            fg = opt.create_group("full")
            fg.attrs["source"] = "directly_copied_full_optimizer_tensors"
            for name, states in full.items():
                for state_name, arr in states.items():
                    self._write_array(fg, f"{state_name}_{name}", arr)

        self._batches_in_epoch += 1
        if self._batches_in_epoch % self.flush_every == 0:
            self.flush()
        self.check_budget()

    def _link_previous_after(self, current_batch_idx: int) -> None:
        """上一 batch 的 after 与当前 batch 的 before 逐位相同，用软链接去重。"""
        pg = self._prev_batch_group
        if pg is None:
            return
        after = pg["parameter_update/after"]
        rel = f"/epoch_{int(self._epoch):04d}/batch_{current_batch_idx:04d}/parameter_update/before"
        for name in ("W1", "b1", "W2", "b2"):
            if name not in after:
                after[name] = h5py.SoftLink(f"{rel}/{name}")
        after.attrs["storage"] = "soft_link_to_next_batch_before"
        after.attrs["equality"] = "bitwise_identical (same in-memory tensor, no arithmetic)"

    def _finalize_last_after(self, params_after: dict | None) -> None:
        pg = self._prev_batch_group
        if pg is None or params_after is None:
            return
        after = pg["parameter_update/after"]
        for name in ("W1", "b1", "W2", "b2"):
            if name not in after:
                self._write_array(after, name, params_after[name])
        after.attrs["storage"] = "directly_recorded_last_batch_after"
        after.attrs["source"] = "directly_recorded_before_and_after_optimizer_step"

    def write_epoch(self, epoch: int, *, history: dict, validation: dict,
                    optimizer_full: dict, final_params_after: dict | None = None,
                    extra: dict | None = None) -> None:
        self._finalize_last_after(final_params_after)
        root = self._require_epoch()
        root.attrs["finished_at"] = now_iso()
        root.attrs["n_batches"] = int(self._batches_in_epoch)
        for key in ("train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr"):
            if key in history:
                root.attrs[key] = float(history[key])
        for key, value in (extra or {}).items():
            if isinstance(value, (str, int, float, bool)):
                root.attrs[key] = value
            else:
                root.attrs[key] = json.dumps(value, ensure_ascii=False)

        vg = root.create_group("validation")
        vg.attrs["source"] = "directly_recorded_forward_pass_on_validation_split"
        for name in ("logits", "probs", "y_true", "y_pred"):
            self._write_array(vg, name, validation[name])
        self._write_array(vg, "confusion_matrix", validation["confusion_matrix"])

        og = root.create_group("optimizer_state_at_epoch_end")
        og.attrs["source"] = "directly_copied_full_optimizer_state_at_epoch_boundary"
        for name, states in optimizer_full.items():
            for state_name, arr in states.items():
                if isinstance(arr, np.ndarray):
                    self._write_array(og, f"{state_name}_{name}", arr)
                else:
                    og.attrs[f"{state_name}_{name}"] = int(arr)

    def end_epoch(self, epoch: int) -> None:
        if self.per_epoch and self._epoch_file is not None:
            path = self._volume_path(epoch)
            self._epoch_file.flush()
            self._epoch_file.close()
            self._epoch_file = None
            rel = f"trace/{path.name}"
            link_name = f"epoch_{epoch:04d}"
            if link_name in self._master:
                del self._master[link_name]
            self._master[link_name] = h5py.ExternalLink(rel, f"/{link_name}")
            self._master.flush()
            self._volume_hashes[path.name] = {
                "size_bytes": self._file_bytes(path),
                "sha256": sha256_file(path),
            }
            self.log.info("Epoch %d HDF5 分卷完成: %s (%s)", epoch, path.name,
                          format_bytes(self._file_bytes(path)))
        else:
            self._master.flush()
        self._epoch_group = None
        self._epoch = None
        self._prev_batch_group = None
        self._last_params_after = None

    def flush(self) -> None:
        if self._epoch_file is not None:
            self._epoch_file.flush()
        self._master.flush()

    # ------------------------------------------------------------------ 测试
    def write_test_evaluation(self, test: dict) -> None:
        g = self._master.create_group("test_evaluation")
        g.attrs["source"] = "directly_recorded_forward_pass_on_official_test_split"
        g.attrs["n_samples"] = int(len(test["y_true"]))
        for name in ("logits", "probs", "y_true", "y_pred"):
            self._write_array(g, name, test[name])
        self._write_array(g, "confusion_matrix", test["confusion_matrix"])
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            g.attrs[key] = float(test[key])
        self._master.flush()

    # ------------------------------------------------------------------ 结束
    def finalize(self, *, complete: bool, extra: dict | None = None) -> None:
        if self._closed:
            return
        if self._epoch_file is not None:
            try:
                self._finalize_last_after(self._last_params_after)
            except Exception:
                pass
            try:
                self._epoch_file.flush()
                self._epoch_file.close()
            finally:
                self._epoch_file = None
        self._master.attrs["complete"] = bool(complete)
        self._master.attrs["disabled"] = bool(self._disabled)
        self._master.attrs["finished_at"] = now_iso()
        self._master.attrs["total_bytes"] = int(self.total_bytes())
        if self._disabled_reason:
            self._master.attrs["disabled_reason"] = self._disabled_reason
        if extra:
            for key, value in extra.items():
                self._master.attrs[key] = value
        self._master.flush()
        self._master.close()
        self._closed = True
        index = {
            "master": {
                "name": self.master_path.name,
                "size_bytes": self._file_bytes(self.master_path),
                "sha256": sha256_file(self.master_path),
            },
            "volumes": self._volume_hashes,
            "volume_mode": "per_epoch" if self.per_epoch else "single_file",
            "total_bytes": int(self.total_bytes()),
            "complete": bool(complete),
            "disabled": bool(self._disabled),
            "finished_at": now_iso(),
        }
        write_json(self.exp_dir / "trace_index.json", index)

    def disable(self, reason: str) -> None:
        """停止记录但保留已写入的数据；由上层捕获，训练继续。"""
        if self._disabled:
            return
        self._disabled = True
        self._disabled_reason = reason
        self.log.error("记录器已停止: %s", reason)
        try:
            if self._epoch_file is not None:
                try:
                    self._finalize_last_after(self._last_params_after)
                except Exception:
                    pass
                self._epoch_file.flush()
                self._epoch_file.close()
                self._epoch_file = None
            self._master.attrs["disabled"] = True
            self._master.attrs["complete"] = False
            self._master.attrs["disabled_reason"] = reason
            self._master.flush()
        except Exception:
            self.log.exception("停止记录器时关闭 HDF5 失败")


# ---------------------------------------------------------------------- 恢复
def inspect_volumes(experiment_dir: str | Path) -> dict:
    """检查分卷是否可读，供异常退出后的恢复/审计使用。"""
    exp = Path(experiment_dir)
    trace_dir = exp / "trace"
    volumes = []
    for p in sorted(trace_dir.glob("epoch_*.h5")):
        entry = {"file": p.name, "size_bytes": p.stat().st_size,
                 "sha256": sha256_file(p)}
        try:
            with h5py.File(p, "r") as f:
                names = [k for k in f.keys() if k.startswith("epoch_")]
                entry["readable"] = True
                entry["epoch_groups"] = names
                entry["complete_attrs"] = bool(f[names[0]].attrs.get("finished_at")) if names else False
                entry["n_batches"] = int(f[names[0]].attrs.get("n_batches", -1)) if names else -1
        except Exception as exc:
            entry["readable"] = False
            entry["error"] = f"{exc.__class__.__name__}: {exc}"
        volumes.append(entry)
    return {"experiment": str(exp), "volumes": volumes, "checked_at": now_iso()}


def repair_master(experiment_dir: str | Path) -> dict:
    """为可读的分卷重建主文件中的外部链接（不修改分卷本身）。"""
    exp = Path(experiment_dir)
    master_path = exp / "training_trace.h5"
    info = inspect_volumes(exp)
    repaired = []
    if not master_path.exists():
        return {"error": "master file missing", "volumes": info["volumes"]}
    with h5py.File(master_path, "a") as m:
        for v in info["volumes"]:
            if not v.get("readable") or not v.get("epoch_groups"):
                continue
            name = v["epoch_groups"][0]
            rel = f"trace/{v['file']}"
            if name in m:
                del m[name]
            m[name] = h5py.ExternalLink(rel, f"/{name}")
            repaired.append(name)
        m.attrs["repaired_at"] = now_iso()
        m.attrs["repaired_links"] = len(repaired)
    # 恢复操作会改写 master 的链接属性，需要同步更新 trace_index 的 master 哈希
    index_path = exp / "trace_index.json"
    if index_path.exists():
        try:
            with open(index_path, "r", encoding="utf-8") as f:
                index = json.load(f)
            index.setdefault("master", {})
            index["master"]["size_bytes"] = int(master_path.stat().st_size)
            index["master"]["sha256"] = sha256_file(master_path)
            index["repaired_at"] = now_iso()
            with open(index_path, "w", encoding="utf-8") as f:
                json.dump(index, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
    return {"repaired_links": repaired, "volumes": info["volumes"]}


def last_written_position(experiment_dir: str | Path) -> dict:
    """返回最后一个可读 batch，用于恢复说明。"""
    exp = Path(experiment_dir)
    out = {"epoch": None, "batch": None}
    for p in sorted((exp / "trace").glob("epoch_*.h5")):
        try:
            with h5py.File(p, "r") as f:
                egroup = f[[k for k in f.keys() if k.startswith("epoch_")][0]]
                batches = sorted([k for k in egroup.keys() if k.startswith("batch_")])
                if batches:
                    out = {"epoch": int(egroup.attrs["epoch"]), "batch": len(batches),
                           "file": p.name, "last_batch": batches[-1]}
        except Exception:
            break
    return out