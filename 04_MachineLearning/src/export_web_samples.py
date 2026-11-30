# -*- coding: utf-8 -*-
"""从测试集中随机抽取样本，导出给网页监控台使用。

生成文件：
    02_Python_Monitor/samples/test_samples.json

每条样本包含：
    row        原始 CSV 行号
    label      真实类别 0~6
    name       中文类别名
    values     600 个原始电压值（0~701）
"""

from pathlib import Path
import json
import sys

import numpy as np
import torch
import torch.nn as nn

# 项目根目录
BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))

from labels import CLASS_NAMES_CN  # noqa: E402


class TinyMLP(nn.Module):
    """与训练脚本一致的 600 -> 16 -> 7 网络。"""

    def __init__(self, input_dim=600, hidden_dim=16, output_dim=7):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def main():
    print("=" * 45)
    print("        导出网页测试样本")
    print("=" * 45)

    data = np.load(BASE_DIR / "data" / "seven_class_int16.npz")
    split = np.load(BASE_DIR / "data" / "split.npz")

    X = data["X"]
    y = data["y"]
    test_idx = split["test_idx"]

    # 加载训练好的 Tiny MLP，给网页一个“PC 预测”参考
    ckpt = torch.load(BASE_DIR / "models" / "best_model.pth",
                      map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = TinyMLP(cfg["input_dim"], cfg["hidden_dim"], cfg["output_dim"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    norm = np.load(BASE_DIR / "models" / "normalization.npz")
    mean = norm["mean"].astype(np.float32)
    std = norm["std"].astype(np.float32)

    def predict(values):
        """对 600 维原始值做一次 PC 端推理。"""
        x = ((np.asarray(values, dtype=np.float32) - mean) / std).astype(np.float32)
        with torch.no_grad():
            logits = model(torch.from_numpy(x[None, :])).numpy()[0]

        m = logits.max()
        lse = np.log(np.exp(logits - m).sum()) + m
        probs = np.exp(logits - lse)
        pred = int(probs.argmax())
        pmax = float(probs[pred]) * 100.0
        energy = float(-lse)

        if pmax / 100.0 < 0.90 or energy > -6.0:
            status = "CHECK"
        elif pred == 0:
            status = "NORMAL"
        else:
            status = "FAULT"

        return pred, pmax, energy, status

    # 每个类别取 10 条，再额外随机取 30 条
    rng = np.random.default_rng(20261130)
    chosen = []

    for label in range(7):
        candidates = test_idx[y[test_idx] == label]
        picked = rng.choice(candidates, size=10, replace=False)
        chosen.extend(int(i) for i in picked)

    extra = rng.choice(test_idx, size=30, replace=False)
    chosen.extend(int(i) for i in extra)

    # 去重并保持顺序
    chosen = list(dict.fromkeys(chosen))

    samples = []
    for row in chosen:
        values = [int(v) for v in X[row]]
        pc_pred, pc_pmax, pc_energy, pc_status = predict(values)
        samples.append({
            "row": int(row),
            "label": int(y[row]),
            "name": CLASS_NAMES_CN[int(y[row])],
            "values": values,
            "pc_pred": pc_pred,
            "pc_name": CLASS_NAMES_CN[pc_pred],
            "pc_pmax": round(pc_pmax, 3),
            "pc_energy": round(pc_energy, 3),
            "pc_status": pc_status,
            "pc_correct": bool(pc_pred == int(y[row])),
        })

    out_dir = BASE_DIR.parent / "02_Python_Monitor" / "samples"
    if not out_dir.parent.exists():
        out_dir = BASE_DIR / "pc_app" / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "test_samples.json"

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "source": "data/seven_class_int16.npz",
            "note": "数据集测试集抽样，不是现场采集；类别名按论文 Table 2 推定",
            "count": len(samples),
            "samples": samples,
        }, f, ensure_ascii=False, separators=(",", ":"))

    print(f"样本数量：{len(samples)}")
    print(f"输出文件：{out_file}")
    print(f"文件大小：{out_file.stat().st_size / 1024:.1f} KB")
    print("=" * 45)


if __name__ == "__main__":
    main()