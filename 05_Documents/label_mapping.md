# 标签映射说明（PROVISIONAL / 推定，待验证）

> 状态：**推定**。当前训练脚本按本文件的映射运行，但报告中必须保留“待验证”标记。

---

## 1. 结论

本项目的 7 类标签按以下方式恢复：

| 块编号 | 行范围（训练） | 行范围（测试） | 论文 Table 2 名称 | 中文名称 | 状态 |
|---:|---|---|---|---|---|
| 0 | 0–2499 | 17500–18999 | Healthy state | 正常状态 | 推定 |
| 1 | 2500–4999 | 19000–20499 | Poor tuning unit | 调谐单元不良 | 推定 |
| 2 | 5000–7499 | 20500–21999 | Broken rail | 断轨 | 推定 |
| 3 | 7500–9999 | 22000–23499 | Poor mechanical insulation joint | 机械绝缘节不良 | 推定 |
| 4 | 10000–12499 | 23500–24999 | Poor attenuator | 衰耗器不良 | 推定 |
| 5 | 12500–14999 | 25000–26499 | Fault of first capacitor at sending end | 发送端第一个电容故障 | 推定 |
| 6 | 15000–17499 | 26500–27999 | Fault of third capacitor at receiving end | 接收端第三个电容故障 | 推定 |

训练集 17,500 条（每类 2,500），测试集 10,500 条（每类 1,500）。

---

## 2. 支持该映射的证据

1. **块大小完全吻合论文 Table 2**：论文明确写每类训练 2,500、测试 1,500；CSV 的统计跳变恰好出现在 2,500 和 1,500 的整数倍位置。
2. **测试块与训练块一一对应**：用训练集 7 个类均值作为质心，每个测试块都精确匹配同编号训练块（质心距离约 0.016，远小于到其他类）。
3. **类间相似性与论文混淆矩阵方向一致**：CSV 中类 5 与类 6 的质心距离最近（约 1.13），类 1/5/6 相对接近；论文说故障 1、5、6 的原始波形相似、容易混淆。
4. **Figshare 描述与 7 类一致**：页面说明 “Voltage data of ZPW-2000A track circuit in normal state and six faults”，即 1 正常 + 6 故障。

---

## 3. 不能证明的地方

1. **CSV 没有标签列**。上述映射不是从 CSV 的某一列读出来的，而是从行序分块 + 论文顺序推定的。
2. **Figshare 页面没有提供类别顺序文件**。页面只有一句描述和 CC BY 4.0 许可证，没有 label map、没有采集说明、没有通道排列。
3. **块 3 是否一定是“机械绝缘节不良”、块 5 是否一定是“发送端第一个电容故障”，无法从数据本身证明**。我们只能证明 7 个块在统计上截然不同，不能证明每个块的物理故障名称。
4. **论文没有公开代码/随机种子/标签文件**，无法用作者实现交叉验证。

因此，任何课程报告、答辩 PPT、论文中的表述都应写成：

> “类别名称按 Tao et al. (2024) Table 2 的顺序推定；块边界与每类样本数同论文一致，但故障名称映射尚未得到独立验证。”

不要写成“已确认”“已核实”“标签就是……”。

---

## 4. 对实验的影响

- 如果映射顺序错了，**7 分类的准确率、混淆矩阵仍然成立**（因为分类器学的是 7 个统计块），但**每个类别名称的解释会错**。
- 对嵌入式部署没有影响：C 代码只需要输出 0–6 的编号；显示屏上的类别名称来自同一张映射表。
- 对三色灯逻辑影响很小：绿灯/红灯只依赖“是否正常类”，如果块 0 的顺序错了，绿灯/红灯的语义就会错。因此上板演示前，至少要通过外部证据确认**块 0 是正常状态**。目前块 0 的波形最平稳、零值区段最短，符合“正常”的直觉，但这仍是推断。

---

## 5. 如何更新映射

只需修改 `src/labels.py` 中的：

```python
CLASS_NAMES_EN = [...]
CLASS_NAMES_CN = [...]
LABEL_MAPPING_STATUS = "provisional"  # 确认后改为 "verified"
LABEL_MAPPING_SOURCE = "..."
```

训练脚本、C 头文件、显示屏名称都会从这个文件读取，不需要改模型代码。

如果获得外部标签文件（例如 Figshare 的补充文件、作者代码中的 `label_map.json`），应：

1. 把外部文件放入 `data/`；
2. 写一个小脚本校验块边界与标签顺序；
3. 更新 `labels.py`；
4. 重新运行 `src/data_analysis.py` 和 `src/train_mlp.py`；
5. 在报告中把状态改为 `verified`，并附上外部证据来源。

---

## 6. 当前建议

- **可以按推定映射继续训练**，因为分类任务本身不依赖名称；
- **报告中保留“待验证”标记**；
- **上板演示前重点确认块 0 = 正常**，否则三色灯的绿灯/红灯语义可能颠倒；
- 如果无法获得外部证据，就在答辩时主动说明这是“基于论文顺序的推定”，并把重点放在“数据审计方法、嵌入式闭环、Python/C 一致性、资源分析”上，而不是故障名称的绝对正确性。

---

## English Summary
The CSV has no label column. The seven statistical blocks are clear, but their mapping to the paper's physical fault names is provisional, inferred from the paper's Table 2 order. The 7-class classifier can still be valid even if a physical name is wrong. External label metadata would be required to make the mapping authoritative.
