# 数据源说明

- 名称：`七分类.csv`
- 平台：Figshare
- 地址：https://figshare.com/articles/dataset/_csv/21781463
- 上传者：Weijie Tao
- 上传日期：2022-12-27
- 许可证：CC BY 4.0
- 文件大小：60,248,000 bytes（约 57.46 MiB）
- SHA-256：`a83d28d144295221851ce5562767303b5c582219c731e30c0b0d20b9d0a30138`

## 数据审计结论

- 28,000 行 × 600 列，无表头、无缺失、无完全重复行；
- 7 类，每类 4,000 条；
- 前 17,500 行训练（每类 2,500），后 10,500 行测试（每类 1,500）；
- CSV 没有标签列，标签按行序分块恢复；
- 每个类-列组合只有两个相邻整数，等价于“一条基础波形 + 独立二值噪声”，训练/测试共享基础波形；
- 因此测试准确率会饱和，不代表现场泛化。

完整审计见 `../04_MachineLearning/results/dataset_report.md`。

## 数据集与论文的对应关系

- 本 CSV 来自英语论文作者 **Weijie Tao** 的 Figshare 记录 **21781463**：
  <https://figshare.com/articles/dataset/_csv/21781463>
- 对应论文：
  **Track Circuits Fault Diagnosis Method Based on the UNet-LSTM Network (ULN)**
  - 作者：Weijie Tao, Xiaowei Li, Zheng Li
  - 期刊：Journal of Electrical and Computer Engineering, 2024, Article ID 1547428
  - DOI：<https://doi.org/10.1155/2024/1547428>
  - 许可证：**CC BY 4.0**
- 数据集为 7 类、每类 4,000 条，与论文的 7 类实验设置对应；训练/测试按行序分块。
- 中文综述《ZPW-2000A 轨道电路故障诊断方法研究》（王钟锐、李鹏、陈光武，软件导刊 2022, 21(10):74–83，DOI `10.11907/rjdk.221963`）**只是背景参考，不是数据集来源，也不用于标签映射**；公开版不需要它。

## 论文文件

- `Papers/Paper_UNet_LSTM_2024.pdf`：数据集来源论文（UNet-LSTM），**CC BY 4.0**，可随仓库分发，需保留署名与许可证说明。
- 中文综述：未随仓库分发（未查到明确开放许可证）；如果只是想理解背景，可以看 `../05_Documents/paper_review.md` 的摘记，不需要原文也能运行项目。

## 板卡资料

- DY-TIVA-PB 快速指南、原理图：版权归上海德研电子科技有限公司所有，**未随仓库分发**。请从板卡供应商/课程提供方获取。
- 本项目实际使用的引脚见 `../05_Documents/hardware_pinmap.md`。

## 课程资料

- 课程实验指导书：版权归原作者/学校所有，**未随仓库分发**。

---

## English Summary
The dataset is Figshare record 21781463 uploaded by Weijie Tao, licensed CC BY 4.0, and is associated with the UNet-LSTM 2024 paper (DOI 10.1155/2024/1547428). The CSV is 28,000 x 600, 7 classes x 4,000 rows. The Chinese review is optional background, not the dataset source, and is not used for label mapping.
