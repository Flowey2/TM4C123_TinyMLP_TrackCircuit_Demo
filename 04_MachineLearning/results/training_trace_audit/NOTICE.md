# NOTICE / 第三方与许可证说明

本目录 `training_trace_audit/` 是对原项目训练过程的独立审计记录，不修改原项目。

## 1. 审计代码

- 新编写的审计脚本（`scripts/`、`config/`、`docs/`）建议采用 **MIT License**，
  与父项目 `TM4C123_TinyMLP_TrackCircuit_Demo/LICENSE` 保持一致。
- 发布时请保留原项目的 MIT 许可证与版权声明。

## 2. 原始训练代码

- `TM4C123_TinyMLP_TrackCircuit_Demo/04_MachineLearning/src/train_mlp.py`
- `TM4C123_TinyMLP_TrackCircuit_Demo/04_MachineLearning/src/labels.py`

版权归原项目作者，许可证为 MIT。本审计只导入、不修改。

## 3. 数据集

- 名称：ZPW-2000A track circuit voltage data（7 类）
- 作者/上传者：Weijie Tao
- 平台：Figshare，记录 **21781463**
- 地址：https://figshare.com/articles/dataset/_csv/21781463
- 许可证：**CC BY 4.0**
- 本审计对数据的使用：读取原项目已转换的 `seven_class_int16.npz` /
  `split.npz`，按原始训练划分训练；生成模型权重、逐 batch 记录、图表与指标。

发布 `records/` 中的模型权重、图表、HDF5 记录时，请保留：

- 上述作者、Figshare 链接与 CC BY 4.0 说明；
- 对数据所做修改的说明（格式转换、划分、训练、审计记录）；
- 来源论文：Tao et al., *Track Circuits Fault Diagnosis Method Based on the
  UNet-LSTM Network*, Journal of Electrical and Computer Engineering, 2024,
  DOI `10.1155/2024/1547428`。

## 4. 第三方软件

本审计使用 NumPy、pandas、Matplotlib、h5py、SciPy、scikit-learn、PyTorch。
它们各自的许可证见其发行包，不在本目录重复分发。

## 5. 免责声明

本目录中的训练结果与图表来自实际运行记录，但数据集本身存在“基础波形 + 二值噪声”
的饱和问题；测试集 100% 准确率不代表现场泛化能力。作者不对任何现场部署结果作保证。