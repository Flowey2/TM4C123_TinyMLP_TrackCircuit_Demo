# 机器学习成果与训练代码

本目录包含 Tiny MLP 的模型、训练脚本、数据和实验结果。

## 1. 模型

- 结构：600 → 16（ReLU）→ 7
- 参数量：9,735
- 输入：600 维原始电压值（0–701）
- 归一化：训练集 mean/std，已折叠进第一层权重
- 权重：`models/best_model.pth`、`models/model_weights_folded.h`
- 板级预存向量：`models/board_vectors.h`
- 信息页字库：`models/font_name.h`

## 2. 数据

- `data/seven_class.csv`：原始 28,000 × 600 数据（60 MB）
  - 来源：Figshare 记录 **21781463**（作者 Weijie Tao）
  - 来源论文：UNet-LSTM, Journal of Electrical and Computer Engineering 2024, DOI 10.1155/2024/1547428
  - 许可证：CC BY 4.0
- `data/seven_class_int16.npz`：int16 快速加载版本
- `data/labels.csv`：按行序恢复的标签/split
- `data/split.npz`：train_idx / test_idx / y

数据审计结论：

- 28,000 行、600 列、7 类，每类 4,000；
- 前 17,500 训练、后 10,500 测试；
- 每个类-列组合只有两个相邻整数，等价于“1 条基础波形 + 独立二值噪声”；
- 测试集与训练集共享基础波形，准确率会饱和，不能代表现场泛化。

详见 `results/dataset_report.md`。

## 3. 训练/导出（嵌入式 Python 已内置依赖）

`../03_Python_Runtime` 已安装 numpy、pandas、scikit-learn、scipy、matplotlib；开源副本为了体积移除了 torch，训练/导出前运行 `setup_pip.bat -Mode Torch` 补回（版本见 `requirements-torch.txt`）。  
系统 Python 3.14 只要装齐同样依赖也可以运行。

在 `04_MachineLearning` 目录下：

```bat
..\03_Python_Runtime\python.exe src\check_env.py
..\03_Python_Runtime\python.exe src\data_analysis.py
..\03_Python_Runtime\python.exe src\train_mlp.py
..\03_Python_Runtime\python.exe src\export_c_testset.py
..\03_Python_Runtime\python.exe src\export_board_vectors.py
..\03_Python_Runtime\python.exe src\export_web_samples.py
```

如果换到另一台电脑，先确保依赖可用：

```bat
C:\Python314\python.exe -m pip install --target ..\03_Python_Runtime\Lib\site-packages -r requirements.txt --only-binary=:all:
```

- `data_analysis.py`：生成审计报告/图；
- `train_mlp.py`：训练 Tiny MLP，保存 `models/best_model.pth`；
- `export_c_testset.py`：导出折叠权重、全量 C 测试集；
- `export_board_vectors.py`：生成 `models/board_vectors.h`；
- `export_web_samples.py`：生成 `../02_Python_Monitor/samples/test_samples.json`。

### 3.1 结果/中间产物

`results/` 里保留了训练与一致性检查的中间产物：

- `test_predictions.csv` / `test_predictions.npz`：测试集逐条预测；
- `c_export_check.json`：Python 显式/折叠实现与 PyTorch 一致性；
- `resource_estimate.md`：资源/推理时间估算；
- C 测试集二进制 `test_set_full.bin` / `test_set_degraded.bin`（约 31 MB）**未随仓库分发**；需要时运行 `export_c_testset.py` 重新生成。`c_export_check.json` / `test_set_meta.json` 里的路径已写成相对路径，只作为结果记录。

## 4. 实验结果

- 测试集 10,500 条：Accuracy 100%，Macro-F1 100%（数据审计已说明会饱和）；
- 参数量 9,735；float32 权重 38,940 B；
- 板级 Flash 65,456 B、SRAM 14,754 B（含 4K 栈）；
- 全量 10,500 条 C/Python 一致性通过；降质/边界 2,500 条也通过。

图表/指标在 `results/`。  
嵌入式部署细节见 `../05_Documents/uart_protocol.md` 和 `../01_Firmware_IAR/README.md`。

---

## English Summary
This folder contains the dataset, Tiny MLP training/export scripts, model artifacts and reports. The data are 28,000 x 600, 7 classes x 4,000 rows, from Figshare record 21781463 (CC BY 4.0), associated with the UNet-LSTM 2024 paper. The test set is saturated by construction (base waveform plus binary noise), so 100% accuracy is not evidence of field generalization. The exported firmware uses folded normalization.
