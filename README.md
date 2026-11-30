# TM4C123 Tiny MLP Track Circuit Demo

基于 **TM4C123GH6PM + Tiny MLP（600 → 16 → 7）+ UC1701 12864 LCD + DY-TIVA-PB** 的轨道电路七分类演示。

- 单片机：TM4C123GH6PM（Cortex-M4F，80 MHz，256 KB Flash，32 KB SRAM）
- 扩展板：DY-TIVA-PB V3.0
- 模型：Tiny MLP，9,735 个参数，折叠归一化，float32
- 显示：12864 LCD（UC1701）
- 报警：三色 LED + 蜂鸣器（PC5 / SPWM / M0PWM7）
- 上位机：Python 3.14 embeddable + pyserial + 本地网页

---

## 1. 快速开始

### 1.1 启动 PC 监控台

双击项目根目录的：

```text
start.bat
```

或命令行：

```bat
03_Python_Runtime\python.exe 02_Python_Monitor\run_dashboard.py
```

浏览器会自动打开：

```text
http://127.0.0.1:8000/
```

串口默认：

```text
COM10 @ 115200
```

### 1.2 在 VS Code / VSCodium 里一键运行

1. 打开整个项目文件夹 `TM4C123_TinyMLP_TrackCircuit_Demo`；
2. 解释器选择 `03_Python_Runtime\python.exe`（项目已内置，不要用系统 Python）；
3. 打开根目录的 `run_all.py`，直接点“运行”：

```bat
03_Python_Runtime\python.exe run_all.py
```

`run_all.py` 会自动切换到嵌入式 Python，并按顺序执行：

```text
环境自检 -> 数据审计 -> 训练 -> C 导出 -> 板级向量 -> 网页样本
-> 同步固件头文件 -> 启动网页监控台
```

只想启动监控台（替代 `start.bat`）：

```bat
03_Python_Runtime\python.exe run_all.py --dashboard-only
```

只跑机器学习、不启动监控台：

```bat
03_Python_Runtime\python.exe run_all.py --no-dashboard
```

如果发布者把大文件夹放在 Release，下载后先运行：

```bat
setup_release.bat
```

它会从 Release 恢复 `03_Python_Runtime` / 可选 `08_VSCodium`，并安装中文与 Python 扩展。

如果不想下完整运行时（开源副本约 320 MB，不含 torch），也可以让脚本自己用 pip 装：

```bat
setup_pip.bat -Mode Dashboard
```

只装 Python + pyserial，约 30 MB，够跑网页监控台/发样本。  

开源副本为了体积，已经移除了 `torch`（约 400 MB）；要训练/导出时只补 torch：

```bat
setup_pip.bat -Mode Torch
```

要一次性补完整 ML 栈：

```bat
setup_pip.bat -Mode ML
```

如果既没有 Release 也没有 `03_Python_Runtime`，先安装 Python 3.14 x64，再运行：

```bat
setup_env.bat
.venv\Scripts\python.exe run_all.py
```

> 说明：`run_all.py` 负责 Python 侧全流程；固件本身在板子上运行，重新编译仍需 IAR。

### 1.3 演示

1. 页面显示“串口已连接”；
2. 点“随机抽取一条”，查看 600 维波形和 PC 预测；
3. 点“发送到开发板”，等待 MCU 回包；
4. 页面显示 PC/MCU 预测是否一致；
5. LED：绿色正常、红色故障、蓝色不确定；
6. 故障/不确定时蜂鸣器短促“滴滴”两声；
7. 点“测试蜂鸣器”可单独试听；
8. 也可以在“手动输入样本”里粘贴 600 个 0–701 的整数，校验通过后发送。  
   该功能只校验格式/范围，不验证数据来源真实性。

---

## 2. 目录结构

```text
TM4C123_TinyMLP_TrackCircuit_Demo/
├── start.bat                     # 一键启动 PC 监控台
├── setup_env.bat                 # 没有 03_Python_Runtime 时创建 .venv
├── setup_pip.bat                 # 用 pip 现装 Python + 依赖（轻量方案）
├── setup_pip.ps1                 # 上面 bat 的 PowerShell 实现
├── setup_release.bat             # 从 Release 下载大文件夹/运行时
├── setup_release.ps1             # 上面 bat 的 PowerShell 实现
├── run_all.py                    # 一键跑 Python 侧全流程
├── README.md
├── LICENSE                       # MIT（仅覆盖原创部分）
├── THIRD_PARTY_NOTICES.md        # 数据/论文/库/字体版权说明
├── PUBLISHING.md                 # 开源发布检查清单
├── requirements.txt              # pyserial + ML 依赖
├── requirements-dashboard.txt    # 只要 pyserial 的监控台运行时
├── requirements-torch.txt        # 只补 PyTorch CPU 后端
├── .vscode/                      # VSCodium 任务
├── 01_Firmware_IAR/              # IAR 工程、源码、prebuilt
├── 02_Python_Monitor/            # Python 网页监控台
├── 03_Python_Runtime/            # Python 3.14 + pyserial + 部分 ML 依赖（副本不含 torch）
├── 04_MachineLearning/           # 模型、训练脚本、数据、实验结果
├── 05_Documents/                 # 硬件引脚、协议、调试、论文笔记
├── 06_References_Data/           # 论文、数据源说明（厂商资料未分发）
├── 07_Test_Evidence/             # 串口/编译/一致性测试记录
├── 08_VSCodium/                  # 便携 VSCodium（默认不进 Git）
└── 09_Logs/                      # 历次运行日志（默认只存本机）
```

### 2.1 固件

用 IAR EWARM 打开：

```text
01_Firmware_IAR\AAA.eww
```

- TivaWare C Series **2.1.4.178**
- 包含路径：
  ```text
  C:\ti\TivaWare_C_Series-2.1.4.178\inc
  C:\ti\TivaWare_C_Series-2.1.4.178\driverlib
  ```
- 预编译：
  ```text
  01_Firmware_IAR\prebuilt\workspace.map
  ```
  公开包默认不包含 `workspace.out`；需要时用 IAR 重新编译，或从私有 Release/网盘获取。

### 2.2 机器学习

```text
04_MachineLearning/
├── models/       # best_model.pth、归一化、C 头文件
├── src/          # 数据审计、训练、导出脚本
├── data/         # 原始 CSV、int16 NPZ、labels、split
└── results/      # 训练曲线、混淆矩阵、噪声鲁棒性、数据审计报告
```

`03_Python_Runtime` 已内置 numpy/pandas/scikit-learn/scipy/matplotlib；开源副本为了体积移除了 torch，训练/导出前先运行：

```bat
setup_pip.bat -Mode Torch
```

或者用系统 Python 3.14 装齐 `requirements.txt`。详见 `04_MachineLearning/README.md`。

---

## 3. UART 协议

PC → 板子：

```text
DATA,<seq>,<600个0..701整数>,<checksum>\n
checksum = (seq + sum(values)) & 0xFFFFFFFF
```

板子 → PC：

```text
RX,<seq>,<class>,<pmax_milli>,<energy_centi>,<status>\n
```

启停/测试：

```text
START -> ACK,START
STOP  -> ACK,STOP
PING  -> PONG
BEEP  -> ACK,BEEP
```

错误：

```text
ERR,<seq>,<BADSEQ|BADLEN|BADVAL|BADSUM|NOTRUN>
```

Python 打开串口自动发 `START`，正常退出自动发 `STOP`。

---

## 4. 已验证结果

- 协议：PING / STOP / START / DATA / 坏校验 / BEEP 均实测；
- 单样本（最终版实测）：PC 预测 4，MCU 预测 4，`pmax=100.0%`，`energy=-11.26`，FAULT，一致；
- 蜂鸣器：`BEEP` 返回 `ACK,BEEP`，已听到声音；
- 资源：Flash 65,456 B（63.9 KiB，25.0%），SRAM 14,754 B（14.4 KiB，45.0%，含 4K 栈）。

证据：

```text
07_Test_Evidence/protocol_test.txt
07_Test_Evidence/iar_build_summary.json
05_Documents/uart_protocol.md
```

---

## 5. 重要限制

1. 数据集经审计为“7 条基础波形 + 独立二值噪声”的副本集合，不是 28,000 条独立现场数据；99 条网页样本是测试集抽样，不是现场采集。
2. 模型准确率不代表现场泛化能力；本演示重点是嵌入式部署、串口链路、资源占用和状态显示。
3. 第一版不接真实 ADC；输入是预存/网页发送的 600 维向量。
4. 强制结束 Python 可能来不及发 STOP；正常 Ctrl+C/退出会发 STOP。
5. LCD 驱动已替换为按 UC1701 数据手册独立实现的最小 MIT 驱动；原厂商/课程驱动不随仓库分发。
6. 蜂鸣器只做短促提示音，不做语音/音频播放。

---

## 6. 数据来源

- 数据集：Figshare 记录 **21781463**  
  <https://figshare.com/articles/dataset/_csv/21781463>
- 文件名：`七分类.csv`
- 上传者/作者：Weijie Tao
- 许可证：CC BY 4.0
- SHA-256：`a83d28d144295221851ce5562767303b5c582219c731e30c0b0d20b9d0a30138`
- 来源论文：**Track Circuits Fault Diagnosis Method Based on the UNet-LSTM Network (ULN)**  
  Journal of Electrical and Computer Engineering, 2024, Article ID 1547428  
  DOI：<https://doi.org/10.1155/2024/1547428>（CC BY 4.0）

完整原始 CSV 在 `04_MachineLearning/data/seven_class.csv`；来源说明在 `06_References_Data/Dataset_Source.md`。  
中文综述只是背景参考，不是数据集来源，也不参与标签映射；公开版不需要它。

---

## 7. 许可证与开源说明

- 本项目原创代码：**MIT**，见 `LICENSE`。
- 第三方数据、论文、库、TI 代码与字体：见 `THIRD_PARTY_NOTICES.md`。
- 数据集：CC BY 4.0，需保留署名；UNet-LSTM 论文：CC BY 4.0，可随仓库分发。
- 厂商原理图、课程实验指导书、中文综述：因版权/许可证不明确，**未随仓库分发**。
- `uc1701.c/h/hw_uc1701.h` 已替换为独立实现的 MIT 驱动；ASCII 字模来自 DejaVu Sans Mono，中文字模来自 Noto Sans SC。
- `tm4c_cmsis.h` 已替换为 MIT 的 `tm4c_irq.h` + 兼容包装；原头文件不随仓库分发。
- 替换原因、实现方式、与原驱动的区别、兼容性验证和回滚方法见 `05_Documents/driver_replacement.md`。
- 运行日志在 `09_Logs/`，默认只存本机、不提交。
- 发布前请先看 `PUBLISHING.md`：`03_Python_Runtime/` 和 `08_VSCodium/` 体积超过 GitHub 单文件限制，默认已被 `.gitignore` 排除。

---

## English Summary
This is a course project that demonstrates a Tiny MLP (600 -> 16 -> 7) running on a TI TM4C123GH6PM and a UC1701 128x64 LCD. The public repository contains source code, documentation, data, model artifacts and test evidence; the large Python runtime and portable VSCodium are distributed as Release assets. The PC dashboard reads UART data, sends one of 99 fixed test vectors or a manually entered 600-value vector, and compares PC/MCU predictions. The dataset is CC BY 4.0; original code and replacement drivers are MIT. See THIRD_PARTY_NOTICES.md and PUBLISHING.md.


### English: pip-based setup

The open-source copy is about 320 MB because torch is not bundled. Run `setup_pip.bat -Mode Dashboard` for the dashboard-only runtime. It downloads the official Python 3.14.10 embeddable zip, bootstraps pip with `get-pip.py`, and installs only `pyserial` (about 30 MB). Use `-Mode ML` to install the full numpy/pandas/scipy/scikit-learn/matplotlib/torch stack (about 1 GB). The project itself does not redistribute Python or these packages; users download them from python.org and PyPI and accept the upstream licenses.
