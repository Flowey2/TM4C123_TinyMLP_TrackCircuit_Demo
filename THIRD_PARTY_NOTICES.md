# 第三方代码、数据与文档说明

本项目原创部分采用 MIT 许可证（见 `LICENSE`）。  
以下内容版权归各自作者所有，已按对应许可证使用；MIT 不覆盖它们。

---

## 1. 数据集（CC BY 4.0）

- 名称：ZPW-2000A track circuit voltage data（7 类）
- 作者/上传者：Weijie Tao
- 平台：Figshare，记录 21781463
- 地址：<https://figshare.com/articles/dataset/_csv/21781463>
- 许可证：**Creative Commons Attribution 4.0 International (CC BY 4.0)**
- 许可证全文：<https://creativecommons.org/licenses/by/4.0/>

本项目对数据做了以下修改：

- 从原始 CSV 转换为 `data/seven_class_int16.npz`；
- 按行序恢复 7 类标签，生成 `labels.csv` / `split.npz`；
- 用该数据训练 Tiny MLP，生成模型权重、测试向量、统计图和指标。

使用/再分发数据时请保留上述署名、来源链接和 CC BY 4.0 说明。  
原始 CSV 的 SHA-256：`a83d28d144295221851ce5562767303b5c582219c731e30c0b0d20b9d0a30138`。

---

## 2. 论文

### 2.1 已包含：UNet-LSTM 论文（CC BY 4.0）

- `06_References_Data/Papers/Paper_UNet_LSTM_2024.pdf`
- 标题：Track Circuits Fault Diagnosis Method Based on the UNet-LSTM Network (ULN)
- 作者：Weijie Tao, Xiaowei Li, Zheng Li
- 期刊：Journal of Electrical and Computer Engineering, 2024, Article ID 1547428
- DOI：<https://doi.org/10.1155/2024/1547428>
- 许可证：**CC BY 4.0**（论文首页明确标注）
- 数据集：作者发布的 Figshare 记录 **21781463**  
  <https://figshare.com/articles/dataset/_csv/21781463>

再分发时请保留作者、标题、期刊、DOI 和 CC BY 4.0 说明。

### 2.2 未包含：中文综述（可选背景）

- 《ZPW-2000A 轨道电路故障诊断方法研究》
- 作者：王钟锐、李鹏、陈光武
- 软件导刊 2022, 21(10):74–83
- DOI：`10.11907/rjdk.221963`
- **仅作背景参考，不是数据集来源，也不参与标签映射；公开项目不依赖它。**

未查到明确开放许可证，因此**未随仓库分发**；仅在 `05_Documents/paper_review.md` 中作为背景引用。

---

## 3. TI TivaWare / Luminary Micro

### 3.1 `01_Firmware_IAR/driverlib.a`

- 来源：Texas Instruments TivaWare C Series 2.1.4.178
- 许可证：**TI BSD-3-Clause**（全文见 `LICENSES/TI-BSD-EULA.txt`）
- 用途：仅用于 TI TM4C123GH6PM
- 再分发二进制时需保留版权声明、许可证条件和免责声明。

### 3.2 `01_Firmware_IAR/tm4c_irq.h` / `tm4c_cmsis.h`

- `tm4c_irq.h`：本项目按 Cortex-M4/TM4C123 公开中断编号和 CMSIS 接口独立编写的最小头文件，**MIT**。
- `tm4c_cmsis.h`：只保留一个兼容包装，内容为 `#include "tm4c_irq.h"`，让 `bsp.c`/`startup_tm4c.c` 不用改 include。
- 原 Quantum Leaps/Luminary 的 64 KB 设备头文件**不随仓库分发**，备份在 `_open_source_private/original_tm4c_cmsis_20261130/`。
- 兼容性：旧头和新头分别用 IAR 编译、烧录、UART 验证，代码/只读数据/读写数据大小一致（9,220 / 56,236 / 14,754 B）。

> 如果以后要换回原头文件，只需把备份覆盖回 `tm4c_cmsis.h`，不需要改任何源文件。  
> 详细说明见 `05_Documents/driver_replacement.md`。

### 3.3 TivaWare 头文件

编译时需要本机安装 TivaWare C Series 2.1.4.178（`inc/`、`driverlib/`），仓库不包含完整 TivaWare。  
获取地址：<https://www.ti.com/tool/SW-TM4C>

---

## 4. LCD 驱动 `uc1701.c` / `uc1701.h` / `hw_uc1701.h`

- 这三个文件已替换为**本项目按 UC1701 数据手册独立实现**的最小驱动。
- 许可证：**MIT**，版权归本项目 contributors。
- 实现范围只有 `UC1701Init`、`UC1701Clear`、`UC1701CharDispaly`、`UC1701ChineseDispaly` 四个函数，保持原 `main.c` 调用不变。
- 原课程/厂商驱动已备份到 `_open_source_private/original_uc1701_20261130/`，**不随仓库分发**。
- 命令值来自 UC1701 数据手册的公开寄存器/命令定义，未复制原驱动代码。
- 数据手册参考：<https://www.hpinfotech.ro/UC1701.pdf>

### 4.1 ASCII 字模 `uc1701_font_ascii.h`

- 由 DejaVu Sans Mono 13 px 生成 8×16 位图。
- DejaVu 字体使用 Bitstream Vera / DejaVu 许可证（宽松，允许再分发）。
- 仅包含 95 个 ASCII 字符的位图，不包含字体文件本身。

> 原来的“许可证不明确”问题已经通过重写解决；不再需要向课程/厂商确认。  
> 详细实现、差异、兼容性验证和回滚方法见 `05_Documents/driver_replacement.md`。

---

## 5. 字体

`font_name.h` 由 `04_MachineLearning/src/gen_font.py` 生成：

- 字体：**Noto Sans SC**（SIL Open Font License 1.1）
- 仅生成 10 个汉字的 16×16 位图，不包含字体文件本身。
- 早期版本使用 Windows 宋体（simsun.ttc）生成，已替换，避免把专有字体位图带进仓库。

Noto 字体许可证：<https://scripts.sil.org/OFL>

`uc1701_font_ascii.h` 的 ASCII 位图由 **DejaVu Sans Mono** 13 px 生成：

- DejaVu 字体使用 Bitstream Vera / DejaVu 许可证（宽松，允许再分发）。
- 仅包含 95 个 ASCII 字符的 8×16 位图，不包含字体文件本身。
- 许可证说明：<https://dejavu-fonts.github.io/License.html>

---

## 6. 预编译固件（公开包不含 `workspace.out`）

- 原 `workspace.out` 由 IAR EWARM 8.30.1 链接生成，包含 IAR 运行库和目标代码。
- IAR 工具链的再分发条款可能限制公开分发链接产物；不同 IAR 许可证版本条款不同。
- **公开包做法**：只保留源码和 `workspace.map`，不包含 `workspace.out`；需要时由使用者用 IAR 自行编译。
- 如果要公开二进制，请先确认你的 IAR 许可证允许分发该二进制。

---

## 7. Python 运行时与第三方库

`03_Python_Runtime/` 和 `08_VSCodium/` 默认被 `.gitignore` 排除，不提交到普通 Git 仓库。

如果作为 Release 附件分发：

- Python 3.14 embeddable：PSF License 2.0，`03_Python_Runtime/LICENSE.txt`。
- pyserial 3.5：BSD-3-Clause。
- numpy 2.4.3：BSD-3-Clause。
- pandas 3.0.0：BSD-3-Clause。
- scipy 1.17.0：BSD-3-Clause。
- scikit-learn 1.9.0：BSD-3-Clause。
- matplotlib 3.10.8：PSF-based / BSD-compatible。
- torch 2.10.0+cpu：BSD-3-Clause。
- 其余依赖（filelock、sympy、networkx、jinja2、fsspec、pillow、fonttools 等）均为 BSD/MIT/Apache/PSF 等宽松许可证。
- 各包的完整许可证在 `Lib/site-packages/*.dist-info/` 中。
- VSCodium：MIT，`08_VSCodium/resources/app/LICENSE.txt`；Chromium/Electron 第三方声明在 `LICENSES.chromium.html` / `ThirdPartyNotices.txt`。

---

## 8. 未随仓库分发的资料

以下资料因版权/许可证不明确，**未放入本仓库**：

- DY-TIVA-PB 快速指南与原理图（上海德研电子科技有限公司版权所有）
- 课程实验指导书（原作者/学校版权所有）
- 中文综述 PDF（未查到开放许可证）

需要时请通过购买渠道、课程提供方或期刊数据库获取。

---

## English Summary
This file lists third-party data, papers, code and fonts. The dataset is CC BY 4.0 from Figshare record 21781463 and comes from the UNet-LSTM 2024 paper (DOI 10.1155/2024/1547428). TI driverlib is TI BSD-3-Clause. The LCD driver and the minimal interrupt header are original MIT code. The ASCII font bitmap is generated from DejaVu Sans Mono; the Chinese glyph bitmap is generated from Noto Sans SC (OFL 1.1). Vendor schematics, the course lab guide and the Chinese review are not redistributed.
