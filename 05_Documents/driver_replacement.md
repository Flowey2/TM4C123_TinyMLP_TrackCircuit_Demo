# 开源替换说明：UC1701 驱动与 `tm4c_irq.h`

本文记录为了开源发布而做的两处替换：

1. UC1701 LCD 驱动：从来源/许可证不明确的课程驱动，替换为独立实现的 MIT 驱动；
2. `tm4c_cmsis.h`：从 TI/Luminary 的 64 KB 设备头，替换为最小的 MIT 中断头 `tm4c_irq.h`。

两处都保留原文件备份，均可回滚。

---

## 1. UC1701 LCD 驱动

### 1.1 为什么替换

原 `uc1701.c` / `uc1701.h` / `hw_uc1701.h` 来自课程/厂商示例工程，文件中没有明确许可证；公开同源版本里只出现过 `// copyleft pxj 2013`，这不是一个具体许可证，也没有 GPL/BSD/MIT 全文。

为了能公开仓库，不能把它当作 MIT 代码直接分发。

### 1.2 新驱动怎么写的

新驱动在：

```text
01_Firmware_IAR/
├── uc1701.c
├── uc1701.h
├── hw_uc1701.h
└── uc1701_font_ascii.h
```

实现方式：

- 只按 UC1701 数据手册的命令集和本板实际接线重写；
- 保留 `main.c` 正在使用的 4 个接口：
  - `UC1701Init`
  - `UC1701Clear`
  - `UC1701CharDispaly`
  - `UC1701ChineseDispaly`
- 硬件接线不变：
  - SSI2：PB4 = SCLK，PB7 = MOSI
  - PA5 = CS，低有效
  - PB3 = CD，0=命令，1=数据
- SPI 模式不变：Mode 3、8 位、MSB first、60 kHz；
- 初始化命令序列按本板实际可用的 UC1701 配置重写；
- 不复制原驱动的代码、注释、变量名和结构。

### 1.3 字模

- ASCII：`uc1701_font_ascii.h`，由 **DejaVu Sans Mono 15 px** 生成 8×16 位图；
- 中文：继续使用 `font_name.h`，由 **Noto Sans SC** 生成 16×16 位图；
- 只包含位图，不包含字体文件；
- 字体许可证见 `../THIRD_PARTY_NOTICES.md` 和 `../LICENSES/`。

### 1.4 和原驱动的区别

| 项目 | 原驱动 | 新驱动 |
|---|---|---|
| 许可证 | 不明确 | **MIT** |
| 代码量 | 约 19.5 KB | 约 5.8 KB |
| 公开接口 | 很多未使用函数 | 只保留项目用到的 4 个 |
| framebuffer | 无 | 无 |
| 动态内存 | 无 | 无 |
| SPI | SSI2 / Mode 3 / 60 kHz | 同 |
| ASCII 字模 | 原厂/课程字模 | DejaVu Sans Mono 生成 |
| 中文字模 | 原 `font_name.h` | Noto Sans SC 生成 |
| 显示效果 | 原效果 | 基本一致，ASCII 略粗/略窄 |

**功能上不是换芯片、换屏、换协议**，只是换了一个更小、更清楚的 LCD 驱动层。

### 1.5 兼容性和验证

- `main.c` 的 4 个调用完全没改；
- 模型、UART、LED、蜂鸣器不受影响；
- IAR 8.30.1 编译：0 errors；
- 烧录后 `PING -> PONG`；
- 网页发送样本：PC 与 MCU 预测一致；
- LCD 实际显示已人工确认正常。

### 1.6 回滚

原驱动备份在：

```text
_open_source_private/original_uc1701_20261130/
├── uc1701.c
├── uc1701.h
└── hw_uc1701.h
```

把这三个文件覆盖回 `01_Firmware_IAR/` 即可回到旧驱动；`main.c` 不需要改。

---

## 2. `tm4c_cmsis.h` → `tm4c_irq.h`

### 2.1 为什么替换

原 `tm4c_cmsis.h` 是 Quantum Leaps 改编自 Luminary Micro `lm3s_cmsis.h` 的设备头，约 64 KB，包含大量本项目未使用的外设寄存器定义。文件头是旧的 Luminary 声明，不是 OSI 标准开源许可证。

项目实际只用到：

- `IRQn_Type`
- `__NVIC_PRIO_BITS`
- 启动文件用到的中断处理函数声明
- `core_cm4.h` 的 CMSIS 接口

### 2.2 新头怎么写的

新文件：

```text
01_Firmware_IAR/
├── tm4c_irq.h       # 最小 MIT 中断头
└── tm4c_cmsis.h     # 兼容包装，只 #include "tm4c_irq.h"
```

`tm4c_irq.h` 只做：

- 定义 Cortex-M4 核心配置（`__CM4_REV`、`__MPU_PRESENT`、`__NVIC_PRIO_BITS`、`__FPU_PRESENT`、`TARGET_IS_BLIZZARD_RA1`）；
- 定义项目需要的 `IRQn_Type`（Cortex-M4 异常编号 + `UART0_IRQn`）；
- `#include "core_cm4.h"`；
- 声明 `NMI_Handler`、`HardFault_Handler` 等启动文件用到的函数；
- 声明 `assert_failed`。

**不包含** TI 外设寄存器定义；这些本来就没被项目使用，TivaWare 的 `hw_memmap.h`、`gpio.h`、`ssi.h` 等仍然照常使用。

保留 `tm4c_cmsis.h` 文件名作为包装，所以 `bsp.c`、`startup_tm4c.c` 一行 include 都不用改。

### 2.3 和原头的区别

| 项目 | 原 `tm4c_cmsis.h` | 新 `tm4c_irq.h` |
|---|---|---|
| 大小 | 约 64 KB | 约 2 KB |
| 许可证 | 旧 Luminary 声明 | **MIT** |
| 外设寄存器定义 | 有（项目未用） | 无 |
| 中断编号/优先级 | 有 | 有，按项目需要 |
| 启动函数声明 | 有 | 有 |
| 对 `main.c`/外设库 | 不变 | 不变 |

### 2.4 兼容性验证

两版都编译、烧录、跑过：

| 项目 | 旧头 | 新头 |
|---|---:|---:|
| 编译错误 | 0 | 0 |
| 警告 | 7 | 6 |
| code | 9,220 B | 9,220 B |
| readonly data | 56,236 B | 56,236 B |
| readwrite data | 14,754 B | 14,754 B |
| Flash | 65,456 B | 65,456 B |
| SRAM | 14,754 B | 14,754 B |
| 烧录/PING | 通过 | 通过 |
| 模型样本 | — | PC=4，MCU=4 |

**内存布局完全一致**，说明只改了编译期头文件，没有改变固件行为。

### 2.5 回滚

原头备份在：

```text
_open_source_private/original_tm4c_cmsis_20261130/tm4c_cmsis.h
```

把它覆盖回 `01_Firmware_IAR/tm4c_cmsis.h` 即可回到旧头；不需要改任何源文件。

---

## 3. 许可证

- 新 UC1701 驱动：**MIT**；
- `tm4c_irq.h` / 包装版 `tm4c_cmsis.h`：**MIT**；
- ASCII 字模：DejaVu Sans Mono（宽松字体许可证）；
- 中文字模：Noto Sans SC（OFL 1.1）；
- TI `driverlib.a`：TI BSD，见 `../LICENSES/TI-BSD-EULA.txt`；
- 原课程/厂商驱动和原 Luminary 头文件：**不随仓库分发**。

MIT 许可证覆盖本项目原创代码，不覆盖第三方字体/TI 代码；详见 `../THIRD_PARTY_NOTICES.md`。

---

## 4. 报告里可以直接用的话

> 针对原工程中 TI/Luminary 的 `tm4c_cmsis.h` 体积大、包含大量未使用外设定义的问题，本文在不改变芯片型号、TivaWare 外设库、启动流程、模型算法、UART 与 LCD 功能的前提下，对其进行了接口最小化：仅保留 Cortex-M4 中断编号、NVIC 优先级位数及启动文件所需的中断处理函数声明，形成 `tm4c_irq.h`，并用 `tm4c_cmsis.h` 作为兼容包装。为验证兼容性，分别使用原头文件和最小头文件完成编译与烧录测试，两者 Flash/SRAM 占用一致（code 9,220 B、readonly data 56,236 B、readwrite data 14,754 B），PING/PONG、DATA/RX 与模型推理均正常。原头文件保留在工程备份中，可随时回滚。

> 原 UC1701 驱动缺少明确许可证。为满足开源发布要求，本文依据 UC1701 数据手册重新实现了最小驱动，仅保留 `UC1701Init`、`UC1701Clear`、`UC1701CharDispaly`、`UC1701ChineseDispaly` 四个接口；ASCII 字模由 DejaVu Sans Mono 生成，中文字模由 Noto Sans SC 生成。新旧固件均通过 IAR 编译和板级验证，LCD 显示正常，模型、UART、LED、蜂鸣器功能未受影响。

---

## English Summary
This document explains the two open-source replacements. The UC1701 driver was rewritten from the datasheet with the same four public functions; the 64 KB TI/Luminary device header was replaced by a small MIT interrupt header plus a compatibility wrapper. Both old and new versions build, flash and run; code/read-only/read-write sizes are identical. Original files are backed up outside the repository and can be restored.
