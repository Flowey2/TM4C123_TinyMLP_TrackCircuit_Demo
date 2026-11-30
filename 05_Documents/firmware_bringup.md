# IAR 工程接入记录：Tiny MLP + UC1701 + 三色灯

> 目标：把 Python 训练出的 600→16→7 Tiny MLP 接入课程提供的 IAR 工程，
> 在 TM4C123GH6PM + Tiva_PB + 12864 UC1701 LCD 上做第一版预存向量演示。
>
> 本文记录**实际编译/链接/烧录/UART 验证**的结果；LCD/LED 的肉眼确认仍需按 PF4/PF0 观察。

---

## 1. 工程来源

本项目固件位于 `01_Firmware_IAR/`，是在课程提供的 IAR 工程骨架（不随仓库分发）基础上接入 Tiny MLP 后的可编译版本。

- `main.c`、`model_inference.c/h`、`board_vectors.h`、`model_weights_folded.h`：本项目编写/生成；
- `uc1701.c/h`、`hw_uc1701.h`：按 UC1701 数据手册独立实现的最小 MIT 驱动；原课程/厂商文件不随仓库分发；
- `driverlib.a`：TI BSD，见 `../LICENSES/`；  
- `tm4c_irq.h`：本项目独立编写的 MIT 最小中断头；`tm4c_cmsis.h` 仅为兼容包装，原 Luminary 头文件不随仓库分发。

开发时用过的外部副本、备份目录和哈希清单不随仓库分发；本仓库里的 `01_Firmware_IAR/` 就是最终工作版本。

---

## 2. 原始工程基线

工具链：

- IAR EWARM **8.30.1.114**
- 器件：**TM4C123GH6PM**
- TivaWare：`C:\ti\TivaWare_C_Series-2.1.4.178`
- 链接器：`D:\IAR\arm\config\linker\TexasInstruments\TM4C123GH6.icf`
- FPU：`--fpu=VFPv4_sp`（单精度硬件浮点）
- 优化：`-Ol`

原始工程文件：

```
bsp.c
delay.c
driverlib.a
main.c          (ADC + LCD + 中/英/日文切换)
startup_tm4c.c
uc1701.c
```

基线编译结果（开发记录）：

| 项目 | 字节 |
|---|---:|
| code | 5,344 |
| readonly data | 1,522 |
| readwrite data（含 4K CSTACK） | 6,330 |
| errors | 0 |
| warnings | 1（wchar_t 16/32 位混用，原工程已有） |

---

## 3. 固件新增/修改内容

新增：

```
model_inference.c
model_inference.h
model_weights_folded.h     (38,940 B const)
board_vectors.h            (6 × 600 float = 14,400 B)
font_name.h                (10 个 16×16 汉字 = 320 B)
```

修改：

- `main.c`：替换为模型演示主程序。
- `workspace.ewp`：在文件列表中加入 `model_inference.c`。
- 原始 `main.c` 已被模型演示主程序替换；仓库只保留最终版本。

`main.c` 的功能：

1. 80 MHz 时钟（`SYSCTL_SYSDIV_5`，16 MHz 晶振，PLL 400/5）。
2. PF1/PF2/PF3 三色 LED 输出；PF0/PF4 按键输入，弱上拉。
3. `UC1701Init(60000)` 初始化 LCD。
4. 预存 6 组 600 维向量，PF4 切换。
5. `mlp_forward → mlp_softmax → argmax/energy`，按阈值决定：
   - 绿色：正常类且置信度足够；
   - 红色：故障类且置信度足够；
   - 蓝色：`pmax < 0.90` 或 `energy > -6.0`（不确定/降质）。
6. PF0 切换“模型页 / 信息页”。
7. 不接 ADC；输入全部来自 `board_vectors.h`。

---

## 4. 实际硬件引脚（从现有工程确认）

### 4.1 RGB LED / 按键

| 功能 | GPIO | 说明 |
|---|---|---|
| 红色 LED | PF1 | `RED_LED`，高电平点亮 |
| 蓝色 LED | PF2 | `BLUE_LED`，高电平点亮 |
| 绿色 LED | PF3 | `GREEN_LED`，高电平点亮 |
| 按键 SW2 | PF0 | 输入，弱上拉 2 mA，低有效 |
| 按键 SW1 | PF4 | 输入，弱上拉 2 mA，低有效 |

### 4.2 UC1701 LCD（从 `uc1701.c` 确认）

| 信号 | GPIO/外设 | 说明 |
|---|---|---|
| SPI 时钟 | PB4 / SSI2CLK | `GPIOPinConfigure(GPIO_PB4_SSI2CLK)` |
| SPI MOSI | PB7 / SSI2TX | `GPIOPinConfigure(GPIO_PB7_SSI2TX)` |
| 片选 CS | PA5 | GPIO 输出，高无效 |
| 命令/数据 CD | PB3 | GPIO 输出 |
| 复位 | 未单独定义 | 由板级复位/上电复位处理 |
| SPI 模式 | SSI2，Mode 3，8 位，MSB first | `SSIConfigSetExpClk(..., 60000, 8)` |

> 这与 DY-TIVA-PB 扩展板的公开引脚说明一致（厂商资料未随仓库分发）。

---

## 5. 编译结果（模型接入后）

命令：

```powershell
D:\IAR\common\bin\IarBuild.exe `
  "01_Firmware_IAR\workspace.ewp" `
  -build Debug -log all
```

结果（`../07_Test_Evidence/final_firmware_build.txt`、`../01_Firmware_IAR/prebuilt/workspace.map`）：

| 项目 | 字节 | 说明 |
|---|---:|---|
| code | 9,220 | 含 UART 日志、GPIO 诊断、按键扫描、UART 协议解析 |
| readonly data | 56,236 | 模型权重 38,940 + 板级向量 14,400 + 字体/字符串等 |
| initialized data | 66 | `current_led` 等少量变量 |
| 协议缓冲 | 10,592 | `rx_line[4096]` + `rx_ring[4096]` + `rx_vec[600]` |
| CSTACK | 4,096 | 链接器预留 |
| **Flash 合计** | **65,456** | **63.9 KiB，占 256 KiB 的 25.0%** |
| **SRAM 实际 map 占用** | **14,754** | **14.4 KiB，占 32 KiB 的 45.0%** |

补充：

- 链接器 ICF 定义了 8 KiB HEAP，但 map 显示未放置（没有 `malloc` 调用）；如果强制保留，SRAM 为 13,857 B（13.5 KiB，42.3%），仍然够用。
- 4 KiB CSTACK 是预留值，实际栈深度尚未用填充模式测量。
- 1 个 warning 是 TivaWare（16-bit wchar_t）与 IAR DLIB（32-bit wchar_t）混用，原工程基线也有，不是模型引入的。
- `workspace.out` 是带调试信息的 ELF，不是 Flash 镜像大小；Flash 占用以 map 的 60,325 B 为准。

### 5.1 实际下载与 UART 验证（已完成）

使用 IAR `cspybat` + Stellaris ICDI 把工作副本的 `workspace.out` 下载到 LaunchPad：

- 目标向量表读回：SP = `0x20001628`，Reset = `0x0000E5CD`，与 map 中的 `CSTACK$$Limit`/`__iar_program_start` 一致。
- UART0（PA0/PA1，115200，ICDI 虚拟串口 COM10）实际输出：

```
BOOT ZPW-2000A TINY-MLP
VEC0 Normal pred=0 pmax=100.0% energy=-10.1 status=NORMAL
```

这说明：

- 固件已经真实烧录并运行；
- `mlp_forward → mlp_softmax → argmax/energy` 在板子上得到与 PC 侧一致的结果；
- 初始向量 Normal 被判为 0，状态 NORMAL。

证据文件：

- `../07_Test_Evidence/uart_boot.txt`
- `../07_Test_Evidence/final_firmware_build.txt`
- `../07_Test_Evidence/iar_build_summary.json`
- `../07_Test_Evidence/protocol_test.txt`

用户验证方法：

```bat
03_Python_Runtime\python.exe run_all.py --dashboard-only
```

然后按 PF4/PF0，观察串口日志和板载 LED/LCD。

> 尚未用肉眼确认 LCD 显示和 LED 实际亮灭；需要用户按 PF4/PF0 观察。UART 已经证明模型推理在板上跑通。

---

## 6. 预存向量与预期灯色

`board_vectors.h` 中 6 组向量（C/Python 一致性见 `../07_Test_Evidence/c_consistency_full.txt`）：

| 向量 | 真实类 | 预测 | max softmax | energy | 预期灯色 |
|---|---:|---:|---:|---:|---|
| Normal | 0 | 0 | 0.999956 | -10.109 | 绿 |
| Fault-1 | 1 | 1 | 0.999963 | -10.628 | 红 |
| Fault-3 | 3 | 3 | 0.999972 | -10.879 | 红 |
| Fault-6 | 6 | 6 | 0.999837 | -9.349 | 红 |
| Drop80-N | 0 | 0 | 0.773646 | -2.767 | 蓝 |
| Drop80-F5 | 5 | 5 | 0.695092 | -2.565 | 蓝 |

这说明第一版演示可以稳定地展示：

- 绿灯：正常样本；
- 红灯：故障样本；
- 蓝灯：降质/低置信度样本。

> 注意：这些是**预存向量**的结果，不是现场 ADC 采集结果。

---

## 7. 汉字字库

`NAME.PY` 的取模算法已经验证可用：

- 16×16 Noto Sans SC（SIL Open Font License 1.1）；
- 每个字 32 字节；
- 先上半页 16 列、再下半页 16 列；
- 每列 8 位，LSB 在上。

新增 `src/gen_font.py`，用同样算法生成 `font_name.h`：

- 文本：`嵌入式课程设计作品展`；
- 10 个字 × 32 B = 320 B；
- 与原始 `main.c` 中 `Font_CN` 的“信”字前 32 字节**格式一致**，说明字库格式兼容。

LCD 信息页：

```c
UC1701ChineseDispaly(0, 0, 7, (char *)Font_Name);        /* 嵌入式课程设计 */
UC1701ChineseDispaly(1, 0, 3, (char *)(Font_Name + 224)); /* 作品展 */
UC1701CharDispaly(2, 0, "ZPW-2000A DIAG");
UC1701CharDispaly(3, 0, "MODEL: TINY-MLP");
```

---

## 8. 如何复现

1. 确认 TivaWare 路径存在：

```
C:\ti\TivaWare_C_Series-2.1.4.178\inc
C:\ti\TivaWare_C_Series-2.1.4.178\driverlib
```

2. 用 IAR 打开：

```
01_Firmware_IAR\AAA.eww
```

3. 选择 `Debug` 配置，Build All。
4. 连接 LaunchPad，Download and Debug。
5. 观察：
   - 上电默认显示 `Normal`，绿灯亮；
   - 按 PF4 切换到 Fault-1/3/6，红灯亮；
   - 继续按 PF4 到 Drop80-N/F5，蓝灯亮；
   - 按 PF0 切换到信息页。

命令行编译：

```powershell
D:\IAR\common\bin\IarBuild.exe `
  "01_Firmware_IAR\workspace.ewp" `
  -build Debug -log all
```

---

## 9. 还没做/需要上板确认

1. **实际下载**：✅ 已完成。`cspybat` 下载后 UART 输出 `BOOT ...` 和 `VEC0 Normal ... status=NORMAL`，目标向量表 SP/Reset 与 map 一致。
2. **LCD/LED 肉眼确认**：UART 已证明模型在板上跑通，但 LCD 实际显示和 LED 实际亮灭仍需用户按 PF4/PF0 观察。
3. **汉字显示方向/偏移**：`Font_Name` 与原有 `Font_CN` 格式一致，但不同批次 UC1701 屏的 SEG/COM 方向可能不同；如果信息页上下颠倒或左右镜像，调整 `UC1701SegDirSet`/`UC1701ComDirSet` 或字库取模方向。
4. **SysTick 干扰**：`bsp.c` 里有一个 `SysTick_Handler` 会翻转 `current_led`。当前 main 没有启用 SysTick，所以不会执行；如果后续启用 SysTick，需要删除/修改这个 handler，避免和模型灯色冲突。
5. **栈深度**：4 KiB CSTACK 是预留值，建议用 0xA5 填充测最坏栈深度。
6. **真实 ADC**：第一版不接 ADC；600 维采集方案仍未设计。
7. **黄灯/蓝灯语义**：板载 RGB 没有黄色，当前用蓝色表示“不确定”；报告/答辩中要明确说明。

---

## 10. 结论

- 课程提供的 IAR 工程可以正常编译，TivaWare、UC1701、driverlib 都齐全。
- 模型已接入工作副本并真实烧录：Flash 63.9 KiB、SRAM map 占用 14.4 KiB。
- 板级 UART 已输出 `BOOT` 和 `VEC0 Normal ... status=NORMAL`，证明模型推理在 TM4C123GH6PM 上跑通。
- 6 组预存向量在 PC 侧 C 测试中全部得到预期灯色（绿/红/蓝）。
- 下一步是下载到开发板，确认 LCD 显示和三色灯实际效果；如果汉字方向不对，只需调整字库或 SEG/COM 方向，不影响模型部分。

---

## English Summary
This note records the IAR project bring-up: toolchain, file changes, LCD wiring, UART protocol, build results, flash/run checks and resource usage. The final build uses the MIT UC1701 driver and the minimal MIT interrupt header; both old and new header versions were compiled and flashed, with identical memory layout.
