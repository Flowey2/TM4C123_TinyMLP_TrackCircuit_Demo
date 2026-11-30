# firmware 目录说明

这是 IAR EWARM 工程，入口：

```text
AAA.eww
```

## 工具链

- IAR EWARM 8.30.1（或兼容版本）
- TivaWare C Series 2.1.4.178
- 器件：TM4C123GH6PM

包含路径：

```text
C:\ti\TivaWare_C_Series-2.1.4.178\inc
C:\ti\TivaWare_C_Series-2.1.4.178\driverlib
```

## 主要文件

| 文件 | 作用 |
|---|---|
| `main.c` | 初始化、按键、LCD、UART 协议、START/STOP/DATA |
| `startup_tm4c.c` | 启动文件与中断向量（UART0 = IRQ5） |
| `model_inference.c/h` | 折叠归一化的 600→16→7 推理 |
| `model_weights_folded.h` | 模型权重（const，放 Flash） |
| `board_vectors.h` | 6 组板级预存向量 |
| `font_name.h` | 信息页 16×16 汉字 |
| `uc1701.c/h`、`hw_uc1701.h` | 12864 UC1701 LCD 驱动（MIT） |
| `uc1701_font_ascii.h` | 8×16 ASCII 字模（DejaVu Sans Mono） |
| `bsp.c` | 板级支持包 |
| `driverlib.a` | TivaWare 驱动库 |

> 版权说明：`driverlib.a` 属于 TI（BSD），见 `../THIRD_PARTY_NOTICES.md` 和 `../LICENSES/`。  
> `tm4c_irq.h` 是本项目独立编写的 MIT 最小中断头；`tm4c_cmsis.h` 只是兼容包装，原 Luminary 头文件不随仓库分发。  
> `uc1701.c/h`、`hw_uc1701.h` 已替换为按数据手册独立实现的 MIT 驱动；ASCII 字模来自 DejaVu Sans Mono。  
> `font_name.h` 由 Noto Sans SC（OFL 1.1）生成。

## 预编译文件

```text
prebuilt/workspace.map
```

公开包默认**不包含** `workspace.out`：它含 IAR 运行库，是否可再分发取决于 IAR 许可证。  
需要烧录时用 IAR 打开 `AAA.eww` 重新编译，或从发布者的私有 Release/网盘获取 `.out`。

## 引脚

| 功能 | 引脚 |
|---|---|
| LED 红/蓝/绿 | PF1 / PF2 / PF3 |
| 按键 PF0/PF4 | 低有效，内部弱上拉 |
| UART0 | PA0 RX / PA1 TX，115200 |
| LCD | SSI2：PB4 CLK、PB7 TX、PA5 CS、PB3 CD |
| 蜂鸣器 | PC5 / SPWM / M0PWM7，经 74HC1G14 驱动 |

## 注意

- PF0 默认锁定为 NMI，`main.c` 已做 `GPIOLOCK/GPIOCR` 解锁。
- LCD 的 `UC1701CharDispaly` 不能传空字符串 `""`，否则会读过字符串末尾；待机页用 `" "`。
- 模型权重和 LCD 驱动不要随意替换；替换模型后要同步更新 `model_weights_folded.h` 和 `board_vectors.h`。

---

## English Summary
This folder contains the IAR EWARM project for the TM4C123GH6PM firmware. Main components are main.c, model_inference.c/h, folded model weights, board vectors, the MIT UC1701 LCD driver, and a minimal MIT interrupt header. Open AAA.eww, select the Debug configuration, build, and flash. The public package does not include workspace.out (it contains IAR runtime modules); build it with IAR or obtain it from a private release. The workspace.map is included as build evidence.
