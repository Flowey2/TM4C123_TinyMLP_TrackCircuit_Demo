# 硬件引脚速查

本页只记录本项目实际使用到的引脚，属于事实性接线表。  
板卡厂商的完整原理图/快速指南未随仓库分发，请从购买渠道或课程提供方获取。

## 1. 主控与扩展板

| 项目 | 内容 |
|---|---|
| 主控 | TI TM4C123GH6PM（Cortex-M4F，80 MHz） |
| 开发板 | TI Tiva C LaunchPad（EK-TM4C123GXL 兼容） |
| 扩展板 | DY-TIVA-PB V3.0 |
| 晶振 | 16 MHz（PLL 后 80 MHz） |

## 2. 板载 LED 与按键

| 功能 | 引脚 | 方向 | 说明 |
|---|---|---|---|
| 红色 LED | PF1 | 输出 | 故障 |
| 蓝色 LED | PF2 | 输出 | 不确定/降质 |
| 绿色 LED | PF3 | 输出 | 正常 |
| 按键 1 | PF0 | 输入 | 低有效，内部弱上拉；PF0 默认是 NMI，需先解锁 |
| 按键 2 | PF4 | 输入 | 低有效，内部弱上拉 |

## 3. UART0

| 功能 | 引脚 | 参数 |
|---|---|---|
| UART0 RX | PA0 | 115200，8N1 |
| UART0 TX | PA1 | 115200，8N1 |

## 4. UC1701 12864 LCD（SSI2）

| 功能 | 引脚 | 说明 |
|---|---|---|
| SPI 时钟 | PB4 / SSI2CLK | SSI2，Mode 3，8 位，MSB first |
| SPI MOSI | PB7 / SSI2TX | 数据输出 |
| 片选 CS | PA5 | GPIO 输出，高无效 |
| 命令/数据 CD | PB3 | GPIO 输出 |
| 复位 | 未单独定义 | 由板级复位/上电复位处理 |

## 5. 蜂鸣器

| 功能 | 引脚 | 说明 |
|---|---|---|
| 蜂鸣器驱动 | PC5 / SPWM / M0PWM7 | 约 2.7 kHz PWM，经 74HC1G14 驱动 |

## 6. 参考资料

- TI TM4C123GH6PM Datasheet：<https://www.ti.com/product/TM4C123GH6PM>
- TI TivaWare C Series：<https://www.ti.com/tool/SW-TM4C>
- DY-TIVA-PB 扩展板资料：请向板卡供应商或课程提供方索取（未随仓库分发）

---

## English Summary
This is the factual pin map used by the project: LEDs on PF1/PF2/PF3, keys on PF0/PF4, UART0 on PA0/PA1, UC1701 LCD on SSI2 (PB4 clock, PB7 MOSI, PA5 CS, PB3 CD), and the buzzer on PC5/SPWM/M0PWM7. Full vendor schematics are not redistributed; obtain them from the board vendor or course provider.
