# PF0/PF4 按键无响应排查记录

> 目标板：TM4C123GH6PM LaunchPad + Tiva_PB + UC1701  
> 现象：UART 能收到 BOOT/VEC0，但按 PF4/PF0 无响应。  
> 结论：**不是 PF4 坏，而是 PF0 锁定导致 PF0 恒为 0，旧代码卡在 `while(PF0==0)` 等释放，主循环永远回不到 PF4。**

---

## 1. 修改前的直接证据

在 `main.c` 的 GPIO 初始化之后、LCD 初始化之前，加入一次性寄存器打印：

```c
GPIOF LOCK=00000001 CR=000000FE AFSEL=00000000 DIR=0000000E
      PUR=00000010 DEN=0000001E DATA=00000010
```

逐位解释：

| 寄存器 | 值 | 含义 |
|---|---|---|
| `LOCK` | `0x00000001` | **PF0 仍处于锁定状态** |
| `CR` | `0x000000FE` | 只有 PF1–PF7 被 commit，**PF0 的 bit0 没有置位** |
| `AFSEL` | `0` | 全部是 GPIO 功能 |
| `DIR` | `0x0E` | PF1/PF2/PF3 输出；PF0/PF4 输入 |
| `PUR` | `0x10` | **只有 PF4 上拉生效；PF0 上拉没生效** |
| `DEN` | `0x1E` | **PF0 数字输入没使能**；PF4 使能 |
| `DATA` | `0x10` | PF4 读到高（正常）；**PF0 读到 0** |

所以：

- PF0 的锁定没有被解除，`GPIOPinTypeGPIOInput` / `GPIOPadConfigSet` 对 PF0 的配置**没有真正生效**；
- PF0 读到低，旧代码 `button_pressed(GPIO_PIN_0)` 会进入 `while (GPIOPinRead(PF0) == 0);`；
- 主循环第一次执行到 PF0 就永远卡住，PF4 即使正常也再没机会被扫描。

---

## 2. 旧代码位置

修改前 `main.c`：

```c
static int button_pressed(uint8_t pin)
{
    if (GPIOPinRead(GPIO_PORTF_BASE, pin) == 0) {
        SysCtlDelay(SysCtlClockGet() / 60);   /* ~50 ms */
        if (GPIOPinRead(GPIO_PORTF_BASE, pin) == 0) {
            while (GPIOPinRead(GPIO_PORTF_BASE, pin) == 0) {
                /* wait for release */        /* <-- PF0 恒 0 时死循环 */
            }
            return 1;
        }
    }
    return 0;
}
```

GPIO 初始化：

```c
GPIOPinTypeGPIOInput(GPIO_PORTF_BASE, GPIO_PIN_0 | GPIO_PIN_4);
GPIOPadConfigSet(GPIO_PORTF_BASE, GPIO_PIN_0 | GPIO_PIN_4,
                 GPIO_STRENGTH_2MA, GPIO_PIN_TYPE_STD_WPU);
```

TivaWare 的 `GPIOPinTypeGPIOInput` **不会自动解锁 PF0**；PF0 默认是 NMI 且被 lock。

---

## 3. 最小修复

### 3.1 显式解锁/commit PF0

在 `GPIOPinTypeGPIOInput` 之前加：

```c
HWREG(GPIO_PORTF_BASE + GPIO_O_LOCK) = GPIO_LOCK_KEY;  /* 0x4C4F434B */
HWREG(GPIO_PORTF_BASE + GPIO_O_CR)  |= GPIO_PIN_0;
HWREG(GPIO_PORTF_BASE + GPIO_O_LOCK) = 0;
```

然后：

```c
GPIOPinTypeGPIOInput(GPIO_PORTF_BASE, GPIO_PIN_0 | GPIO_PIN_4);
GPIOPadConfigSet(GPIO_PORTF_BASE, GPIO_PIN_0 | GPIO_PIN_4,
                 GPIO_STRENGTH_2MA, GPIO_PIN_TYPE_STD_WPU);
```

### 3.2 改成非阻塞边沿扫描

删除旧的 `while` 等释放逻辑，改为：

```c
static uint8_t key_last = 0x11;

static int key_falling_edge(uint8_t pin, uint8_t keys)
{
    if ((key_last & pin) && !(keys & pin)) {
        SysCtlDelay(SysCtlClockGet() / 200);   /* ~15 ms @80MHz */
        if (!(GPIOPinRead(GPIO_PORTF_BASE, pin) & pin)) {
            return 1;
        }
    }
    return 0;
}
```

主循环：

```c
keys = GPIOPinRead(GPIO_PORTF_BASE, GPIO_PIN_0 | GPIO_PIN_4) &
       (GPIO_PIN_0 | GPIO_PIN_4);

if (key_falling_edge(GPIO_PIN_4, keys)) { ... 下一个向量 ... }
if (key_falling_edge(GPIO_PIN_0, keys)) { ... 切页 ... }

key_last = GPIOPinRead(GPIO_PORTF_BASE, GPIO_PIN_0 | GPIO_PIN_4) &
           (GPIO_PIN_0 | GPIO_PIN_4);
```

这样即使某个键恒低，也不会阻塞主循环；松开后重新武装边沿。

### 3.3 加 UART 诊断

- 启动时打印 `GPIOF LOCK/CR/AFSEL/DIR/PUR/DEN/DATA`；
- 每次按键边沿打印 `KEY PF4` / `KEY PF0`；
- 主循环每约 0.3 s 打印 `HB PF0=x PF4=y`。

---

## 4. 修改后的证据

修改后 UART 输出：

```text
GPIOF LOCK=00000001 CR=000000FF AFSEL=00000000 DIR=0000000E
      PUR=00000011 DEN=0000001F DATA=00000010
VEC0 Normal pred=0 pmax=100.0% energy=-10.1 status=NORMAL
LOOP START
HB PF0=0 PF4=1
HB PF0=0 PF4=1
...
```

变化：

- `CR=0xFF`：PF0 已 commit；
- `PUR=0x11`：PF0/PF4 上拉都生效；
- `DEN=0x1F`：PF0 数字输入已使能；
- 心跳持续输出：**主循环没有被阻塞**；
- PF4=1：PF4 释放时为高，正常；
- PF0=0：**PF0 仍然读低**。

PF0 仍然为 0 的可能原因：

1. 测试时 SW2 仍被按住/卡住；
2. Tiva_PB 扩展板或外部电路把 PF0 拉低；
3. PF0 的 NMI 功能仍在外围影响（已解锁/commit，但外部低电平仍可能触发 NMI）。

需要用户确认：

- 松开 PF0 后，心跳是否变成 `HB PF0=1 PF4=1`；
- 按 PF4 是否打印 `KEY PF4` 并切换向量；
- 如果 PF0 松开仍为 0，检查 SW2 是否卡住、Tiva_PB 是否连接了 PF0、是否有跳线/外部下拉。

---

### 4.0 干净启动日志（从 BOOT 开始）

清空 COM10 缓冲、重新下载/复位后，完整输出：

```text
BOOT ZPW-2000A TINY-MLP
GPIOF LOCK=00000001 CR=000000FF AFSEL=00000000 DIR=0000000E
      PUR=00000011 DEN=0000001F DATA=00000010
VEC0 Normal pred=0 pmax=100.0% energy=-10.1 status=NORMAL
LOOP START
HB PF0=LOW PF4=HIGH
HB PF0=LOW PF4=HIGH
...
```

判断：

- `LOOP START` 和连续 `HB`：**主循环在跑**，不是初始化卡死，也不是 LCD 永久阻塞；
- `PF4=HIGH`：PF4 释放时为高，GPIO 配置正常；
- `PF0=LOW`：PF0 仍然被外部拉低（或按键被按住）；
- `CR=0xFF / PUR=0x11 / DEN=0x1F`：PF0 的解锁、上拉、数字使能都已生效。

### 4.0.1 关于“只能变红”

当前 6 个向量的顺序是：

| 索引 | 向量 | 预期灯色 |
|---:|---|---|
| 0 | Normal | 绿 |
| 1 | Fault-1 | 红 |
| 2 | Fault-3 | 红 |
| 3 | Fault-6 | 红 |
| 4 | Drop80-N | 蓝 |
| 5 | Drop80-F5 | 蓝 |

所以如果只按 1–2 次 PF4，看到的确实都是红色；**第 4 次按 PF4 才到蓝色**。  
请按住 PF4 约 0.5 s 再松开，连续按 4 次，观察串口是否依次出现：

```text
KEY PF4
VEC1 ...
KEY PF4
VEC2 ...
KEY PF4
VEC3 ...
KEY PF4
VEC4 ... status=CHECK
```

如果串口完全没有 `KEY PF4`，再查 PF4 硬件/扩展板；如果 `HB PF4` 在按住时变成 `LOW` 但没有 `KEY PF4`，才是边沿检测问题。

### 4.1 LCD 刷新不是主因，但会影响“快按”

`UC1701Init(60000)` 的 SPI 时钟是 60 kHz：

- `UC1701Clear()` 写 8×128 = 1024 字节，约 136 ms；
- 4 行 × 16 字符 × 16 字节 = 1024 字节，约 136 ms；
- 一次 `draw_model_page()` 约 **270 ms**。

心跳一直输出，说明主循环没有被 LCD 永久阻塞；但如果按键按下/松开都发生在 270 ms 的 LCD 刷新期间，边沿可能被错过。

建议：

- 先按住 PF4 约 0.5 s 再松开，确认是否能触发；
- 如果仍觉得迟钝，把 `UC1701Init(60000)` 改成 `UC1701Init(1000000)`（1 MHz）再测试；UC1701 支持更高 SPI 时钟，页面刷新会降到约 16 ms。

---

## 5. 当前结论

- **明确故障原因**：PF0 锁定（`LOCK=1`、`CR bit0=0`）导致 PF0 配置无效、恒读 0；旧代码的 `while(PF0==0)` 阻塞主循环，PF4 因此也得不到响应。
- **不是 PF4 硬件坏**：PF4 的 `PUR/DEN/DATA` 都正常（`0x10` / `0x1E` / `0x10`）。
- **修复已完成**：PF0 解锁/commit + 非阻塞边沿扫描 + UART 心跳/按键日志。
- **待确认**：PF0 外部电平；如果松开仍为 0，属于硬件/扩展板问题，不是软件锁。

---

## 6. 相关文件

- 当前固件：`../01_Firmware_IAR/main.c`
- 串口证据：`../07_Test_Evidence/final_test.txt`、`../07_Test_Evidence/uart_boot.txt`
- 编译证据：`../07_Test_Evidence/final_firmware_build.txt`
- 网页串口工具：`../02_Python_Monitor/run_dashboard.py`

---

## English Summary
This note records the PF0/PF4 debugging session. PF0 is locked as NMI by default; the fix unlocks and commits PF0, enables the pull-up and digital input, and replaces the blocking while(PF0==0) loop with non-blocking edge detection. The UART heartbeat proves the main loop is not blocked.
