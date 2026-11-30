# UART 双向协议与 Python 启停控制（已实现）

> 目标：Python 启动时让单片机进入工作状态，退出时让单片机待机；网页可以把随机样本发给板子推理，并对比 PC/MCU 结果。

---

## 1. 帧格式

### PC → 单片机

```text
DATA,<seq>,<v0>,<v1>,...,<v599>,<checksum>\n
```

- `seq`：递增序号，1..2^32-1；
- `v0..v599`：600 个十进制整数，范围 0–701；
- `checksum`：`(seq + sum(v0..v599)) & 0xFFFFFFFF`，8 位十六进制。

示例：

```text
DATA,17,450,451,...,450,0x0001A2B3\n
```

### 单片机 → PC

```text
RX,<seq>,<class>,<pmax_milli>,<energy_centi>,<status>\n
```

- `pmax_milli = round(pmax * 1000)`；1000 表示 100.0%；
- `energy_centi = round(energy * 100)`；
- `status`：`NORMAL` / `FAULT` / `CHECK`。

示例：

```text
RX,17,2,1000,-1228,FAULT
```

### 错误回包

```text
ERR,<seq>,<code>\n
```

`code`：`BADSEQ` / `BADLEN` / `BADVAL` / `BADSUM` / `NOTRUN`。

### 启停命令

| 命令 | 作用 | 回包 |
|---|---|---|
| `START\n` | 进入工作状态，恢复当前向量画面 | `VEC...` + `ACK,START` |
| `STOP\n` | 进入待机，LED 全灭，LCD 显示 STANDBY | `ACK,STOP` |
| `PING\n` | 链路探测 | `PONG` |
| `BEEP\n` | 测试蜂鸣器（80ms×2） | `ACK,BEEP` |

---

## 2. 固件实现

改动文件：

- `startup_tm4c.c`：补充外设中断向量，UART0 放在 IRQ5；
- `main.c`：
  - UART0 接收中断 + 4KB 环形缓冲；
  - `START` / `STOP` / `PING` / `DATA` 解析；
  - 600 个数、范围、checksum 校验；
  - 校验通过后调用现有 `mlp_forward`；
  - 更新 LED/LCD，回 `RX` / `ERR`。

没有改：

- `model_inference.c/h`；
- `model_weights_folded.h`；
- `uc1701.c/h`；
- 模型权重、训练数据、归一化参数。

### 资源占用（IAR 8.30.1 实际链接）

| 项目 | 数值 |
|---|---:|
| code | 9,220 B |
| readonly data | 56,236 B |
| readwrite data（含 4K CSTACK） | 14,754 B |
| Flash 合计 | 65,456 B（63.9 KiB，25.0%） |
| SRAM 合计 | 14,754 B（14.4 KiB，约 45.0%） |

---

## 3. Python 启停控制

- 串口线程打开 COM10 后自动发送 `START`；
- 网页退出（Ctrl+C / 正常结束）时发送 `STOP`；
- 串口线程 `finally` 也会补发一次 `STOP`；
- 发送样本时：
  1. 生成 `seq`；
  2. 清空旧回包；
  3. 发 `DATA...`；
  4. 等待同序号 `RX` 或 `ERR`，超时 6 秒。

> 强制结束进程（任务管理器/Task Kill）时可能来不及发 `STOP`；此时板子会继续运行。后续可加“长时间没有 PING 就自动待机”的看门狗。

---

## 4. 实测记录

`../07_Test_Evidence/protocol_test.txt`：

```text
1) PING
  RX: PONG
  -> PONG
2) STOP
  RX: ACK,STOP
  -> ACK,STOP
3) START
  RX: VEC0 Normal pred=0 pmax=100.0% energy=-10.1 status=NORMAL
  RX: ACK,START
  -> ACK,START
4) DATA 正常帧
  TX len: 2297
  RX: RX,1,0,1000,-1011,NORMAL
  -> RX,1,0,1000,-1011,NORMAL
5) DATA 错误校验
  RX: ERR,2,BADSUM
  -> ERR,2,BADSUM
6) STOP
  RX: ACK,STOP
  -> ACK,STOP
```

### 网页发送实测

```json
{
  "ok": true,
  "seq": 1,
  "mcu": {
    "pred": 2,
    "pmax": 100.0,
    "energy": -12.28,
    "status": "FAULT"
  },
  "sample_row": 21652
}
```

PC 预测也是 2，MCU 一致。

---

## 5. 已知问题与后续

1. **空字符串 LCD bug**：`UC1701CharDispaly` 的 `do...while` 会读过字符串末尾；STOP 页面原来传 `""` 会导致越界访问字体数组并复位。已改成 `" "`。
2. **强制结束 Python 不会发 STOP**：需要后续加 PING 超时待机。
3. **只测了少量样本**：还需要按类别批量测试、坏帧/半帧、序号错位、连续 10 分钟。
4. **模型输出卡片刷新延迟**：网页每 500ms 轮询；发送成功后最多 0.5 秒更新。
5. **上板 LED/LCD 肉眼确认**：UART/HTTP 已证明推理链路，但实际灯色和 LCD 仍需观察。

---

## English Summary
The host sends ASCII lines: DATA,<seq>,<600 values>,<checksum>, plus START/STOP/PING/BEEP. The board returns RX,<seq>,<class>,<pmax_milli>,<energy_centi>,<status>, or ERR,<seq>,<reason>. The checksum is (seq + sum(values)) & 0xFFFFFFFF. The dashboard opens the port, sends START, and sends STOP on exit.
