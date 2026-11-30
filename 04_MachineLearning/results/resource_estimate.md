# Tiny MLP 资源估算（TM4C123GH6PM）

> **实际 IAR 链接结果已更新**：Flash 65,456 B（63.9 KiB，25.0%），SRAM map 占用 14,754 B（14.4 KiB，45.0%），
> 已烧录到 LaunchPad 并通过 UART 输出 `BOOT ZPW-2000A TINY-MLP`。
> 详见 `05_Documents/firmware_bringup.md` 与 `results/iar_build_summary.json`。
>
> 以下为 Python 侧架构估算；实际数字以 IAR map 为准。

> 由 `src/train_mlp.py` 生成。以下为**架构与文件大小估算**，不是上板实测。
> 目标：ARM Cortex-M4F，80 MHz，256 KB Flash，32 KB SRAM，单精度 FPU。

## 1. 模型结构

```
输入 600
  -> Linear 600x16 + bias 16
  -> ReLU
  -> Linear 16x7 + bias 7
  -> logits 7
```

- 参数量：**9,735**
- 其中第一层 600x16+16 = 9,616；第二层 16x7+7 = 119。
- 激活：ReLU。
- 输出：7 个 logits；需要概率时再做 softmax。

## 2. Flash 占用

| 项目 | 字节 | KiB |
|---|---:|---:|
| float32 权重 + 偏置 | 38,940 | 38.03 |
| 归一化 mean/std（显式） | 4,800 | 4.69 |
| **显式归一化合计** | **43,740** | **42.71** |
| 折叠归一化合计（推荐上板） | 38,940 | 38.03 |

说明：

- 显式归一化：C 代码先算 `(x - mean) / std`，再进入第一层。
- 折叠归一化：把 `mean/std` 预先折进第一层权重：
  `W1_folded = W1 / std`，`b1_folded = b1 - sum(W1 * mean / std)`。
  这样 C 代码可以直接用原始输入，省掉 600 次减法和除法。两种方式在 Python 中都已验证，
  最大绝对误差分别为 9.54e-07（显式）和 6.68e-06（折叠）。
- `models/model_weights.h` 的**源文本**约 163.1 KiB，
  这是十进制文本，不是编译后的 Flash 占用；编译后 `const float` 数组约 42.7 KiB。

## 3. SRAM 估算

| 缓冲区 | 字节 |
|---|---:|
| 输入 600 × float32 | 2,400 |
| 隐藏层 16 × float32 | 64 |
| logits 7 × float32 | 28 |
| 概率 7 × float32（可选） | 28 |
| **合计** | **2,520** |

再加函数栈、临时变量和调用开销，实际 SRAM 预计 **< 4 KiB**。32 KB SRAM 余量很大。
如果后续做 int8，输入/隐藏层可降到 600 B / 16 B 量级。

## 4. 计算量

- MACs：600×16 + 16×7 = **9,712**。
- 80 MHz、理想 1 MAC/cycle：0.121 ms。
- Cortex-M4F 的浮点乘加通常不是 1 cycle 吞吐；加上循环、取数、ReLU 和函数调用，
  实际预计 **0.2–0.5 ms/样本**。这是估算，需上板用 DWT cycle counter 实测。
- softmax 需要 7 次 `expf`；如果只做 argmax，可以完全不算 softmax。
  显示屏要显示概率时再算，开销相对 9,712 MACs 很小。

### 4.1 计算 / 估算 / 实测状态

| 项目 | 数值 | 状态 |
|---|---:|---|
| MACs | 9,712 | 已计算 |
| 理想 1 MAC/cycle @80 MHz | 0.121 ms | 理论计算 |
| 预计推理时间 | 0.2–0.5 ms | 初步估计 |
| **MCU 实测推理时间** | **待测** | **未完成** |
| Flash const（折叠） | 38,940 B | 已由 `sizeof` 验证（PC） |
| 折叠版 PC 目标文件 text | 38,976 B | `size` 实测（含少量引用/对齐） |
| **MCU 链接后 Flash** | **待测** | **未完成（需 .map）** |
| SRAM 缓冲区 | 2,520 B | 估算 |
| **MCU 实测栈深度** | **待测** | **未完成** |

> 全量 10,500 条 C/Python 一致性、折叠归一化验证、三色灯阈值边界见
> `docs/deployment_notes.md`。在 MCU 实测之前，报告里不能把 0.2–0.5 ms 写成“实测”。

## 5. 结论

- Flash：显式归一化约 **42.7 KiB**，折叠后约 **38.0 KiB**，
  均远小于 256 KB。
- SRAM：**< 4 KiB**，远小于 32 KB。
- 计算量：约 **9,712 MACs**，80 MHz 下预计 **0.2–0.5 ms** 量级。
- 结论：**Tiny MLP 可以可靠运行在 TM4C123GH6PM 上**，不需要外部 RAM 或大型运行时。
- 注意：以上是资源可行性分析，不代表模型在现场数据上的泛化能力；数据集审计已说明
  当前 CSV 是“基础波形 + 二值噪声”的副本集合。

## 6. 上板前需要实测的项目

1. 用 DWT cycle counter 测单次推理周期数。
2. 用 `sizeof()` 确认 `const` 数组实际占用。
3. 用示波器/GPIO 翻转测推理耗时。
4. 对比 C 输出与 `models/test_vectors.h` 中的 Python 期望值。
5. 测最坏情况栈深度。

---

## English Summary
This note estimates model and firmware resource usage. The final IAR build uses 65,456 B Flash (63.9 KiB, 25.0%) and 14,754 B SRAM (14.4 KiB, 45.0%), including a 4 KiB stack. The model has 9,735 parameters; folded float32 weights are about 38 KiB. The MCU inference time is an estimate, not a measured value.
