# 文档目录

- `hardware_pinmap.md`：本项目实际使用的引脚（LED、按键、UART、LCD、蜂鸣器）。
- `uart_protocol.md`：UART 双向协议、START/STOP/PING/BEEP、实测记录。
- `button_debug.md`：PF0/PF4 按键无响应排查（PF0 锁定 + 阻塞等待）。
- `firmware_bringup.md`：IAR 工程接入、编译、烧录、资源占用。
- `driver_replacement.md`：UC1701 驱动和 `tm4c_irq.h` 的开源替换说明、兼容性验证和回滚方法。
- `label_mapping.md`：标签映射的推定状态（provisional）。
- `paper_review.md`：UNet-LSTM 论文精读与局限。

推荐阅读顺序：

1. `hardware_pinmap.md`
2. `uart_protocol.md`
3. `firmware_bringup.md`
4. `../04_MachineLearning/README.md`

---

## English Summary
This folder contains hardware pin notes, UART protocol, firmware bring-up notes, button debugging notes, label-mapping caveats, paper review notes and the driver replacement record. The English sections in those files summarize the key technical points; the Chinese text remains the primary detailed record.
