# ZPW-2000A 串口网页监控台

这是一个课程设计用的本地网页监控台：

- 读取 TM4C123GH6PM LaunchPad 的 COM10 串口日志；
- 在网页上实时显示 PF0/PF4、当前向量、分类结果、置信度和 energy；
- 从 `samples/test_samples.json` 随机抽取一条 600 维测试样本，在网页上画出波形；
- 可以把随机样本通过 UART 直接发送给单片机，并对比 PC/MCU 的预测结果。

> “发送到开发板”按钮已启用，固件已实现 START/STOP/PING/DATA/BEEP 协议。  
> 读取串口、显示心跳、随机样本预览、PC/MCU 预测一致性对比均已可用。

---

## 1. 运行环境

- Python：`03_Python_Runtime`（3.14.10 embeddable）
- 依赖：`pyserial 3.5`（已放在 `03_Python_Runtime/Lib/site-packages`）
- 网页：Python 标准库 `http.server`，不需要 Flask
- 浏览器：系统默认浏览器（Chrome / Edge 均可）
- **不需要 Chrome 内核、CEF、Electron、pywebview**

---

## 2. 运行方法

双击：

```
start_dashboard.bat
```

或在命令行：

```bat
cd 02_Python_Monitor
..\03_Python_Runtime\python.exe run_dashboard.py
```

默认串口：

- 端口：`COM10`
- 波特率：`115200`

如果串口号不同：

```bat
..\03_Python_Runtime\python.exe run_dashboard.py --com COM7
```

浏览器会自动打开：

```
http://127.0.0.1:8000/
```

如果 8000 被占用，程序会自动尝试 8001–8009。

每次运行会在 `../09_Logs/` 生成 `dashboard_YYYYMMDD_HHMMSS.txt`，记录串口连接、抽取了哪条样本（row/label/pc_pred）以及发送后的 MCU 结果；不记录 600 维原始值。

---

## 3. 目录结构

```
02_Python_Monitor/
├── run_dashboard.py          # 主程序：串口线程 + 网页服务
├── start_dashboard.bat       # 双击启动
├── samples/
│   └── test_samples.json     # 99 条随机测试样本（600 维 + 真实类别）
└── web/
    ├── index.html            # 页面结构
    ├── style.css             # 页面样式
    └── app.js                # 轮询状态、画波形、随机抽样
```

---

## 4. 页面功能

- **串口状态**：已连接 / 未连接 / 连接中；
- **板载按键**：PF0、PF4 的 HIGH/LOW；
- **当前向量**：`VEC0 Normal` 等；
- **模型输出**：类别、置信度、energy、NORMAL/FAULT/CHECK；
- **随机测试样本**：显示行号、真实类别、600 点波形，以及 PC 端 Tiny MLP 的预测/置信度/energy；
- **手动输入样本**：粘贴 600 个 0–701 的整数，格式/范围校验通过后发送；
  - 仅校验格式与范围，不验证数据来源、采集条件或真实性；
  - 通过校验不代表是真实轨道电路数据，也不代表模型结论可靠；
  - 非法输入不会发送，会写入 `09_Logs/dashboard_*.txt` 的 `INVALID` 行；
- **串口日志**：最近 100 行。

---

## 5. 已实现的 UART 双向协议

网页“发送到开发板”已经可用，不再禁用。

PC → 板子：

```text
DATA,<seq>,<600个0..701整数>,<checksum>\n
checksum = (seq + sum(values)) & 0xFFFFFFFF
```

板子 → PC：

```text
RX,<seq>,<class>,<pmax_milli>,<energy_centi>,<status>\n
```

错误：

```text
ERR,<seq>,<BADSEQ|BADLEN|BADVAL|BADSUM|NOTRUN>\n
```

板子还支持：

```text
START   -> ACK,START   （Python 启动时自动发送）
STOP    -> ACK,STOP    （Python 退出时自动发送）
PING    -> PONG
```

网页会显示：

- 真实类别；
- PC 预测；
- MCU 预测；
- 两者是否一致。

详细协议、资源占用和实测记录见 `../05_Documents/uart_protocol.md`。

---

## 5.1 稳定性测试计划

双向协议已经跑通，接下来做三项稳定性测试：

1. **连续运行 10 分钟**：看日志是否重复、丢失、解析错误；
2. **串口拔插**：拔掉 USB 后网页应显示“串口未连接”，插回后自动重连；
3. **开发板复位**：按复位键后应重新看到 `BOOT`，网页状态不崩。

当前 `snapshot` 里的 `receiving` 和 `data_age` 就是为这三项准备的：  
`serial_connected=true` 只代表 COM10 打开；`receiving=true` 才代表最近 3 秒真的收到了新行。

---

## 6. 备注

- 所有 Python 注释使用中文，风格与 `NAME.PY`、`PDF合并.PY` 保持一致。
- 不需要额外下载任何库；`pyserial` 已经在 `03_Python_Runtime` 里。
- 网页只监听 `127.0.0.1`，不会暴露到局域网。

---

## 7. 在 VSCodium 里一键运行

项目根目录已经准备好 `.vscode/tasks.json`。VSCodium 打开项目根目录后：

1. 按 **Ctrl+Shift+B**，选择默认任务 **“启动网页监控台”**；
2. 下方终端会显示串口和网页地址，浏览器自动打开；
3. 停止服务：点终端，按 **Ctrl+C**；
4. 其他任务：**Ctrl+Shift+P** → `Tasks: Run Task`，可选：
   - 启动网页监控台
   - 启动网页监控台（不自动开浏览器）
   - 打开监控网页
   - 检查嵌入式 Python 版本
   - 生成网页测试样本（系统 Python）
   - 读取 COM10 串口日志

VSCodium 自带的 Python 语法高亮已经够编辑用；运行用的是 `03_Python_Runtime\python.exe`，不依赖 VSCodium 的 Python 扩展。  
如果以后想要 F5 断点调试，再装 Python 扩展；当前用任务/终端运行即可。

## 8. 已经实测

用 `03_Python_Runtime\python.exe` 实际启动过：

- 串口：COM10 打开成功，`serial_connected = true`；
- 读到板子日志：`BOOT`、`GPIOF ...`、`VEC0 Normal ... status=NORMAL`、`HB PF0=LOW PF4=HIGH`；
- 网页 `/` 返回 200；
- 随机样本接口返回 600 个值，例如：
  ```
  row=21757 label=2 name=断轨 values=600
  ```

测试记录在 `../07_Test_Evidence/`。

> 打开网页时如果显示 `VEC` 为 `--`，是因为板子启动时的 `VEC0` 已经发过了，网页只收到了之后的心跳。按一下 PF4，网页就会显示新的 `VEC1`/类别/置信度。

---

## English Summary
This is a local web dashboard served by Python's standard http.server. It reads COM10 at 115200 baud, shows heartbeat/keys/vector/model output, draws one of 99 fixed samples, can send a sample to the board, and supports manual input of 600 integers (0-701). Manual input validates format and range only; it does not verify data source authenticity. Invalid manual input is rejected and logged under 09_Logs.
