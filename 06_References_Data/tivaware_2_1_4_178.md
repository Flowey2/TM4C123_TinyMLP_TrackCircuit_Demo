# TivaWare C Series 2.1.4.178 官方下载与安装指南

本指南用于获取本项目所依赖的德州仪器（TI）官方固件库与外设驱动包 **`TivaWare_C_Series-2.1.4.178`**。

---

## 1. 官方下载地址

请根据网络环境任选其一打开 TI 官方历史版本下载页：

* **TI 中国站（推荐国内访问）**：  
  [https://www.ti.com.cn/tool/cn/download/SW-TM4C/2.1.4.178](https://www.ti.com.cn/tool/cn/download/SW-TM4C/2.1.4.178)
* **TI 国际站**：  
  [https://www.ti.com/tool/download/SW-TM4C/2.1.4.178](https://www.ti.com/tool/download/SW-TM4C/2.1.4.178)

> **备选入口**：若上述直达链接因页面改版跳转，可访问 TI 官网搜索 **`SW-TM4C`**，进入产品页后点击 **“查看所有版本 (View all versions)”**，在历史列表中选择 **`2.1.4.178`**。

---

## 2. 认准需要下载的版本文件

进入 `2.1.4.178` 下载列表后，页面会提供多个子安装包，**请务必下载完整版**：

* **目标文件名**：`SW-TM4C-2.1.4.178.exe`
* **文件大小**：约 `167 MB`（`171,094 KB`）
* **说明**：此版本包含完整的 `driverlib`、`inc`、板级支持包、工具源码及全套例程。

> **避坑提示**：切勿误下 `SW-TM4C-DRL-2.1.4.178.exe`（仅包含外设驱动库的精简版，缺少板级例程和部分工具，会导致工程编译缺文件）。

---

## 3. 下载步骤（含 TI 账号与出口管制审核）

由于该软件包包含加密算法库与 USB 协议栈，TI 官网强制要求登录后通过出口合规审核方可下载：

1. **登录 / 注册 myTI 账号**  
   在下载页面点击 `SW-TM4C-2.1.4.178.exe` 右侧的 **下载 (Download)** 按钮，系统会跳转至登录界面。若无账号，使用常用邮箱免费注册一个 `myTI` 账号即可。
2. **填写出口管制审核表单（Export Control）**  
   登录后会自动弹出用途声明表单，按实际情况勾选即可：
   * **使用目的 / 行业**：选择学术研究、教育实验或民用电子开发（如 *Education / Academic* 或 *Industrial*）。
   * **是否涉及军工/受限用途**：全部勾选 **否 (No)**。
   * **所在国家/地区**：按实际所在地区填写（地址栏填写学校或公司信息即可）。
3. **获取下载链接**  
   提交表单后通常 **1 分钟内** 审核自动通过，页面会直接弹出下载或将有效下载链接发送至你的注册邮箱，点击即可开始下载 `.exe` 安装包。

---

## 4. 安装路径与目录校验

1. 双击运行下载好的 `SW-TM4C-2.1.4.178.exe`（本质为自解压安装包）。
2. **安装路径请保持默认**，确保解压后的根目录为：
   ```text
   C:\ti\TivaWare_C_Series-2.1.4.178
   ```
   > **提示**：该目录为绿色免注册表结构。一旦在一台电脑上解压完成，可直接将整个 `TivaWare_C_Series-2.1.4.178` 文件夹打包拷贝给其他同学使用，无需重复走官网审核流程。
3. **校验安装是否完整**：打开 `C:\ti\TivaWare_C_Series-2.1.4.178`，确认内部包含以下核心子目录即表示准备就绪：
   * `driverlib`（外设驱动库源码与编译好的 `.lib`）
   * `inc`（芯片寄存器与中断向量头文件）
   * `examples`（LaunchPad 与芯片官方例程）
   * `utils`（串口打印 `uartstdio` 等常用工具源码）

---

## English Summary
This note explains how to download and install TI TivaWare C Series 2.1.4.178. The TI download requires a myTI account and an export-control questionnaire, so it cannot be fully automated. Install it to C:\ti\TivaWare_C_Series-2.1.4.178 and keep the default inc/ and driverlib/ paths.
