# 开源发布检查清单

本文件只针对“把 `TM4C123_TinyMLP_TrackCircuit_Demo` 推到 GitHub / Gitee 等平台”这一件事。

## 1. 体积与平台限制（必须先看）

当前开源副本约 **416 MB**；原完整 T 约 **1.18 GB**。

| 目录 | 大小 | 问题 |
|---|---:|---|
| `03_Python_Runtime/` | 约 320 MB | 副本已移除 torch；原完整版 726 MB，其中 `torch_cpu.dll` 252.7 MB |
| `08_VSCodium/` | 已删除 | 原来 385 MB，`VSCodium.exe` 177.8 MB；需要时从 Release 恢复 |
| `04_MachineLearning/data/seven_class.csv` | 57.5 MB | 未超 100 MB，但仓库会比较大 |
| `06_References_Data/` | 约 1.5 MB | 已移除高风险 PDF/DOC |

**结论：不要把整个运行时直接 `git add .` 推到 GitHub；`.gitignore` 已排除 03/08，代码仓库约 68 MB。**  
仓库根目录的 `.gitignore` 已经默认排除：

```text
03_Python_Runtime/
08_VSCodium/
__pycache__/
*.pyc
09_Logs/*.txt
```

推荐做法：

- Git 仓库只放：源码、文档、数据、模型、结果、固件工程；
- `03_Python_Runtime` 和 `08_VSCodium` 作为 **Release 附件 zip** 提供，或让使用者按 `requirements.txt` 自己装；
- 如果一定要进 Git，使用 Git LFS，并确认平台 LFS 配额。

## 2. 推荐发布步骤

```bat
cd TM4C123_TinyMLP_TrackCircuit_Demo
git init
git add .
git status
```

确认 `git status` 里**没有**：

```text
03_Python_Runtime/
08_VSCodium/
__pycache__/
*.pyc
09_Logs/*.txt
```

然后：

```bat
git commit -m "TM4C123 Tiny MLP track circuit demo"
git branch -M main
git remote add origin <你的仓库地址>
git push -u origin main
```

如果平台提示 CSV 太大，再考虑：

```bat
git lfs install
git lfs track "04_MachineLearning/data/*.csv"
git add .gitattributes
```

## 3. 发布前必须确认的版权项

- [x] 数据集：CC BY 4.0，已在 `THIRD_PARTY_NOTICES.md` 和 `Dataset_Source.md` 署名。
- [x] UNet-LSTM 论文：CC BY 4.0，已保留 PDF 和署名。
- [x] 中文综述：未随仓库分发，仅作可选背景；不是数据集来源，也不参与标签映射。
- [x] 厂商原理图/快速指南：未随仓库分发。
- [x] 课程实验指导书：未随仓库分发。
- [x] 个人姓名/班级字库：已替换为“嵌入式课程设计作品展”。
- [x] `uc1701.c` / `uc1701.h` / `hw_uc1701.h`：已替换为按数据手册独立实现的最小 MIT 驱动，原课程/厂商文件已移出仓库。
- [x] `uc1701_font_ascii.h`：由 DejaVu Sans Mono 生成的 8×16 ASCII 位图，字体许可证宽松。
- [x] `tm4c_cmsis.h`：已替换为 MIT 的 `tm4c_irq.h` + 兼容包装；原 Luminary 头文件不随仓库分发。旧头/新头双构建、双烧录验证通过。
- [x] `prebuilt/workspace.out`：**公开包已移出**；它含 IAR 运行库，暂不作为公开附件。需要时用 IAR 重新编译，或放私有 Release/网盘。
- [x] 第三方库：均为 BSD/MIT/Apache/PSF 等宽松许可证，详见 `THIRD_PARTY_NOTICES.md`。

## 4. 个人信息

已处理：

- 已删除/替换 LCD 信息页中的个人姓名和班级；
- 已清理 `__pycache__` 中残留的旧姓名；
- 已清理 `07_Test_Evidence`、`prebuilt/workspace.map`、`results/data_audit.json` 中的 `C:\Users\...` 绝对路径，改成 `<T>` / `<TEMP>` / 相对路径。

发布前再跑一次：

```bat
findstr /S /I /C:"C:\Users" /C:"Desktop" /C:"@qq.com" /C:"@163.com" *.*
```

应只剩二进制/许可证中的无关匹配，或完全没有。  
如果 Fork 后自己改过代码，也要检查自己新加的注释、日志和截图。

## 5. 许可证

- 本项目原创代码：MIT，见 `LICENSE`。
- 第三方内容：见 `THIRD_PARTY_NOTICES.md`。
- 如果你希望用 Apache-2.0 或 GPL，替换 `LICENSE` 即可；当前新驱动/新头文件都是 MIT，不再依赖旧的 Luminary 头。

## 6. 日志

`09_Logs/` 默认只保存在本机，不提交。  
如果要把某次日志作为测试证据发布：

```bat
git add -f 09_Logs/run_all_20261130_201501.txt
```

先打开检查，确保没有 COM 以外的个人信息（当前日志只记录 row/label/预测结果，不记录 600 维原始值）。

## 7. 运行时/大文件怎么给别人

公开仓库只放代码（约 68 MB）。以下内容作为 **Release 附件**，不进 Git：

| Release 附件 | 解压到 | 必需 |
|---|---|---|
| `03_Python_Runtime.zip` | `03_Python_Runtime/` | 是（监控台/训练） |
| `08_VSCodium.zip` | `08_VSCodium/` | 否（用自己 VS Code 也行） |
| `07_Test_Evidence.zip` | `07_Test_Evidence/` | 否（07 只有几十 KB，建议直接放仓库） |

发布后，可以直接双击：

```text
setup_release.bat
```

如果脚本里的 `ReleaseBase` 还是占位符，它会提示你粘贴 Release 地址：

```text
https://github.com/<your-account>/<your-repo>/releases/download/v1.0
```

也可以提前修改 `setup_release.ps1` 顶部，或者用参数：

```bat
setup_release.bat -ReleaseBase "https://github.com/you/repo/releases/download/v1.0"
```

它会：

1. 下载对应 zip；
2. 解压到项目根目录；
3. 如果恢复了 `08_VSCodium`，自动安装：
   - `ms-ceintl.vscode-language-pack-zh-hans`（中文）
   - `ms-python.python`（Python）
   - `ms-python.debugpy`
   - `ms-python.vscode-python-envs`
4. 打印 TivaWare / IAR 官方下载链接；
5. 不会下载厂商 PDF、课程指导书、中文论文（这些不随项目分发）。

> 脚本开头会提示：继续即表示同意 Python / VSCodium / 扩展的上游许可证。  
> 它不是正式 EULA，只是尽到提示义务；真正使用请遵守各软件许可证。

### 7.1 建议拆成两个运行时

`03_Python_Runtime` 里最大的是：

```text
Lib\site-packages\torch\lib\torch_cpu.dll   252.7 MB
```

它是 **PyTorch CPU 计算后端 DLL**，只有训练/导出/`run_all.py` 全流程才需要。  
**网页监控台不需要它**，监控台只用 Python 标准库 + pyserial。

所以可以拆：

- `03_Python_Runtime_Dashboard.zip`：Python + pyserial，约 20–30 MB，给只演示板子/网页的人；
- `03_Python_Runtime_ML.zip`：完整 726 MB，给要训练/导出的人。

这样大多数同学不用下 726 MB。

打包示例（建议输出到 D 盘，别占 C 盘）：

```powershell
$out = "D:\TM4C123_release"
New-Item -ItemType Directory -Force $out | Out-Null
Compress-Archive -Path ".\03_Python_Runtime" -DestinationPath "$out\03_Python_Runtime.zip"
Compress-Archive -Path ".\08_VSCodium" -DestinationPath "$out\08_VSCodium.zip"
```

`Compress-Archive` 对 1 GB 级别的目录会比较慢；如果 C 盘紧张，先把输出目录放 D 盘。

### 7.1.1 更轻的方案：让脚本自己 pip 装

开源副本已经把 `torch` 单独移出（省约 400 MB），当前 `03_Python_Runtime` 约 **320 MB**。  
如果不想上传/下载完整运行时，可以用：

```bat
setup_pip.bat -Mode Dashboard
```

它会：

1. 如果 `03_Python_Runtime` 不存在，下载官方 Python 3.14.10 embeddable（约 12 MB）；
2. 解压并启用 `Lib\site-packages`；
3. 下载 `get-pip.py` 并安装 pip；
4. 安装 `requirements-dashboard.txt`，只装 `pyserial`。

结果约 **30 MB**，足够跑网页监控台、随机样本、手工输入、发板子。

需要训练/导出时，只补 torch：

```bat
setup_pip.bat -Mode Torch
```

或者一次性补完整 ML 栈：

```bat
setup_pip.bat -Mode ML
```

它会安装 `requirements.txt` 的完整 ML 栈（numpy/pandas/scipy/sklearn/matplotlib/torch），约 1 GB，依赖网络和磁盘空间。

> 注意：这是让**用户自己从 python.org / PyPI 下载**，项目不重新分发 Python 或这些包；脚本开头会提示遵守上游许可证。

### 7.2 VSCodium 扩展

当前便携 VSCodium 本身没有装扩展；你系统 VS Code 里有这些，但 VSCodium 需要重新装：

- 中文：`ms-ceintl.vscode-language-pack-zh-hans`
  <https://open-vsx.org/extension/ms-ceintl/vscode-language-pack-zh-hans>
- Python：`ms-python.python`
  <https://open-vsx.org/extension/ms-python/python>
- 调试：`ms-python.debugpy`
  <https://open-vsx.org/extension/ms-python/debugpy>
- Python 环境：`ms-python.vscode-python-envs`
  <https://open-vsx.org/extension/ms-python/vscode-python-envs>

`ms-python.vscode-pylance` 不在 Open VSX；VSCodium 里没有 Pylance，Python 基本编辑/运行仍然可用，想要完整 IntelliSense 可以用正式 VS Code。

### 7.3 不建议把 `07_Test_Evidence` 弄空

`07_Test_Evidence` 只有几十 KB，是编译/协议/一致性证据，不是体积瓶颈。  
把它弄空再下载反而增加步骤；建议直接放仓库。  
脚本保留 `07_Test_Evidence.zip` 支持，是为了你确实想这么做时可用，但默认不推荐。

### 7.4 TivaWare / IAR / 厂商资料

脚本不会自动下载这些：

- TivaWare：需要 myTI 账号 + 出口管制问卷  
  <https://www.ti.com/tool/SW-TM4C>
- IAR EWARM：需要许可证  
  <https://www.iar.com/>
- DY-TIVA-PB 原理图/快速指南、课程实验指导书、中文综述：版权/许可证不明确，不随项目分发；请从供应商/课程提供方获取。

### 7.5 252.7 MB 到底是什么

```text
03_Python_Runtime\Lib\site-packages\torch\lib\torch_cpu.dll
```

这是 **PyTorch 的 CPU 后端动态库**，不是病毒，也不是模型文件。  
它让 Python 能跑 `torch` 的 CPU 推理/训练；板子固件、网页监控台、串口协议都不需要它。

如果你只想“拿到就能演示板子 + 网页”，用 Dashboard 小运行时即可；  
要跑 `train_mlp.py` / `export_c_testset.py` 才需要完整 ML 运行时。

---

## English Summary
This file is the release checklist. GitHub blocks normal Git files over 100 MiB and warns above 50 MiB; the PyTorch CPU DLL (252.7 MB) and VSCodium.exe (177.8 MB) are therefore excluded. Publish the Python runtime and VSCodium as Release assets, keep the Git repository code-only, and use setup_release.bat to restore the assets. The public package does not include the prebuilt IAR workspace.out (it contains IAR runtime modules); build it with IAR or obtain it from a private release. The workspace.map is kept as build evidence.


### English: pip-based setup

The open-source copy is about 320 MB because torch is not bundled. Run `setup_pip.bat -Mode Dashboard` for the dashboard-only runtime. It downloads the official Python 3.14.10 embeddable zip, bootstraps pip with `get-pip.py`, and installs only `pyserial` (about 30 MB). Use `-Mode ML` to install the full numpy/pandas/scipy/scikit-learn/matplotlib/torch stack (about 1 GB). The project itself does not redistribute Python or these packages; users download them from python.org and PyPI and accept the upstream licenses.
