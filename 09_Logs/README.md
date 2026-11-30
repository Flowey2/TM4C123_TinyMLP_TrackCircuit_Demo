# 历次运行日志

本目录用纯文本记录本机每次运行，方便回溯“跑过没有、抽了哪条数据、结果对不对”。

## 文件命名

```text
run_all_YYYYMMDD_HHMMSS.txt       # run_all.py 全流程
dashboard_YYYYMMDD_HHMMSS.txt     # 网页监控台一次会话
```

## 记录内容

- `run_all`：每一步的开始/结束、耗时、成功或失败；
- `dashboard`：串口连接、每次“随机抽取一条”、每次“发送到开发板”的
  `row / label / pc_pred / mcu_pred / pmax / energy / status / 是否一致`；
- 非法手动输入：写 `INVALID reason=BADLEN|BADVAL|BADTYPE|BADJSON|NOTCONNECTED`，
  不会把 600 个原始值写进日志；
- 不记录 600 维原始电压值，不记录 Windows 用户名、桌面路径等个人信息；
- 一次运行一个文件，UTF-8 编码，Windows 记事本可直接打开。

## 是否提交到 Git

默认不提交（见项目根目录 `.gitignore` 的 `09_Logs/*.txt`），只保存在本机。  
如果要把某次日志作为测试证据发布，可以手动 `git add -f 09_Logs/xxx.txt`，并先检查里面没有个人信息。

## 示例

```text
[2026-11-30 20:15:01] SESSION START com=COM10 baud=115200 samples=99
[2026-11-30 20:15:06] SERIAL CONNECT COM10 @ 115200
[2026-11-30 20:15:20] SAMPLE index=54 row=25934 label=5 name=... pc_pred=5 pc_pmax=100.0
[2026-11-30 20:15:21] SEND seq=1 row=25934 label=5 pc_pred=5 ok=True mcu_pred=5 pmax=100.0 energy=-9.82 status=FAULT match=True message=
[2026-11-30 20:18:00] SESSION END
```

---

## English Summary
This folder stores local run logs in plain text. run_all.py writes one log per full pipeline; run_dashboard.py writes one log per dashboard session, including serial connection, selected sample row/label/prediction, send result, and invalid manual-input reasons. Raw 600-value vectors and personal paths are not logged. Logs are ignored by default and stay local.
