# -*- coding: utf-8 -*-
r"""一键运行 TM4C123 Tiny MLP 项目的 Python 侧全流程。

默认顺序：
    环境自检 -> 数据审计 -> 训练 -> C 导出 -> 板级向量 -> 网页样本 -> 同步固件头文件 -> 启动监控台

用法（推荐用项目自带的嵌入式 Python）：
    03_Python_Runtime\python.exe run_all.py

VS Code / VSCodium 里也可以直接打开本文件后点“运行”。如果存在
03_Python_Runtime，脚本会自动切换过去；如果不存在，则使用当前 Python。

常用参数：
    --dashboard-only     只启动网页监控台（等价于 start.bat，但可在 VS Code 里跑）
    --no-dashboard       只跑机器学习流程，不启动监控台
    --skip-data          跳过 data_analysis.py（数据审计，约 1 分钟）
    --skip-train         跳过训练，直接用现有模型导出
    --skip-c-export      跳过 export_c_testset.py（会生成约 31 MB 测试集二进制）
    --epochs 100         训练轮数
    --com COM10          串口号
    --no-browser         启动监控台时不自动打开浏览器
    --dry-run            只打印将执行的命令，不真正运行
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EMBEDDED = ROOT / "03_Python_Runtime" / "python.exe"
ML = ROOT / "04_MachineLearning"
SRC = ML / "src"
MONITOR = ROOT / "02_Python_Monitor" / "run_dashboard.py"
FIRMWARE = ROOT / "01_Firmware_IAR"
LOG_DIR = ROOT / "09_Logs"

DRY_RUN = False
LOG_FILE: Path | None = None


def log_line(text: str) -> None:
    """写一行运行日志；日志文件不可用时静默跳过。"""
    if LOG_FILE is None:
        return
    try:
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {text}\n")
    except OSError:
        pass


def init_log() -> None:
    """在 09_Logs 下创建本次运行日志。"""
    global LOG_FILE
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        LOG_FILE = LOG_DIR / f"run_all_{datetime.now():%Y%m%d_%H%M%S}.txt"
        LOG_FILE.write_text("", encoding="utf-8")
    except OSError as exc:
        print(f"[提示] 无法创建运行日志: {exc}", flush=True)
        LOG_FILE = None


def switch_to_embedded() -> None:
    """如果存在项目自带 Python 且当前不是它，则自动切换过去。"""
    if not EMBEDDED.exists():
        print("[提示] 未找到 03_Python_Runtime，使用当前 Python 继续。", flush=True)
        return
    try:
        if Path(sys.executable).resolve() == EMBEDDED.resolve():
            return
    except OSError:
        pass
    print(f"[解释器] 自动切换到: {EMBEDDED}", flush=True)
    os.execv(str(EMBEDDED),
             [str(EMBEDDED), "-X", "utf8",
              str(Path(__file__).resolve()), *sys.argv[1:]])


def run_step(title: str, script: Path, extra: list[str] | None = None,
             cwd: Path = ML) -> None:
    args = list(extra or [])
    cmd = [sys.executable, "-X", "utf8", str(script), *args]
    print("\n" + "=" * 60, flush=True)
    print(f"[步骤] {title}", flush=True)
    print("=" * 60, flush=True)
    print("  " + " ".join(cmd), flush=True)
    if DRY_RUN:
        print("  (dry-run，未执行)", flush=True)
        return
    try:
        script_rel = script.relative_to(ROOT).as_posix()
    except ValueError:
        script_rel = script.name
    log_line(f"STEP START {title} | {script_rel} {' '.join(args)}".rstrip())
    t0 = time.time()
    subprocess.run(cmd, cwd=str(cwd), check=True)
    log_line(f"STEP OK    {title} | {time.time() - t0:.2f}s")


def sync_firmware_headers() -> None:
    """把重新生成的模型头文件同步到 IAR 工程。"""
    pairs = [
        (ML / "models" / "model_weights_folded.h", FIRMWARE / "model_weights_folded.h"),
        (ML / "models" / "board_vectors.h", FIRMWARE / "board_vectors.h"),
    ]
    print("\n" + "=" * 60)
    print("[步骤] 同步固件头文件")
    print("=" * 60)
    for src, dst in pairs:
        if not src.exists():
            print(f"  [跳过] 源文件不存在: {src}")
            continue
        same = dst.exists() and src.read_bytes() == dst.read_bytes()
        if same:
            print(f"  [不变] {dst}")
            log_line(f"SYNC SKIP {dst.name} (unchanged)")
            continue
        print(f"  [更新] {src.name} -> {dst}")
        log_line(f"SYNC UPDATE {dst.name}")
        if not DRY_RUN:
            shutil.copy2(src, dst)


def main() -> int:
    global DRY_RUN

    parser = argparse.ArgumentParser(
        description="一键运行 TM4C123 Tiny MLP 项目（自动使用 03_Python_Runtime）")
    parser.add_argument("--dashboard-only", action="store_true",
                        help="只启动网页监控台")
    parser.add_argument("--no-dashboard", action="store_true",
                        help="不启动网页监控台")
    parser.add_argument("--skip-data", action="store_true",
                        help="跳过数据审计 data_analysis.py")
    parser.add_argument("--skip-train", action="store_true",
                        help="跳过训练，使用现有模型")
    parser.add_argument("--skip-c-export", action="store_true",
                        help="跳过 export_c_testset.py（不生成 31 MB 测试集二进制）")
    parser.add_argument("--epochs", type=int, default=100,
                        help="训练轮数，默认 100")
    parser.add_argument("--seed", type=int, default=42,
                        help="训练随机种子，默认 42")
    parser.add_argument("--com", default="COM10", help="串口，默认 COM10")
    parser.add_argument("--baud", type=int, default=115200, help="波特率，默认 115200")
    parser.add_argument("--port", type=int, default=8000, help="网页端口，默认 8000")
    parser.add_argument("--no-browser", action="store_true",
                        help="启动监控台时不自动打开浏览器")
    parser.add_argument("--dry-run", action="store_true",
                        help="只打印命令，不执行")
    args = parser.parse_args()

    DRY_RUN = args.dry_run
    switch_to_embedded()

    # VS Code 终端统一用 UTF-8，避免中文输出乱码
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except Exception:
            pass

    if not DRY_RUN:
        init_log()
        log_line("SESSION START")
        log_line(f"python={sys.version.split()[0]} executable={Path(sys.executable).name}")
        log_line(f"args={' '.join(sys.argv[1:]) or '(none)'}")
        log_line(f"mode={'dashboard-only' if args.dashboard_only else 'full'}")

    print("=" * 60, flush=True)
    print("  TM4C123 Tiny MLP 一键流程", flush=True)
    print("=" * 60, flush=True)
    print(f"  项目    : {ROOT}", flush=True)
    print(f"  Python  : {sys.executable}", flush=True)
    print(f"  模式    : {'仅监控台' if args.dashboard_only else '机器学习 + 监控台'}",
          flush=True)

    dashboard_args = ["--com", args.com, "--baud", str(args.baud),
                      "--port", str(args.port)]
    if args.no_browser:
        dashboard_args.append("--no-browser")

    if args.dashboard_only:
        run_step("启动网页监控台", MONITOR, dashboard_args,
                 cwd=MONITOR.parent)
        log_line("SESSION END (dashboard-only)")
        return 0

    try:
        run_step("环境自检", SRC / "check_env.py")
        if not args.skip_data:
            run_step("数据审计与数据集重建", SRC / "data_analysis.py")
        if not args.skip_train:
            run_step("训练 Tiny MLP", SRC / "train_mlp.py",
                     ["--epochs", str(args.epochs), "--seed", str(args.seed)])
        if not args.skip_c_export:
            run_step("导出 C 测试集与折叠权重", SRC / "export_c_testset.py")
        run_step("生成板级预存向量", SRC / "export_board_vectors.py")
        run_step("生成网页测试样本", SRC / "export_web_samples.py")
        sync_firmware_headers()
        if not args.no_dashboard:
            run_step("启动网页监控台", MONITOR, dashboard_args,
                     cwd=MONITOR.parent)
    except subprocess.CalledProcessError as exc:
        print(f"\n[失败] 步骤返回码 {exc.returncode}: {exc.cmd}")
        log_line(f"SESSION FAIL returncode={exc.returncode}")
        return exc.returncode
    except KeyboardInterrupt:
        print("\n[中断] 用户按了 Ctrl+C")
        log_line("SESSION INTERRUPT")
        return 130

    print("\n[完成] 全流程结束。")
    log_line("SESSION END (ok)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())