# -*- coding: utf-8 -*-
"""ZPW-2000A 串口监控台（Python 3.14 嵌入式版）

功能：
1. 打开 COM10，读取单片机发来的 UART 日志；
2. 启动一个本地网页，实时显示按键、当前向量、分类结果；
3. 从 samples/test_samples.json 随机抽取一条测试样本，
   在网页上画出 600 点波形，方便后续通过串口发送给单片机验证。

运行方式（在 pc_app 目录下）：
    ..\\PYTHON3.14\\python.exe run_dashboard.py

依赖：
    只用 Python 标准库 + pyserial 3.5。
"""

from datetime import datetime
from pathlib import Path
import argparse
import json
import random
import re
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import serial


# 当前程序所在目录
BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
SAMPLE_FILE = BASE_DIR / "samples" / "test_samples.json"
LOG_DIR = BASE_DIR.parent / "09_Logs"

# 运行日志：只记录抽取/发送的样本摘要，不记录 600 维原始值和个人路径
LOG_FILE: Path | None = None
LOG_LOCK = threading.Lock()


def log_event(text: str) -> None:
    """追加一行网页监控台日志；日志文件不可用时静默跳过。"""
    if LOG_FILE is None:
        return
    try:
        with LOG_LOCK:
            with LOG_FILE.open("a", encoding="utf-8") as f:
                f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {text}\n")
    except OSError:
        pass

# 串口默认参数
DEFAULT_COM = "COM10"
DEFAULT_BAUD = 115200

# 网页服务默认参数
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


class BoardState:
    """保存单片机串口状态，供网页读取。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.serial_obj = None
        self.write_lock = threading.Lock()
        self.seq = 0
        self.serial_connected = False
        self.serial_error = ""
        self.pf0 = "?"
        self.pf4 = "?"
        self.vec = None
        self.vec_name = ""
        self.pred = None
        self.pmax = None
        self.energy = None
        self.status = ""
        self.last_line = ""
        self.updated = 0.0
        self.log = []
        # MCU 回包状态
        self.mcu_mode = "UNKNOWN"
        self.mcu_seq = None
        self.mcu_pred = None
        self.mcu_pmax = None
        self.mcu_energy = None
        self.mcu_status = ""
        self.mcu_err_seq = None
        self.mcu_error = ""

    def attach_serial(self, ser):
        """串口线程打开端口后挂上来，供 HTTP 线程发送。"""
        with self.lock:
            self.serial_obj = ser

    def detach_serial(self):
        """串口线程关闭端口前摘掉。"""
        with self.lock:
            self.serial_obj = None

    def write_line(self, text):
        """向单片机发送一行 ASCII 命令。"""
        with self.lock:
            ser = self.serial_obj
        if ser is None:
            return False
        try:
            with self.write_lock:
                ser.write((text + "\n").encode("ascii"))
                ser.flush()
            return True
        except Exception as exc:
            self.set_serial(False, f"{type(exc).__name__}: {exc}")
            return False

    def next_seq(self):
        """生成递增序号，用于 DATA/RX 对应。"""
        with self.lock:
            self.seq = (self.seq + 1) & 0xFFFFFFFF
            if self.seq == 0:
                self.seq = 1
            return self.seq

    def clear_mcu_result(self):
        """发送新样本前清掉旧回包。"""
        with self.lock:
            self.mcu_seq = None
            self.mcu_pred = None
            self.mcu_pmax = None
            self.mcu_energy = None
            self.mcu_status = ""
            self.mcu_err_seq = None
            self.mcu_error = ""

    def wait_for_rx(self, seq, timeout=6.0):
        """等待指定序号的 RX 或 ERR 回包。"""
        deadline = time.time() + timeout
        with self.cond:
            while True:
                if self.mcu_seq == seq:
                    return {
                        "ok": True,
                        "seq": seq,
                        "mcu": {
                            "pred": self.mcu_pred,
                            "pmax": self.mcu_pmax,
                            "energy": self.mcu_energy,
                            "status": self.mcu_status,
                        },
                    }
                if self.mcu_err_seq == seq:
                    return {
                        "ok": False,
                        "seq": seq,
                        "message": "MCU 拒绝：{}".format(self.mcu_error),
                    }
                remaining = deadline - time.time()
                if remaining <= 0:
                    return {"ok": False, "seq": seq, "message": "等待 MCU 回包超时"}
                self.cond.wait(remaining)

    def set_serial(self, connected, error=""):
        """更新串口连接状态。"""
        with self.lock:
            self.serial_connected = connected
            self.serial_error = error

    def add_line(self, line):
        """收到一行 UART 数据后更新状态。"""
        with self.lock:
            self.last_line = line
            self.updated = time.time()
            self.log.append(line)
            if len(self.log) > 200:
                self.log = self.log[-200:]

            # 心跳行：HB PF0=HIGH PF4=LOW
            m = re.match(r"HB PF0=(HIGH|LOW) PF4=(HIGH|LOW)", line)
            if m:
                self.pf0 = m.group(1)
                self.pf4 = m.group(2)

            # 推理行：VEC0 Normal pred=0 pmax=100.0% energy=-10.1 status=NORMAL
            m = re.match(
                r"VEC(\d+) (.*?) pred=(\d+) pmax=([\d.]+)% "
                r"energy=(-?[\d.]+) status=(\w+)",
                line,
            )
            if m:
                self.vec = int(m.group(1))
                self.vec_name = m.group(2)
                self.pred = int(m.group(3))
                self.pmax = float(m.group(4))
                self.energy = float(m.group(5))
                self.status = m.group(6)

            # 单片机推理回包：RX,<seq>,<class>,<pmax_milli>,<energy_centi>,<status>
            m = re.match(
                r"RX,(\d+),(\d+),(-?\d+),(-?\d+),(NORMAL|FAULT|CHECK)",
                line,
            )
            if m:
                self.mcu_seq = int(m.group(1))
                self.mcu_pred = int(m.group(2))
                self.mcu_pmax = int(m.group(3)) / 10.0
                self.mcu_energy = int(m.group(4)) / 100.0
                self.mcu_status = m.group(5)
                self.cond.notify_all()

            # 错误回包：ERR,<seq>,<code>
            m = re.match(r"ERR,(\d+),(\w+)", line)
            if m:
                self.mcu_err_seq = int(m.group(1))
                self.mcu_error = m.group(2)
                self.cond.notify_all()

            # START/STOP 确认
            m = re.match(r"ACK,(START|STOP)", line)
            if m:
                self.mcu_mode = m.group(1)

    def clear_log(self):
        """清空网页日志。"""
        with self.lock:
            self.log = []

    def snapshot(self):
        """给网页返回一份当前状态。"""
        with self.lock:
            now = time.time()
            age = (now - self.updated) if self.updated else None
            receiving = age is not None and age < 3.0
            return {
                "serial_connected": self.serial_connected,
                "receiving": receiving,
                "data_age": age,
                "serial_error": self.serial_error,
                "pf0": self.pf0,
                "pf4": self.pf4,
                "vec": self.vec,
                "vec_name": self.vec_name,
                "pred": self.pred,
                "pmax": self.pmax,
                "energy": self.energy,
                "status": self.status,
                "last_line": self.last_line,
                "updated": self.updated,
                "mcu_mode": self.mcu_mode,
                "mcu_seq": self.mcu_seq,
                "mcu_pred": self.mcu_pred,
                "mcu_pmax": self.mcu_pmax,
                "mcu_energy": self.mcu_energy,
                "mcu_status": self.mcu_status,
                "mcu_error": self.mcu_error,
                "log": list(self.log[-100:]),
            }


def serial_worker(state, stop_event, com_port, baud):
    """后台线程：持续读取串口，断线自动重连。"""
    while not stop_event.is_set():
        ser = None
        try:
            ser = serial.Serial(com_port, baud, timeout=0.5)
            state.attach_serial(ser)
            state.set_serial(True)
            log_event(f"SERIAL CONNECT {com_port} @ {baud}")
            # Python 启动时让单片机进入工作状态
            state.write_line("START")
            while not stop_event.is_set():
                raw = ser.readline()
                if raw:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if line:
                        state.add_line(line)
        except Exception as exc:
            state.set_serial(False, f"{type(exc).__name__}: {exc}")
            time.sleep(2.0)
        finally:
            # 串口被拔掉/异常时也要关闭，避免句柄泄漏
            if ser is not None:
                try:
                    ser.write(b"STOP\n")
                    ser.flush()
                except Exception:
                    pass
                state.detach_serial()
                log_event(f"SERIAL CLOSE {com_port}")
                try:
                    ser.close()
                except Exception:
                    pass


def load_samples():
    """读取随机测试样本。"""
    if not SAMPLE_FILE.exists():
        return []
    with open(SAMPLE_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("samples", [])


def make_handler(state, samples):
    """创建 HTTP 处理器，把状态和样本传进去。"""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            # 不在控制台刷 HTTP 访问日志，保持输出干净
            return

        def send_json(self, obj, status=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_file(self, path, content_type):
            if not path.exists():
                self.send_error(404)
                return
            body = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path

            if path == "/api/status":
                self.send_json(state.snapshot())
                return

            if path == "/api/sample":
                # 每次点击都从磁盘重新读取，避免程序启动后样本文件更新了
                # 但内存里还是旧数据（旧数据可能没有 pc_pred 字段）。
                current_samples = load_samples()
                if not current_samples:
                    self.send_json({"ok": False, "message": "没有测试样本"}, 404)
                    return
                index = random.randrange(len(current_samples))
                sample = current_samples[index]
                log_event(
                    "SAMPLE index={} row={} label={} name={} pc_pred={} pc_pmax={}".format(
                        index, sample.get("row"), sample.get("label"),
                        sample.get("name"), sample.get("pc_pred"),
                        sample.get("pc_pmax")))
                self.send_json({"ok": True, "index": index, "sample": sample})
                return

            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return

            if path in ("/", "/index.html"):
                self.send_file(WEB_DIR / "index.html", "text/html; charset=utf-8")
                return

            if path == "/style.css":
                self.send_file(WEB_DIR / "style.css", "text/css; charset=utf-8")
                return

            if path == "/app.js":
                self.send_file(WEB_DIR / "app.js", "application/javascript; charset=utf-8")
                return

            self.send_error(404)

        def do_POST(self):
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b"{}"

            if path == "/api/clear_log":
                state.clear_log()
                self.send_json({"ok": True})
                return

            if path == "/api/beep":
                if not state.serial_connected:
                    self.send_json({"ok": False, "message": "串口未连接"}, 503)
                    return
                ok = state.write_line("BEEP")
                log_event(f"BEEP ok={bool(ok)}")
                self.send_json({"ok": bool(ok), "message": "已发送 BEEP" if ok else "串口写入失败"})
                return

            if path == "/api/send_sample":
                try:
                    payload = json.loads(body.decode("utf-8"))
                    sample = payload.get("sample", {})
                    values = sample.get("values", [])
                    if not isinstance(values, list) or len(values) != 600:
                        count = len(values) if isinstance(values, list) else -1
                        log_event(f"INVALID reason=BADLEN count={count}")
                        self.send_json({"ok": False, "message": "样本必须是 600 个值"}, 400)
                        return
                    try:
                        vals = [int(v) for v in values]
                    except (TypeError, ValueError):
                        log_event("INVALID reason=BADTYPE")
                        self.send_json({"ok": False, "message": "样本只能包含整数"}, 400)
                        return
                    bad = next(((i, v) for i, v in enumerate(vals)
                                if v < 0 or v > 701), None)
                    if bad is not None:
                        log_event(
                            f"INVALID reason=BADVAL index={bad[0]} value={bad[1]}")
                        self.send_json({"ok": False, "message": "样本值超出 0–701"}, 400)
                        return
                except Exception as exc:
                    log_event(f"INVALID reason=BADJSON {type(exc).__name__}")
                    self.send_json({"ok": False, "message": f"JSON 解析失败: {exc}"}, 400)
                    return

                if not state.serial_connected:
                    log_event("INVALID reason=NOTCONNECTED")
                    self.send_json({"ok": False, "message": "串口未连接"}, 503)
                    return

                seq = state.next_seq()
                checksum = (seq + sum(vals)) & 0xFFFFFFFF
                frame = "DATA,{},{},0x{:08X}".format(
                    seq, ",".join(str(v) for v in vals), checksum)
                state.clear_mcu_result()
                if not state.write_line(frame):
                    log_event("INVALID reason=WRITEFAIL")
                    self.send_json({"ok": False, "message": "串口写入失败"}, 503)
                    return

                result = state.wait_for_rx(seq, timeout=6.0)
                result["sample_row"] = sample.get("row")
                mcu = result.get("mcu") or {}
                pc_pred = sample.get("pc_pred")
                match = (mcu.get("pred") == pc_pred) if (mcu and pc_pred is not None) else None
                log_event(
                    "SEND seq={} source={} row={} label={} pc_pred={} ok={} "
                    "mcu_pred={} pmax={} energy={} status={} match={} message={}".format(
                        seq, sample.get("name", "random"), sample.get("row"),
                        sample.get("label"), pc_pred, result.get("ok"),
                        mcu.get("pred"), mcu.get("pmax"), mcu.get("energy"),
                        mcu.get("status"), match, result.get("message", "")))
                self.send_json(result)
                return

            self.send_error(404)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="ZPW-2000A 串口网页监控台")
    parser.add_argument("--com", default=DEFAULT_COM, help="串口号，默认 COM10")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="波特率，默认 115200")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="网页端口，默认 8000")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()

    print("=" * 45)
    print("        ZPW-2000A 串口监控台")
    print("=" * 45)

    samples = load_samples()
    print(f"测试样本：{len(samples)} 条")

    global LOG_FILE
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        LOG_FILE = LOG_DIR / f"dashboard_{datetime.now():%Y%m%d_%H%M%S}.txt"
        LOG_FILE.write_text("", encoding="utf-8")
        log_event(f"SESSION START com={args.com} baud={args.baud} samples={len(samples)}")
    except OSError as exc:
        print(f"[提示] 无法创建运行日志: {exc}")
        LOG_FILE = None

    state = BoardState()
    stop_event = threading.Event()

    serial_thread = threading.Thread(
        target=serial_worker,
        args=(state, stop_event, args.com, args.baud),
        daemon=True,
    )
    serial_thread.start()

    handler = make_handler(state, samples)

    # 端口被占用时自动往后找
    server = None
    for port in range(args.port, args.port + 10):
        try:
            server = ThreadingHTTPServer((DEFAULT_HOST, port), handler)
            break
        except OSError:
            continue

    if server is None:
        print("网页端口都被占用，请关闭其他程序后重试。")
        return

    url = f"http://{DEFAULT_HOST}:{server.server_address[1]}/"
    print(f"串口：{args.com} @ {args.baud}")
    print(f"网页：{url}")
    print("按 Ctrl+C 退出")
    print("=" * 45)

    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在退出...")
    finally:
        # Python 退出时让单片机进入待机
        state.write_line("STOP")
        time.sleep(0.2)
        stop_event.set()
        server.server_close()
        log_event("SESSION END")


if __name__ == "__main__":
    main()