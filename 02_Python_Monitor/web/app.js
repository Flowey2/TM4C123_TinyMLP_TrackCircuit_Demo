// ZPW-2000A 串口监控台前端逻辑
// 只使用浏览器原生 API，不依赖任何外部库。

const COLORS = [
    "#22c55e", // 0 正常
    "#ef4444", // 1 调谐单元
    "#f97316", // 2 断轨
    "#eab308", // 3 机械绝缘节
    "#a855f7", // 4 衰耗器
    "#06b6d4", // 5 发送端电容
    "#3b82f6", // 6 接收端电容
];

let currentSample = null;
let currentInfoHtml = "";

// 页面元素
const $ = (id) => document.getElementById(id);

const serialBadge = $("serial-badge");
const pf0El = $("pf0");
const pf4El = $("pf4");
const vecEl = $("vec");
const lastLineEl = $("last-line");
const predEl = $("pred");
const pmaxEl = $("pmax");
const energyEl = $("energy");
const statusEl = $("status");
const logEl = $("log");
const lastUpdateEl = $("last-update");
const sampleInfoEl = $("sample-info");
const canvas = $("waveform");

function setBadge(state) {
    if (state.serial_connected && state.receiving) {
        serialBadge.textContent = "串口已连接";
        serialBadge.className = "badge badge-ok";
        serialBadge.title = "";
    } else if (state.serial_connected) {
        serialBadge.textContent = "串口已打开，等待数据";
        serialBadge.className = "badge badge-wait";
        serialBadge.title = "COM10 已打开，但最近 3 秒没有收到新行";
    } else if (state.serial_error) {
        serialBadge.textContent = "串口未连接";
        serialBadge.className = "badge badge-error";
        serialBadge.title = state.serial_error;
    } else {
        serialBadge.textContent = "串口连接中…";
        serialBadge.className = "badge badge-wait";
        serialBadge.title = "";
    }
}

function setKey(el, value) {
    el.textContent = value || "?";
    el.style.color = value === "HIGH" ? "#22c55e" : (value === "LOW" ? "#ef4444" : "#e2e8f0");
}

function setStatus(text) {
    statusEl.textContent = text || "等待推理";
    if (text === "NORMAL") {
        statusEl.className = "status status-normal";
    } else if (text === "FAULT") {
        statusEl.className = "status status-fault";
    } else if (text === "CHECK") {
        statusEl.className = "status status-check";
    } else {
        statusEl.className = "status status-wait";
    }
}

function renderLog(lines) {
    const text = (lines && lines.length > 0)
        ? lines.join("\n")
        : "等待串口数据…";

    // 只有内容变化时才重绘，避免每 500ms 闪一下
    if (text === logEl.dataset.text) {
        return;
    }
    logEl.dataset.text = text;

    const nearBottom = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 40;
    logEl.textContent = text;
    if (nearBottom) {
        logEl.scrollTop = logEl.scrollHeight;
    }
}

async function refreshStatus() {
    try {
        const response = await fetch("/api/status", { cache: "no-store" });
        const state = await response.json();

        setBadge(state);
        setKey(pf0El, state.pf0);
        setKey(pf4El, state.pf4);

        vecEl.textContent = state.vec === null
            ? "--"
            : `VEC${state.vec} ${state.vec_name || ""}`;
        lastLineEl.textContent = state.last_line || "等待串口数据…";

        if (state.updated) {
            lastUpdateEl.textContent = "最后更新：" +
                new Date(state.updated * 1000).toLocaleTimeString();
        } else {
            lastUpdateEl.textContent = "最后更新：--";
        }

        const hasMcu = state.mcu_pred !== null && state.mcu_pred !== undefined;
        predEl.textContent = hasMcu
            ? String(state.mcu_pred)
            : (state.pred === null ? "--" : String(state.pred));
        pmaxEl.textContent = hasMcu
            ? state.mcu_pmax.toFixed(1) + "%"
            : (state.pmax === null ? "--" : state.pmax.toFixed(1) + "%");
        energyEl.textContent = hasMcu
            ? state.mcu_energy.toFixed(2)
            : (state.energy === null ? "--" : state.energy.toFixed(2));
        setStatus(hasMcu ? state.mcu_status : state.status);

        renderLog(state.log);
    } catch (err) {
        serialBadge.textContent = "网页服务异常";
        serialBadge.className = "badge badge-error";
    }
}

function drawWaveform(values, color) {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.floor(rect.width * dpr));
    canvas.height = Math.max(1, Math.floor(rect.height * dpr));

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    if (!values || values.length === 0) {
        return;
    }

    const pad = 24;
    const w = rect.width - pad * 2;
    const h = rect.height - pad * 2;

    // 背景网格
    ctx.strokeStyle = "rgba(148, 163, 184, 0.18)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
        const y = pad + (h / 4) * i;
        ctx.beginPath();
        ctx.moveTo(pad, y);
        ctx.lineTo(pad + w, y);
        ctx.stroke();
    }

    // 纵轴范围留一点余量
    const min = 0;
    const max = 701;
    const xStep = w / (values.length - 1 || 1);

    ctx.strokeStyle = color || "#38bdf8";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    values.forEach((v, i) => {
        const x = pad + i * xStep;
        const y = pad + h - ((v - min) / (max - min)) * h;
        if (i === 0) {
            ctx.moveTo(x, y);
        } else {
            ctx.lineTo(x, y);
        }
    });
    ctx.stroke();

    // 坐标文字
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Consolas, monospace";
    ctx.fillText(String(max), 4, pad + 4);
    ctx.fillText(String(min), 4, pad + h + 4);
    ctx.fillText("0", pad, rect.height - 6);
    ctx.fillText("599", pad + w - 22, rect.height - 6);
}

async function loadRandomSample() {
    sampleInfoEl.textContent = "正在抽取…";
    try {
        const response = await fetch("/api/sample", { cache: "no-store" });
        const data = await response.json();

        if (!data.ok) {
            sampleInfoEl.textContent = data.message || "抽取失败";
            return;
        }

        currentSample = data.sample;
        const s = data.sample;
        const hasPc = typeof s.pc_pred === "number" &&
                      typeof s.pc_pmax === "number" &&
                      typeof s.pc_energy === "number";

        let pcLine;
        if (hasPc) {
            const pcFlag = s.pc_correct ? "PC 判对" : "PC 判错";
            pcLine =
                `PC 预测 <b>${s.pc_pred}</b>　<b>${s.pc_name}</b>　` +
                `置信度 <b>${s.pc_pmax.toFixed(1)}%</b>　` +
                `energy <b>${s.pc_energy.toFixed(2)}</b>　` +
                `状态 <b>${s.pc_status}</b>　${pcFlag}`;
        } else {
            // 兼容旧版 test_samples.json：没有 pc_* 字段也能显示真实标签和波形
            pcLine = "PC 预测：当前样本文件缺少 pc_* 字段，请重启监控台。";
        }

        currentInfoHtml =
            `行号 <b>${s.row}</b>　真实类别 <b>${s.label}</b>　<b>${s.name}</b><br>` +
            pcLine;
        sampleInfoEl.innerHTML = currentInfoHtml;

        drawWaveform(s.values, COLORS[s.label] || "#38bdf8");

        const sendBtn = $("btn-send");
        sendBtn.disabled = false;
        sendBtn.textContent = "发送到开发板";
    } catch (err) {
        sampleInfoEl.textContent = "抽取失败：" + err;
    }
}

async function sendSample() {
    if (!currentSample) {
        return;
    }

    const sendBtn = $("btn-send");
    sendBtn.disabled = true;
    sendBtn.textContent = "发送中…";
    sampleInfoEl.innerHTML = currentInfoHtml + "<br>正在发送到开发板…";

    try {
        const response = await fetch("/api/send_sample", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ sample: currentSample }),
        });
        const data = await response.json();

        if (!data.ok) {
            sampleInfoEl.innerHTML = currentInfoHtml +
                `<br><span class="send-error">发送失败：${data.message}</span>`;
            return;
        }

        const mcu = data.mcu;
        const same = (currentSample.pc_pred !== undefined &&
                      mcu.pred === currentSample.pc_pred);
        const compareText = (currentSample.pc_pred === undefined)
            ? "PC 预测缺失"
            : (same ? "与 PC 一致" : "与 PC 不一致");

        sampleInfoEl.innerHTML = currentInfoHtml +
            `<br>MCU 预测 <b>${mcu.pred}</b>　` +
            `置信度 <b>${mcu.pmax.toFixed(1)}%</b>　` +
            `energy <b>${mcu.energy.toFixed(2)}</b>　` +
            `状态 <b>${mcu.status}</b>　${compareText}`;
    } catch (err) {
        sampleInfoEl.innerHTML = currentInfoHtml +
            `<br><span class="send-error">发送失败：${err}</span>`;
    } finally {
        sendBtn.disabled = false;
        sendBtn.textContent = "发送到开发板";
    }
}

async function sendManualSample() {
    const input = $("manual-input");
    const info = $("manual-info");
    const raw = input.value.trim();
    const parts = raw.split(/[\s,;]+/).filter(Boolean);

    if (parts.length === 0) {
        info.textContent = "没有输入数据。请粘贴 600 个 0–701 的整数。";
        return;
    }

    const values = parts.map((x) => Number(x));
    info.textContent = `已解析 ${values.length} 个数，正在校验并发送…`;

    try {
        const response = await fetch("/api/send_sample", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                sample: {
                    values,
                    row: null,
                    label: null,
                    name: "manual",
                    pc_pred: null,
                },
            }),
        });
        const data = await response.json();

        if (!data.ok) {
            info.innerHTML =
                `<span class="send-error">拒绝：${data.message}</span>` +
                `<br>本条输入未发送到开发板，已在 09_Logs 记录。`;
            return;
        }

        const mcu = data.mcu;
        info.innerHTML =
            `MCU 预测 <b>${mcu.pred}</b>　` +
            `置信度 <b>${mcu.pmax.toFixed(1)}%</b>　` +
            `energy <b>${mcu.energy.toFixed(2)}</b>　` +
            `状态 <b>${mcu.status}</b>`;
    } catch (err) {
        info.innerHTML = `<span class="send-error">发送失败：${err}</span>`;
    }
}

async function clearLog() {
    try {
        await fetch("/api/clear_log", { method: "POST" });
        logEl.dataset.text = "";
        logEl.textContent = "日志已清空";
    } catch (err) {
        logEl.textContent = "清空失败：" + err;
    }
}

async function testBeep() {
    try {
        const response = await fetch("/api/beep", { method: "POST" });
        const data = await response.json();
        sampleInfoEl.textContent = data.message || "已发送 BEEP";
    } catch (err) {
        sampleInfoEl.textContent = "蜂鸣器测试失败：" + err;
    }
}

// 页面启动
$("btn-sample").addEventListener("click", loadRandomSample);
$("btn-send").addEventListener("click", sendSample);
$("btn-beep").addEventListener("click", testBeep);
$("btn-clear").addEventListener("click", clearLog);
$("btn-manual-send").addEventListener("click", sendManualSample);
$("btn-manual-clear").addEventListener("click", () => {
    $("manual-input").value = "";
    $("manual-info").textContent = "已清空。";
});

refreshStatus();
setInterval(refreshStatus, 500);

// 窗口尺寸变化时重绘当前波形
window.addEventListener("resize", () => {
    if (currentSample) {
        drawWaveform(currentSample.values, COLORS[currentSample.label] || "#38bdf8");
    }
});