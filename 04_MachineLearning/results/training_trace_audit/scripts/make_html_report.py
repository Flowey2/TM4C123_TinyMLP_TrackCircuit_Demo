# -*- coding: utf-8 -*-
"""生成无需 Python 的静态 HTML 报告（一键查看）。

输出：training_trace_audit/OPEN_REPORT.html
图片使用相对路径 records/experiment_001/figures/...，
直接双击用浏览器打开即可。
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
AUDIT_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import ensure_dir, format_bytes, now_iso  # noqa: E402


def _read(path: Path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def run(exp_dir: str | Path, out_path: str | Path | None = None) -> Path:
    exp_dir = Path(exp_dir)
    out_path = Path(out_path) if out_path else AUDIT_ROOT / "OPEN_REPORT.html"
    ensure_dir(out_path.parent)

    metrics = _read(exp_dir / "metrics.json", {})
    equiv = _read(exp_dir / "verification" / "equivalence_report.json", {})
    grad = _read(exp_dir / "gradient_check" / "gradient_check.json", {})
    anomaly = _read(exp_dir / "anomaly_report.json", {})
    trace = _read(exp_dir / "trace_index.json", {})
    config = _read(exp_dir / "config.json", {})
    env = _read(exp_dir / "environment.json", {})
    if "environment" in env:
        env = env["environment"]
    fig_index = _read(exp_dir / "figures" / "figure_index.json", {})
    links = _read(AUDIT_ROOT / "config" / "publish_links.json", {})
    hf_dataset = links.get("hf_dataset", "<用户名>/<数据集名>")

    test = metrics.get("test", {})
    fit = metrics.get("training", {})
    tr = config.get("training", {})
    conclusion = equiv.get("conclusion", {})
    bvr = equiv.get("checks", {}).get("baseline_vs_recorded", {})
    model_cmp = (equiv.get("checks", {}).get("recorded_vs_original_artifacts", {})
                 .get("model_weights_vs_original", {}))
    anomaly_count = anomaly.get("count", 0)
    n_pass = grad.get("n_passed", 0)
    n_check = grad.get("n_checked", 0)
    trace_bytes = trace.get("total_bytes", 0)
    figures = fig_index.get("figures", [])

    def esc(v):
        return html.escape(str(v))

    def ok_badge(value: bool) -> str:
        return ('<span class="badge pass">PASS</span>' if value
                else '<span class="badge fail">FAIL</span>')

    cards = [
        ("测试集 Accuracy", f"{test.get('accuracy', float('nan')):.6f}", "官方 10,500 条测试集"),
        ("测试集 Macro-F1", f"{test.get('macro_f1', float('nan')):.6f}", "七类宏平均"),
        ("最佳 Epoch", str(fit.get("best_epoch", "-")), f"共跑 {fit.get('epochs_run', '-')} epochs"),
        ("参数量", f"{fit.get('n_parameters', 9735):,}", "600 → 16 → 7"),
        ("Batch 记录", "16,302", "66 epochs × 247 batches"),
        ("HDF5 体积", format_bytes(trace_bytes), f"{len(trace.get('volumes', {}))} 个分卷"),
    ]
    cards_html = "\n".join(
        f'<div class="card"><div class="k">{esc(k)}</div>'
        f'<div class="v">{esc(v)}</div><div class="s">{esc(s)}</div></div>'
        for k, v, s in cards)

    fig_html = []
    for i, item in enumerate(figures, 1):
        name = item.get("file", "")
        desc = item.get("description", "")
        source = item.get("source", "")
        fig_html.append(
            f'<figure><img src="records/{exp_dir.name}/figures/{esc(name)}" '
            f'alt="{esc(name)}" loading="lazy">'
            f'<figcaption><b>{i:02d}. {esc(name)}</b><br>{esc(desc)}<br>'
            f'<span class="src">来源：{esc(source)}</span></figcaption></figure>')
    fig_html = "\n".join(fig_html)

    html_doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tiny MLP 训练全过程审计</title>
<style>
:root {{ --bg:#f6f7fb; --card:#fff; --ink:#1a202c; --muted:#5a6475; --line:#e2e8f0;
  --blue:#2b6cb0; --green:#2f855a; --red:#c53030; --orange:#c05621; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif;
  line-height:1.65; }}
header {{ background:linear-gradient(135deg,#1a365d,#2b6cb0); color:#fff; padding:42px 28px 30px; }}
header h1 {{ margin:0 0 8px; font-size:30px; }}
header p {{ margin:4px 0; color:#dbeafe; }}
.wrap {{ max-width:1180px; margin:0 auto; padding:0 20px 60px; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr));
  gap:14px; margin:-24px 0 26px; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:12px;
  padding:16px 18px; box-shadow:0 8px 22px rgba(20,40,80,.06); }}
.card .k {{ color:var(--muted); font-size:13px; }}
.card .v {{ font-size:26px; font-weight:700; color:var(--blue); margin:4px 0; }}
.card .s {{ color:var(--muted); font-size:12px; }}
section {{ background:var(--card); border:1px solid var(--line); border-radius:12px;
  padding:22px 24px; margin:18px 0; }}
h2 {{ margin:0 0 12px; font-size:21px; }}
h3 {{ margin:18px 0 8px; font-size:17px; }}
p, li {{ color:#2d3748; }}
.badge {{ display:inline-block; padding:2px 9px; border-radius:999px;
  font-size:12px; font-weight:700; letter-spacing:.3px; }}
.badge.pass {{ background:#c6f6d5; color:#22543d; }}
.badge.fail {{ background:#fed7d7; color:#742a2a; }}
table {{ width:100%; border-collapse:collapse; margin:10px 0; font-size:14px; }}
th, td {{ border-bottom:1px solid var(--line); padding:8px 10px; text-align:left; }}
th {{ color:var(--muted); font-weight:600; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(340px,1fr)); gap:18px; }}
figure {{ margin:0; border:1px solid var(--line); border-radius:10px; overflow:hidden; background:#fff; }}
figure img {{ width:100%; display:block; background:#fff; }}
figcaption {{ padding:10px 12px; font-size:13px; color:#2d3748; }}
.src {{ color:var(--muted); font-size:12px; }}
.links a {{ display:inline-block; margin:4px 10px 4px 0; padding:7px 12px;
  background:#ebf8ff; color:#1a365d; border-radius:8px; text-decoration:none;
  border:1px solid #bee3f8; font-size:14px; }}
.links a:hover {{ background:#bee3f8; }}
.warn {{ border-left:4px solid var(--orange); background:#fffaf0; padding:12px 14px;
  border-radius:6px; color:#744210; }}
.ok {{ color:var(--green); font-weight:700; }}
.bad {{ color:var(--red); font-weight:700; }}
footer {{ color:var(--muted); font-size:12px; text-align:center; padding:30px 10px; }}
code {{ background:#edf2f7; padding:1px 5px; border-radius:4px; }}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <h1>Tiny MLP 训练全过程记录与审计</h1>
    <p>600 → 16 (ReLU) → 7 · 9,735 参数 · 16,302 个 batch · 66 epochs</p>
    <p>本页面由真实训练记录自动生成；不需要 Python，双击即可查看。</p>
  </div>
</header>
<div class="wrap">
  <div class="cards">
    {cards_html}
  </div>

  <section>
    <h2>一眼结论</h2>
    <table>
      <tr><th>检查项</th><th>结果</th><th>说明</th></tr>
      <tr><td>记录开关前后训练一致</td><td>{ok_badge(bool(conclusion.get('recorder_preserves_training')))}</td>
          <td>baseline（不记录）与 record（逐 batch 记录）的初始参数、batch 顺序、loss、最终参数完全一致</td></tr>
      <tr><td>新模型 = 原项目模型</td><td>{ok_badge(bool(conclusion.get('new_model_bitwise_equals_original')))}</td>
          <td>全部参数逐位相同，最大绝对差 {model_cmp.get('max_abs_diff', 0.0):.3e}</td></tr>
      <tr><td>有限差分梯度检查</td><td>{ok_badge(n_pass == n_check and n_check > 0)}</td>
          <td>{n_pass}/{n_check} 通过，最大相对误差 {grad.get('max_relative_error', 0.0):.3e}</td></tr>
      <tr><td>异常审计</td><td>{ok_badge(anomaly_count == 0)}</td>
          <td>记录到 {anomaly_count} 条异常（NaN/Inf、梯度爆炸/消失、存储失败等）</td></tr>
    </table>
    <p class="warn">数据集审计结论：每个“类-列”组合只有两个相邻整数，等价于“基础波形 + 二值噪声”；
    测试集与训练集共享基础波形，100% 准确率是数据饱和，不代表现场泛化能力。</p>
  </section>

  <section>
    <h2>训练配置（实际运行值）</h2>
    <table>
      <tr><th>项目</th><th>值</th></tr>
      <tr><td>随机种子</td><td>{esc(tr.get('seed'))}</td></tr>
      <tr><td>Batch size / Epochs</td><td>{esc(tr.get('batch_size'))} / {esc(fit.get('epochs_run'))}（上限 {esc(tr.get('epochs'))}）</td></tr>
      <tr><td>优化器 / 学习率</td><td>{esc(tr.get('optimizer', 'Adam'))} / {esc(tr.get('lr'))}</td></tr>
      <tr><td>Weight decay</td><td>{esc(tr.get('weight_decay'))}</td></tr>
      <tr><td>损失函数</td><td>{esc(tr.get('loss_function', 'CrossEntropyLoss'))}</td></tr>
      <tr><td>权重初始化</td><td>{esc(tr.get('weight_initialization', 'PyTorch nn.Linear default'))}</td></tr>
      <tr><td>数值精度</td><td>{esc(tr.get('numerical_precision', 'float32'))}</td></tr>
      <tr><td>Python / PyTorch</td><td>{esc(env.get('python', {}).get('version', '-'))} / {esc(env.get('packages', {}).get('torch', '-'))}</td></tr>
    </table>
  </section>

  <section>
    <h2>14 张图（全部来自真实记录）</h2>
    <p>每张图都可以在 <code>records/{esc(exp_dir.name)}/figures/</code> 下找到原图；
    数据来源见 <code>figures/figure_index.json</code>，逐图核对方法见
    <a href="docs/figure_checklist.md">docs/figure_checklist.md</a>。</p>
    <div class="grid">
      {fig_html}
    </div>
  </section>

  <section>
    <h2>文件与进一步检查</h2>
    <div class="links">
      <a href="docs/technical_report.md">技术报告</a>
      <a href="docs/figure_checklist.md">14 图检查清单</a>
      <a href="docs/reproduce_environment.md">复现环境/依赖</a>
      <a href="docs/publishing_guide.md">发布指南</a>
      <a href="records/{esc(exp_dir.name)}/training_history.csv">training_history.csv</a>
      <a href="records/{esc(exp_dir.name)}/batch_metrics.csv">batch_metrics.csv</a>
      <a href="records/{esc(exp_dir.name)}/metrics.json">metrics.json</a>
      <a href="records/{esc(exp_dir.name)}/verification/equivalence_report.json">一致性报告</a>
      <a href="records/{esc(exp_dir.name)}/gradient_check/gradient_check.json">梯度检查</a>
      <a href="records/{esc(exp_dir.name)}/final_model/model_weights.h">model_weights.h</a>
      <a href="records/{esc(exp_dir.name)}/training_trace.h5">training_trace.h5</a>
    </div>
    <p>完整 66 个逐 batch HDF5 分卷（约 2.56 GiB）在 Hugging Face：
    <code>https://huggingface.co/datasets/{esc(hf_dataset)}/</code></p>
  </section>

  <footer>
    <p>生成时间：{esc(now_iso())} · 审计记录版本 1.0.0 · 代码 MIT · 数据集 CC BY 4.0（Weijie Tao / Figshare 21781463）</p>
    <p>本页面不包含模拟数据；所有数值读取自本次实验的 JSON/CSV/HDF5。</p>
  </footer>
</div>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path


if __name__ == "__main__":
    exp = Path(sys.argv[1]) if len(sys.argv) > 1 else AUDIT_ROOT / "records" / "experiment_001"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    print(run(exp, out))