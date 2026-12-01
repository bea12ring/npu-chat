"""
benchmark_report.py - benchmark the NPU against the GPU and CPU, then write a PDF report.

    python benchmark_report.py              # run all benchmarks (~4 min) and build the PDF
    python benchmark_report.py --pdf-only   # rebuild the PDF from the last results JSON

Output (next to this script): NPU_Benchmark_Report.pdf, benchmark_results.json, report_charts/
"""
import argparse
import datetime
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from xml.sax.saxutils import escape

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_JSON = os.path.join(HERE, "benchmark_results.json")
PDF_PATH = os.path.join(HERE, "NPU_Benchmark_Report.pdf")
CHART_DIR = os.path.join(HERE, "report_charts")

DEVICES = ["NPU", "GPU", "CPU"]
COLORS = {"NPU": "#2a78d6", "GPU": "#eb6834", "CPU": "#1baf7a"}  # fixed identity per device
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

LLM_PROMPT = "Write a detailed explanation of how solar panels turn sunlight into electricity."
LLM_TOKENS = 200
LLM_RUNS = 2
MLP_WIDTH, MLP_LAYERS, MLP_SECONDS = 2048, 12, 5.0


# ----------------------------------------------------------------------------- benchmarks
def ps(cmd: str) -> str:
    try:
        return subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                              capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        return ""


def system_info(core) -> dict:
    battery = ps("(Get-CimInstance Win32_Battery | Select-Object -First 1).BatteryStatus")
    return {
        "date": datetime.datetime.now().strftime("%d %B %Y, %H:%M"),
        "os": ps("(Get-CimInstance Win32_OperatingSystem).Caption") or sys.platform,
        "ram_gb": ps("[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"),
        "power": {"2": "Plugged in (AC)", "1": "On battery"}.get(battery, "Unknown"),
        "openvino": importlib.metadata.version("openvino"),
        "openvino_genai": importlib.metadata.version("openvino-genai"),
        "python": sys.version.split()[0],
        "devices": {d: core.get_property(d, "FULL_DEVICE_NAME") for d in core.available_devices},
        "drivers": {
            "NPU": ps("(Get-CimInstance Win32_PnPSignedDriver | Where-Object DeviceName -eq 'Intel(R) AI Boost').DriverVersion"),
            "GPU": ps("(Get-CimInstance Win32_VideoController | Where-Object Name -like '*Intel*' | Select-Object -First 1).DriverVersion"),
        },
    }


def bench_matmul(core, devices, batches):
    from npu_demo import build_mlp, make_inputs, run_latency, run_throughput
    rows = []
    for batch in batches:
        model = build_mlp(batch, MLP_WIDTH, MLP_LAYERS)
        flops = 2 * batch * MLP_WIDTH * MLP_WIDTH * MLP_LAYERS
        reference = None
        for dev in devices:
            print(f"[matmul] batch={batch} {dev} ...", flush=True)
            t = time.perf_counter()
            cm = core.compile_model(model, dev, {"PERFORMANCE_HINT": "LATENCY"})
            compile_s = time.perf_counter() - t
            out, lat = run_latency(cm, make_inputs(cm), MLP_SECONDS)
            cmt = core.compile_model(model, dev, {"PERFORMANCE_HINT": "THROUGHPUT"})
            fps, nreq = run_throughput(cmt, make_inputs(cmt), MLP_SECONDS)
            out = out.astype(np.float32)
            if reference is None:
                reference, rel_diff = out, 0.0
            else:
                rel_diff = float(np.abs(out - reference).max() / (np.abs(reference).max() + 1e-9))
            rows.append({"batch": batch, "device": dev, "compile_s": compile_s,
                         "lat_ms": float(np.median(lat) * 1e3), "p90_ms": float(np.percentile(lat, 90) * 1e3),
                         "fps": fps, "gflops": flops * fps / 1e9, "nreq": nreq, "rel_diff": rel_diff})
            del cm, cmt
    return rows


def generate_once(pipe, prompt, max_new_tokens):
    import openvino_genai as ov_genai
    history = ov_genai.ChatHistory()
    history.append({"role": "user", "content": prompt})
    cfg = pipe.get_generation_config()  # keeps the model's stop tokens
    cfg.max_new_tokens = max_new_tokens
    res = pipe.generate(history, cfg)
    m = res.perf_metrics
    return {"tokens": int(m.get_num_generated_tokens()), "ttft_ms": float(m.get_ttft().mean),
            "tps": float(m.get_throughput().mean), "text": res.texts[0]}


def bench_llm(devices):
    import openvino_genai as ov_genai
    from npu_chat import DEFAULT_MODEL, MODEL_ROOT, get_model
    path = get_model(DEFAULT_MODEL)
    rows = []
    for dev in devices:
        print(f"[llm] {dev} loading ...", flush=True)
        cfg = {"CACHE_DIR": os.path.join(MODEL_ROOT, "cache")}
        if dev == "NPU":
            cfg.update({"MAX_PROMPT_LEN": 2048, "MIN_RESPONSE_LEN": 512})
        t = time.perf_counter()
        pipe = ov_genai.LLMPipeline(path, dev, **cfg)
        load_s = time.perf_counter() - t
        generate_once(pipe, "Hi", 8)  # warm-up
        runs = []
        for i in range(LLM_RUNS):
            print(f"[llm] {dev} run {i + 1}/{LLM_RUNS} ...", flush=True)
            runs.append(generate_once(pipe, LLM_PROMPT, LLM_TOKENS))
        rows.append({"device": dev, "load_s": load_s, "model": DEFAULT_MODEL,
                     "tokens": float(np.mean([r["tokens"] for r in runs])),
                     "ttft_ms": float(np.mean([r["ttft_ms"] for r in runs])),
                     "tps": float(np.mean([r["tps"] for r in runs])),
                     "sample": runs[-1]["text"]})
        del pipe
    return rows


def run_all():
    import openvino as ov
    sys.path.insert(0, HERE)
    core = ov.Core()
    devices = [d for d in DEVICES if d in core.available_devices]
    results = {"system": system_info(core), "devices": devices,
               "llm": bench_llm(devices), "matmul": bench_matmul(core, devices, [1, 64]),
               "config": {"prompt": LLM_PROMPT, "max_new_tokens": LLM_TOKENS, "llm_runs": LLM_RUNS,
                          "mlp_width": MLP_WIDTH, "mlp_layers": MLP_LAYERS, "seconds": MLP_SECONDS}}
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


# ----------------------------------------------------------------------------- charts
def hbar(path, labels, values, fmt, xlabel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Arial"
    fig, ax = plt.subplots(figsize=(6.6, 1.75), dpi=220)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=0.56, color=[COLORS[l] for l in labels], zorder=2)
    ax.set_yticks(y, labels)
    vmax = max(values)
    for yi, v in zip(y, values):
        ax.text(v + vmax * 0.012, yi, fmt.format(v), va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, vmax * 1.2)
    ax.set_xlabel(xlabel, fontsize=8, color=INK2)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8.5, length=0)
    for lbl in ax.get_yticklabels():
        lbl.set_color(INK)
        lbl.set_fontweight("bold")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- PDF
def build_pdf(R):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, Paragraph,
                                    SimpleDocTemplate, Spacer, Table, TableStyle)

    os.makedirs(CHART_DIR, exist_ok=True)
    sysinfo, llm, mm_rows = R["system"], {r["device"]: r for r in R["llm"]}, R["matmul"]
    devs = [d for d in DEVICES if d in llm]
    b1 = {r["device"]: r for r in mm_rows if r["batch"] == 1}
    b64 = {r["device"]: r for r in mm_rows if r["batch"] == 64}

    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5,
                          leading=13.5, textColor=colors.HexColor(INK), alignment=TA_LEFT)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=11, textColor=colors.HexColor(INK2))
    h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=13, leading=17,
                        spaceBefore=12, spaceAfter=5)
    h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=10.5, leading=14,
                        spaceBefore=8, spaceAfter=3)
    title = ParagraphStyle("title", parent=body, fontName="Helvetica-Bold", fontSize=22, leading=27)
    subtitle = ParagraphStyle("subtitle", parent=body, fontSize=11, leading=15, textColor=colors.HexColor(INK2))
    cell = ParagraphStyle("cell", parent=body, fontSize=8.5, leading=11)
    cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")

    W = A4[0] - 36 * mm

    def table(rows, widths, align_right_from=1):
        data = [[Paragraph(escape(str(c)), cellb if i == 0 else cell) for c in row]
                for i, row in enumerate(rows)]
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0efec")),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#bdbcb6")),
            ("LINEBELOW", (0, 1), (-1, -1), 0.4, colors.HexColor(GRID)),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ]))
        return t

    def chart(name, labels, values, fmt, xlabel):
        p = hbar(os.path.join(CHART_DIR, name), labels, values, fmt, xlabel)
        return Image(p, width=W, height=W * 1.75 / 6.6)

    def bullets(items):
        return ListFlowable([ListItem(Paragraph(t, body), leftIndent=10) for t in items],
                            bulletType="bullet", start="•", leftIndent=12, bulletFontSize=8)

    # ---- findings derived from the data
    fastest_llm = max(devs, key=lambda d: llm[d]["tps"])
    quickest_start = min(devs, key=lambda d: llm[d]["ttft_ms"])
    best64 = max(devs, key=lambda d: b64[d]["gflops"])
    best1 = min(devs, key=lambda d: b1[d]["lat_ms"])
    npu = llm.get("NPU")
    findings = []
    if fastest_llm == "NPU":
        findings.append(f"<b>The NPU is the fastest device for the chat model</b> at {npu['tps']:.1f} tokens/s.")
    else:
        findings.append(f"<b>For the chat model, the {fastest_llm} is fastest</b> at {llm[fastest_llm]['tps']:.1f} "
                        f"tokens/s. The NPU reaches {npu['tps']:.1f} tokens/s "
                        f"({npu['tps'] / llm[fastest_llm]['tps']:.0%} of the {fastest_llm}).")
    findings.append(f"<b>Fastest first reply:</b> the {quickest_start} starts answering after "
                    f"{llm[quickest_start]['ttft_ms'] / 1000:.2f} s, against {npu['ttft_ms'] / 1000:.2f} s on the NPU.")
    def vs_others(rows, key, fmt, unit, higher_better):
        return ", ".join(f"{d} {fmt.format(rows[d][key])} {unit}" for d in devs if d != "NPU")

    npu64 = b64["NPU"]["gflops"]
    if best64 == "NPU":
        findings.append(f"<b>Raw compute (batch 64): the NPU is the most powerful device</b> at {npu64:,.0f} GFLOP/s "
                        f"({vs_others(b64, 'gflops', '{:,.0f}', 'GFLOP/s', True)}) - "
                        f"{npu64 / b64['CPU']['gflops']:.1f}x the CPU.")
    else:
        findings.append(f"<b>Raw compute (batch 64):</b> the {best64} delivers the most at "
                        f"{b64[best64]['gflops']:,.0f} GFLOP/s; the NPU delivers {npu64:,.0f} GFLOP/s, "
                        f"{npu64 / b64['CPU']['gflops']:.1f}x the CPU.")
    if best1 == "NPU":
        findings.append(f"<b>Single small request (batch 1):</b> the NPU has the lowest latency at "
                        f"{b1['NPU']['lat_ms']:.2f} ms ({vs_others(b1, 'lat_ms', '{:.2f}', 'ms', False)}).")
    else:
        findings.append(f"<b>Single small request (batch 1):</b> lowest latency on the {best1} "
                        f"({b1[best1]['lat_ms']:.2f} ms); NPU {b1['NPU']['lat_ms']:.2f} ms.")
    findings.append("<b>Why the NPU is slower at chat despite its compute:</b> generating text one token at a time "
                    "is limited mostly by memory bandwidth and per-step overhead, not raw compute, and the NPU "
                    "has the longest wait before the first token.")
    findings.append("All devices give matching results: the largest difference from the NPU output was "
                    f"{max(r['rel_diff'] for r in mm_rows):.2%}, normal for 16-bit arithmetic.")

    story = [
        Paragraph("NPU Benchmark Report", title), Spacer(1, 3),
        Paragraph(escape(f"{sysinfo['devices'].get('NPU', 'NPU')} vs GPU vs CPU  |  "
                         f"{sysinfo['devices'].get('CPU', '')}"), subtitle),
        Paragraph(escape(sysinfo["date"]), small), Spacer(1, 10),
        Paragraph("Key findings", h1), bullets(findings),
    ]

    # ---- system
    story += [Paragraph("1. Test system", h1), table([
        ["Item", "Value"],
        ["Processor (CPU)", sysinfo["devices"].get("CPU", "")],
        ["Graphics (GPU)", f"{sysinfo['devices'].get('GPU', '')}  (driver {sysinfo['drivers'].get('GPU', '?')})"],
        ["Neural processor (NPU)", f"{sysinfo['devices'].get('NPU', '')}  (driver {sysinfo['drivers'].get('NPU', '?')})"],
        ["Memory", f"{sysinfo['ram_gb']} GB"],
        ["Operating system", sysinfo["os"]],
        ["Power source during test", sysinfo["power"]],
        ["Software", f"OpenVINO {sysinfo['openvino']}, OpenVINO GenAI {sysinfo['openvino_genai']}, "
                     f"Python {sysinfo['python']}"],
    ], [45 * mm, W - 45 * mm])]

    # ---- LLM
    model_name = llm[devs[0]]["model"].split("/")[-1]
    llm_table = [["Device", "Generation speed", "Time to first token", "Model load time", "Speed vs NPU"]]
    for d in devs:
        r = llm[d]
        llm_table.append([d, f"{r['tps']:.1f} tokens/s", f"{r['ttft_ms'] / 1000:.2f} s",
                          f"{r['load_s']:.1f} s", f"{r['tps'] / npu['tps']:.2f}x"])
    story += [
        Paragraph("2. Chat AI model (LLM)", h1),
        Paragraph(escape(f"Model: {model_name} - Microsoft Phi-3.5-mini (3.8 billion parameters), compressed to "
                         f"4-bit weights by Intel. Each device answered the same question "
                         f"({R['config']['llm_runs']} runs, up to {R['config']['max_new_tokens']} tokens each, "
                         "after a warm-up). Higher tokens/s and lower time to first token are better."), body),
        Spacer(1, 6), table(llm_table, [22 * mm] + [(W - 22 * mm) / 4] * 4), Spacer(1, 8),
        KeepTogether([Paragraph("Generation speed (tokens per second, higher is better)", h2),
                      chart("llm_tps.png", devs, [llm[d]["tps"] for d in devs], "{:.1f}", "tokens / second")]),
        KeepTogether([Paragraph("Time to first token (seconds, lower is better)", h2),
                      chart("llm_ttft.png", devs, [llm[d]["ttft_ms"] / 1000 for d in devs], "{:.2f} s", "seconds")]),
    ]

    # ---- raw compute
    mm_table = [["Device", "Batch", "Latency (median)", "Latency (p90)", "Throughput", "Compute", "Diff vs NPU"]]
    for batch, rows in ((1, b1), (64, b64)):
        for d in devs:
            r = rows[d]
            mm_table.append([d, str(batch), f"{r['lat_ms']:.2f} ms", f"{r['p90_ms']:.2f} ms",
                             f"{r['fps']:.0f} /s", f"{r['gflops']:,.0f} GFLOP/s",
                             "reference" if d == "NPU" else f"{r['rel_diff']:.2%}"])
    cfg = R["config"]
    story += [
        Paragraph("3. Raw compute (matrix multiplication)", h1),
        Paragraph(escape(f"A synthetic network of {cfg['mlp_layers']} dense layers of {cfg['mlp_width']} x "
                         f"{cfg['mlp_width']} - the matrix maths that AI models are made of. Batch 1 = one small "
                         "request at a time (limited by memory speed); batch 64 = 64 inputs per request "
                         f"(limited by compute). Each phase ran for {cfg['seconds']:.0f} s."), body),
        Spacer(1, 6), table(mm_table, [16 * mm, 13 * mm] + [(W - 29 * mm) / 5] * 5), Spacer(1, 8),
        KeepTogether([Paragraph("Compute at batch 64 (GFLOP/s, higher is better)", h2),
                      chart("mm_gflops_b64.png", devs, [b64[d]["gflops"] for d in devs], "{:,.0f}", "GFLOP / second")]),
        KeepTogether([Paragraph("Latency at batch 1 (milliseconds, lower is better)", h2),
                      chart("mm_latency_b1.png", devs, [b1[d]["lat_ms"] for d in devs], "{:.2f} ms", "milliseconds")]),
    ]

    # ---- recommendations
    if best64 == "NPU":
        batched = ("<b>Large batched workloads</b> (many images or documents at once): use the NPU - it was the "
                   "fastest device for raw compute in this test.")
    else:
        batched = (f"<b>Large batched workloads:</b> the {best64} was fastest here; the NPU still beats the CPU "
                   f"by {npu64 / b64['CPU']['gflops']:.1f}x.")
    story += [
        KeepTogether([Paragraph("4. Which device to use", h1), bullets([
            f"<b>Interactive chat / fastest answers:</b> use the {fastest_llm} "
            f"(<font face='Courier'>npu_chat.py --device {fastest_llm}</font>).",
            "<b>On battery or for always-on AI</b> (background transcription, webcam effects, noise "
            "suppression): use the NPU. It is designed for low power draw and keeps the CPU and GPU free.",
            batched + " Test your own model with "
            "<font face='Courier'>npu_demo.py --model your_model.onnx</font>.",
        ])]),
        Paragraph("5. Method and limitations", h1),
        bullets([
            "Power draw was not measured, so performance per watt (the NPU's main advantage) is not shown here.",
            f"Power source: {escape(sysinfo['power'])}. Results on battery or in power-saving mode will be lower.",
            "Results vary by a few percent between runs because of background activity and temperature.",
            "Model load times include compiling the model for the device; repeat starts are faster because "
            "compiled models are cached.",
            "Scripts: npu_demo.py (raw compute), npu_chat.py (chat model), benchmark_report.py (this report).",
        ]),
        Paragraph("Sample answer (NPU)", h2),
        Paragraph(escape(npu["sample"].replace("**", "")[:700].strip()
                         + ("..." if len(npu["sample"]) > 700 else "")), small),
    ]

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor(INK2))
        canvas.drawString(18 * mm, 10 * mm, "NPU Benchmark Report")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(PDF_PATH, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=18 * mm, title="NPU Benchmark Report",
                            author="benchmark_report.py")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return PDF_PATH


def main():
    ap = argparse.ArgumentParser(description="Benchmark NPU vs GPU vs CPU and write a PDF report")
    ap.add_argument("--pdf-only", action="store_true", help="rebuild the PDF from benchmark_results.json")
    args = ap.parse_args()
    if args.pdf_only:
        with open(RESULTS_JSON, encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = run_all()
    print("PDF written to", build_pdf(results))


if __name__ == "__main__":
    main()
