# NPU Chat

Run AI locally on the **Intel AI Boost NPU** found in Intel Core Ultra laptops — a desktop chat app,
a benchmark tool and a PDF report generator, all built on [OpenVINO](https://github.com/openvinotoolkit/openvino).
Everything runs offline on your own machine after the one-time model download.

| Script | What it does |
|---|---|
| `npu_chat_app.py` | Desktop chat app (window like a chat client) — pick NPU, GPU or CPU, streaming replies, stop button |
| `npu_chat.py` | The same chat in the terminal, or a single question with `--prompt` |
| `npu_demo.py` | Raw compute benchmark (matrix multiplication), or run any ONNX / OpenVINO model with `--model` |
| `benchmark_report.py` | Benchmarks NPU vs GPU vs CPU and writes `NPU_Benchmark_Report.pdf` |
| `install_shortcut.py` | Creates the app icon and "NPU Chat" shortcuts on the Desktop and Start menu |
| `build_exe.py` | Packages the desktop app as `NPU Chat.exe` (no Python needed to run it) |

The chat model is Microsoft **Phi-3.5-mini-instruct** (3.8B parameters, 4-bit), pre-converted for the NPU by Intel:
[`OpenVINO/Phi-3.5-mini-instruct-int4-cw-ov`](https://huggingface.co/OpenVINO/Phi-3.5-mini-instruct-int4-cw-ov).
It is downloaded (~2 GB) to `%LOCALAPPDATA%\npu_models` on first use.

## Requirements

- Windows 11 on an Intel Core Ultra processor with the Intel NPU driver installed
  (Device Manager → *Neural processors* → *Intel(R) AI Boost*)
- Python 3.10–3.12 (64-bit)
- ~3 GB free disk space, 16 GB RAM recommended

## Setup

```powershell
pip install -r requirements.txt
python install_shortcut.py      # optional: desktop + Start menu shortcut
```

## Usage

```powershell
# desktop app (or double-click the "NPU Chat" shortcut)
pythonw npu_chat_app.py

# terminal chat
python npu_chat.py                         # chat on the NPU ('reset' clears, 'exit' quits)
python npu_chat.py --device GPU            # GPU is usually faster for chat
python npu_chat.py --prompt "Explain NPUs simply"

# benchmarks
python npu_demo.py                         # NPU vs CPU raw compute
python npu_demo.py --devices NPU,GPU,CPU --batch 64
python npu_demo.py --model my_model.onnx   # your own model on the NPU
python benchmark_report.py                 # full benchmark + PDF report (~4 min)
python benchmark_report.py --pdf-only      # rebuild the PDF from the last results
```

## Build the Windows program (.exe)

```powershell
pip install pyinstaller
python build_exe.py              # builds and installs to %LOCALAPPDATA%\Programs\NPU Chat, updates shortcuts
python build_exe.py --no-install # build only, into .\dist\NPU Chat
```

The result is a folder (~360 MB) containing `NPU Chat.exe`; copy the whole folder to share it.
The model is not bundled - it downloads on first launch. The exe logs to `%LOCALAPPDATA%\NPU Chat`.

Watch **Task Manager → Performance → NPU** while something runs to see the NPU working.

## Example results (Intel Core Ultra 5 125U, plugged in)

| Test | NPU | GPU | CPU |
|---|---|---|---|
| Chat generation speed | 8.8 tokens/s | **14.9 tokens/s** | 7.8 tokens/s |
| Time to first token | 3.36 s | **0.13 s** | 0.48 s |
| Raw compute, batch 64 | **1,150 GFLOP/s** | 929 GFLOP/s | 366 GFLOP/s |
| Latency, batch 1 | **4.02 ms** | 5.32 ms | 11.03 ms |

The NPU has the most raw compute, but the integrated GPU is faster for chat, which is limited by memory
bandwidth and per-token overhead. The NPU's strength is low power use: pick it on battery or for
always-on AI work, and the GPU when you want the fastest replies.

## Notes

- First load on the NPU compiles the model (~30 s); later starts take a few seconds thanks to the
  compile cache in `%LOCALAPPDATA%\npu_models\cache`.
- On the NPU the prompt window is 2,048 tokens; the desktop app drops the oldest messages of very
  long conversations to stay inside it.
- The 4-bit model occasionally produces a garbled word; this comes from the compression, not the NPU.
- Desktop app errors are written to `npu_chat_app.log`.

## License

MIT, see [LICENSE](LICENSE). The Phi-3.5-mini model is distributed separately under its own
MIT licence by Microsoft; OpenVINO is Apache-2.0.
