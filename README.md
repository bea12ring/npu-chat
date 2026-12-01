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

## Download the app (no Python needed)

1. Download **`NPU-Chat-<version>-windows-x64.zip`** from the [Releases](../../releases) page.
2. Right-click the zip → **Extract All**, and keep the whole `NPU Chat` folder together.
3. Run **`NPU Chat.exe`**. If Windows SmartScreen warns about an unknown publisher, choose
   **More info → Run anyway** (the app is not code-signed yet).

The exe is standalone: Python, OpenVINO and every library are inside the folder. The PC needs:

- Windows 10/11, 64-bit, with the Microsoft Edge WebView2 Runtime (built into Windows 11)
- For the **NPU**: an Intel Core Ultra processor with the Intel NPU driver
  (Device Manager → *Neural processors* → *Intel(R) AI Boost*). Without it, use **GPU** or **CPU**.
- Internet the first time you use a model (it downloads once to `%LOCALAPPDATA%\npu_models`)
- 16 GB RAM recommended; 1–5 GB free disk space per model

## Models

Pick the model from the menu under the app title. Each downloads the first time you choose it.

| Model | Download | Runs on | Notes |
|---|---|---|---|
| Phi-3.5 mini (default) | 2.0 GB | NPU, GPU, CPU | Fast; NPU-tuned; answers can be wordy |
| Qwen3 8B | 4.8 GB | NPU, GPU, CPU | Best answers; slower (~5 tokens/s on the NPU) |
| Mistral 7B | 3.8 GB | NPU*, GPU, CPU | NPU-tuned |
| Phi-3 mini 4k | 2.0 GB | NPU, GPU, CPU | Older Phi |
| Phi-4 mini | 2.4 GB | GPU, CPU | Crashes the NPU compiler, so the app blocks NPU for it |
| TinyLlama 1.1B | 0.6 GB | NPU, GPU, CPU | Very fast, basic answers |
| Qwen2.5 Coder 1.5B | 0.9 GB | GPU, CPU | Programming help |
| Custom… | — | — | Any OpenVINO LLM from Hugging Face (`owner/name`) or a local folder |

\* Models not yet tested on the NPU (and custom models) are test-compiled in a separate process the
first time you pick NPU, so an NPU compiler crash can't take the app down; the result is remembered.

## Run from source (Python 3.10–3.12, 64-bit)

Only needed if you want to change the code - the exe above does not need Python.

### Setup

```powershell
pip install -r requirements.txt
python install_shortcut.py      # optional: desktop + Start menu shortcut
```

### Usage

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

### Build the Windows program (.exe)

```powershell
pip install pyinstaller
python build_exe.py              # builds and installs to %LOCALAPPDATA%\Programs\NPU Chat, updates shortcuts
python build_exe.py --no-install # build only, into .\dist\NPU Chat
python build_exe.py --zip        # also make the release zip in .\dist
```

The result is a folder (~360 MB) containing `NPU Chat.exe` and `NPU Chat.exe.config`; copy the whole
folder to share it. The config file is required: without it, a copy unzipped from a download fails with
*"Failed to resolve Python.Runtime.Loader.Initialize"*, because .NET refuses the bundled DLLs that
Windows marked as downloaded. Models are not bundled. The exe logs to `%LOCALAPPDATA%\NPU Chat`.

**Code signing** (removes the SmartScreen "unknown publisher" warning once the certificate has
reputation): set `NPUCHAT_SIGN_PFX` + `NPUCHAT_SIGN_PFX_PASSWORD`, or `NPUCHAT_SIGN_THUMBPRINT` for a
certificate in your Windows certificate store, before running `build_exe.py`.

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
