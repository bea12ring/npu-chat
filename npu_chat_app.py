"""
NPU Chat - a desktop chat app for the local Phi-3.5-mini model on the Intel NPU (or GPU / CPU).

Start it from the "NPU Chat" desktop shortcut, or:  pythonw npu_chat_app.py
Errors are written to npu_chat_app.log next to this file (packaged exe: %LOCALAPPDATA%\\NPU Chat).
"""
import ctypes
import json
import os
import sys
import threading
import time
import traceback

FROZEN = getattr(sys, "frozen", False)  # True when running as the packaged NPU Chat.exe
HERE = os.path.dirname(os.path.abspath(__file__))
RES = getattr(sys, "_MEIPASS", HERE)  # bundled files (chat_ui.html, icon)
DATA = os.path.join(os.environ.get("LOCALAPPDATA", HERE), "NPU Chat") if FROZEN else HERE
os.makedirs(DATA, exist_ok=True)
LOG_PATH = os.path.join(DATA, "npu_chat_app.log")
ICON_PATH = os.path.join(RES, "npu_chat.ico")

# no console (pythonw or windowed exe): send all output to a log file instead
if FROZEN or sys.stdout is None or sys.stderr is None or "pythonw" in sys.executable.lower():
    _log = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = _log

sys.path.insert(0, HERE)
import openvino_genai as ov_genai  # noqa: E402
import webview  # noqa: E402
from npu_chat import DEFAULT_MODEL, MODEL_ROOT, get_model  # noqa: E402

APP_TITLE = "NPU Chat"
MAX_NEW_TOKENS = 768
SYSTEM_PROMPT = ("You are a friendly, helpful assistant chatting with the user. Remember what the user tells you "
                 "earlier in the conversation and use it in later answers. Reply naturally and concisely; use "
                 "lists or headings only when they help.")
NPU_PROMPT_CHARS = 5000  # keep the NPU prompt well inside its 2048-token window


class Api:
    """Methods here are callable from the page as window.pywebview.api.<name>()."""

    def __init__(self):
        self._window = None
        self._pipe = None
        self.device = None
        self._messages = []  # [{"role": "user"|"assistant", "content": str}]
        self.busy = False
        self.loading = False
        self.stop_flag = False

    # ---- helpers
    def _js(self, fn, *args):
        try:
            self._window.evaluate_js(f"{fn}({','.join(json.dumps(a) for a in args)})")
        except Exception:
            traceback.print_exc()

    def _history(self):
        msgs = list(self._messages)
        if self.device == "NPU":  # drop oldest turns if the conversation outgrows the NPU window
            while len(msgs) > 1 and sum(len(m["content"]) for m in msgs) > NPU_PROMPT_CHARS:
                msgs.pop(0)
        h = ov_genai.ChatHistory()
        h.append({"role": "system", "content": SYSTEM_PROMPT})
        for m in msgs:
            h.append(m)
        return h

    # ---- API for the page
    def info(self):
        import openvino as ov
        available = ov.Core().available_devices
        return {"devices": [d for d in ("NPU", "GPU", "CPU") if d in available],
                "model": DEFAULT_MODEL.split("/")[-1]}

    def load(self, device):
        if self.busy or self.loading:
            return False
        self.loading = True
        threading.Thread(target=self._load, args=(device,), daemon=True).start()
        return True

    def _load(self, device):
        try:
            self._js("onStatus", f"Loading model on {device}...", "busy")
            self._pipe = None  # release the previous device's copy first
            path = get_model(DEFAULT_MODEL)
            cfg = {"CACHE_DIR": os.path.join(MODEL_ROOT, "cache")}
            if device == "NPU":
                cfg.update({"MAX_PROMPT_LEN": 2048, "MIN_RESPONSE_LEN": 512})
            t = time.perf_counter()
            self._pipe = ov_genai.LLMPipeline(path, device, **cfg)
            self.device = device
            print(f"Loaded on {device} in {time.perf_counter() - t:.1f}s", flush=True)
            self._js("onLoaded", device, round(time.perf_counter() - t, 1))
        except Exception as e:
            traceback.print_exc()
            self.device = None
            self._js("onError", f"Could not load the model on {device}: {e}")
        finally:
            self.loading = False

    def send(self, text):
        text = (text or "").strip()
        if not text or not self._pipe or self.busy or self.loading:
            return False
        self.busy = True
        self.stop_flag = False
        threading.Thread(target=self._generate, args=(text,), daemon=True).start()
        return True

    def _generate(self, text):
        self._messages.append({"role": "user", "content": text})
        parts, first = [], []
        start = time.perf_counter()

        def streamer(sub):
            if not first:
                first.append(time.perf_counter())
            parts.append(sub)
            self._js("onToken", sub)
            return ov_genai.StreamingStatus.STOP if self.stop_flag else ov_genai.StreamingStatus.RUNNING

        try:
            cfg = ov_genai.GenerationConfig()
            cfg.max_new_tokens = MAX_NEW_TOKENS
            res = self._pipe.generate(self._history(), cfg, streamer)
            end = time.perf_counter()
            reply = "".join(parts) if self.stop_flag or not hasattr(res, "texts") else res.texts[0]
            self._messages.append({"role": "assistant", "content": reply})
            try:
                m = res.perf_metrics
                tokens, tps, ttft = m.get_num_generated_tokens(), m.get_throughput().mean, m.get_ttft().mean / 1000
            except Exception:
                tokens = len(parts)
                ttft = (first[0] - start) if first else 0.0
                tps = (tokens - 1) / (end - first[0]) if first and tokens > 1 else 0.0
            self._js("onDone", {"tokens": int(tokens), "tps": round(float(tps), 1),
                                "ttft": round(float(ttft), 2), "device": self.device,
                                "stopped": self.stop_flag})
        except Exception as e:
            traceback.print_exc()
            self._messages.pop()  # forget the user turn that failed
            self._js("onError", f"Generation failed: {e}")
        finally:
            self.busy = False

    def stop(self):
        self.stop_flag = True
        return True

    def new_chat(self):
        if self.busy:
            return False
        self._messages.clear()
        return True


def set_window_icon():
    """Give the window and its taskbar button the NPU Chat icon instead of Python's."""
    try:
        user32 = ctypes.windll.user32
        hwnd = 0
        for _ in range(600):  # wait up to 60 s for the window to appear
            hwnd = user32.FindWindowW(None, APP_TITLE)
            if hwnd:
                break
            time.sleep(0.1)
        if hwnd and os.path.exists(ICON_PATH):
            for size, which in ((16, 0), (32, 1)):  # ICON_SMALL, ICON_BIG
                h = user32.LoadImageW(None, ICON_PATH, 1, size, size, 0x10)  # IMAGE_ICON, LR_LOADFROMFILE
                user32.SendMessageW(hwnd, 0x80, which, h)  # WM_SETICON
    except Exception:
        traceback.print_exc()


def main():
    try:  # separate taskbar identity from plain Python
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Local.NPUChat")
    except Exception:
        pass
    with open(os.path.join(RES, "chat_ui.html"), encoding="utf-8") as f:
        html = f.read()
    api = Api()
    api._window = webview.create_window(APP_TITLE, html=html, js_api=api, width=1000, height=780,
                                       min_size=(520, 480), background_color="#f7f6f2")
    webview.start(set_window_icon)


if __name__ == "__main__":
    main()
