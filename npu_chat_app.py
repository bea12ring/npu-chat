"""
NPU Chat - a desktop chat app for the local Phi-3.5-mini model on the Intel NPU (or GPU / CPU).

Start it from the "NPU Chat" desktop shortcut, or:  pythonw npu_chat_app.py
Errors are written to npu_chat_app.log next to this file (packaged exe: %LOCALAPPDATA%\\NPU Chat).
"""
import ctypes
import json
import os
import re
import subprocess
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
from npu_chat import DEFAULT_MODEL, MODEL_ROOT  # noqa: E402

APP_TITLE = "NPU Chat"
SETTINGS_PATH = os.path.join(DATA, "settings.json")
CUSTOM_ID = re.compile(r"^[\w.-]+/[\w.-]+$")

# Intel's pre-converted OpenVINO models. "npu": tuned for the NPU (int4 channel-wise).
# "npu_ok": True = tested on the NPU, False = crashes the NPU compiler, None = test-compile first.
MODELS = [
    {"id": "OpenVINO/Phi-3.5-mini-instruct-int4-cw-ov", "name": "Phi-3.5 mini", "gb": 2.0, "npu": True,
     "npu_ok": True, "note": "Fast all-rounder (Microsoft)"},
    {"id": "OpenVINO/Qwen3-8B-int4-cw-ov", "name": "Qwen3 8B", "gb": 4.8, "npu": True, "npu_ok": True,
     "note": "Best answers, slower (Alibaba)"},
    {"id": "OpenVINO/Mistral-7B-Instruct-v0.3-int4-cw-ov", "name": "Mistral 7B", "gb": 3.8, "npu": True,
     "npu_ok": None, "note": "Larger model, NPU-tuned"},
    {"id": "OpenVINO/Phi-3-mini-4k-instruct-int4-cw-ov", "name": "Phi-3 mini 4k", "gb": 2.0, "npu": True,
     "npu_ok": True, "note": "Older Phi, NPU-tuned"},
    {"id": "OpenVINO/Phi-4-mini-instruct-int4-ov", "name": "Phi-4 mini", "gb": 2.4, "npu": False,
     "npu_ok": False, "note": "Newer small model (Microsoft) - GPU/CPU only"},
    {"id": "OpenVINO/TinyLlama-1.1B-Chat-v1.0-int4-ov", "name": "TinyLlama 1.1B", "gb": 0.6, "npu": False,
     "npu_ok": True, "note": "Very fast, basic answers"},
    {"id": "OpenVINO/Qwen2.5-Coder-1.5B-Instruct-int4-ov", "name": "Qwen2.5 Coder 1.5B", "gb": 0.9, "npu": False,
     "npu_ok": False, "note": "Programming help - GPU/CPU only"},
]


def device_config(device):
    cfg = {"CACHE_DIR": os.path.join(MODEL_ROOT, "cache")}
    if device == "NPU":
        cfg.update({"MAX_PROMPT_LEN": 2048, "MIN_RESPONSE_LEN": 512})
    return cfg


def npu_status(model_id):
    """True / False / None (unknown) - whether this model compiles on the NPU."""
    known = next((m["npu_ok"] for m in MODELS if m["id"] == model_id), None)
    if known is not None:
        return known
    return load_settings().get("npu_probe", {}).get(model_id)


def probe_npu(path):
    """Compile the model for the NPU in a separate process: if the NPU compiler crashes, the app survives."""
    cmd = [sys.executable] if FROZEN else [sys.executable, os.path.abspath(__file__)]
    try:
        r = subprocess.run(cmd + ["--probe-npu", path], timeout=1200, creationflags=0x08000000)  # no window
        return r.returncode == 0
    except Exception:
        traceback.print_exc()
        return False


def model_dir(model_id):
    return model_id if os.path.isdir(model_id) else os.path.join(MODEL_ROOT, model_id.rstrip("/\\").split("/")[-1])


def is_downloaded(model_id):
    return os.path.exists(os.path.join(model_dir(model_id), "openvino_model.xml"))


def model_name(model_id):
    known = next((m["name"] for m in MODELS if m["id"] == model_id), None)
    return known or os.path.basename(model_id.rstrip("/\\")).replace("-int4", "").replace("-ov", "")


def is_looping(text):
    """True when the reply keeps repeating itself (the same line 3 times in a row)."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    return len(lines) >= 4 and len(lines[-2]) > 3 and lines[-2] == lines[-3] == lines[-4]


def dir_size(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def load_settings():
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_settings(**values):
    s = load_settings()
    s.update(values)
    try:
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2)
    except Exception:
        traceback.print_exc()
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
        self.model_id = None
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
        h.set_extra_context({"enable_thinking": False})  # Qwen3 etc.: answer directly, no <think> block
        return h

    # ---- API for the page
    def info(self):
        import openvino as ov
        available = ov.Core().available_devices
        devices = [d for d in ("NPU", "GPU", "CPU") if d in available]
        s = load_settings()
        models = [dict(m, downloaded=is_downloaded(m["id"])) for m in MODELS]
        model = s.get("model") or DEFAULT_MODEL
        if model not in {m["id"] for m in MODELS}:  # a custom model chosen earlier
            models.append({"id": model, "name": model_name(model), "gb": None, "npu": False,
                           "npu_ok": npu_status(model), "note": "Custom model",
                           "downloaded": is_downloaded(model)})
        device = s.get("device") if s.get("device") in devices else ("NPU" if "NPU" in devices else devices[0])
        return {"devices": devices, "models": models, "model": model, "device": device}

    def check_custom(self, model_id):
        """Validate a custom model typed by the user: a Hugging Face 'owner/name' or a local folder."""
        model_id = (model_id or "").strip().strip('"')
        if os.path.isdir(model_id):
            ok = os.path.exists(os.path.join(model_id, "openvino_model.xml"))
            return {"ok": ok, "id": model_id, "name": model_name(model_id),
                    "error": "" if ok else "That folder has no openvino_model.xml - it must be an OpenVINO model."}
        if not CUSTOM_ID.match(model_id):
            return {"ok": False, "error": "Enter a Hugging Face id like OpenVINO/Qwen3-8B-int4-cw-ov or a folder path."}
        return {"ok": True, "id": model_id, "name": model_name(model_id)}

    def load(self, device, model_id=None):
        if self.busy or self.loading:
            return False
        self.loading = True
        model_id = model_id or self.model_id or DEFAULT_MODEL
        threading.Thread(target=self._load, args=(device, model_id), daemon=True).start()
        return True

    def _download(self, model_id, name):
        import io
        from huggingface_hub import HfApi, snapshot_download
        from tqdm.std import tqdm as std_tqdm
        path = model_dir(model_id)
        try:
            total = sum((f.size or 0) for f in HfApi().model_info(model_id, files_metadata=True).siblings)
        except Exception:
            total = 0
        byte_bars = []

        class SilentProgress(std_tqdm):
            """huggingface_hub reports downloaded bytes through this bar; it prints nothing."""
            def __init__(self, *args, **kwargs):
                kwargs["disable"] = False
                kwargs["file"] = io.StringIO()
                super().__init__(*args, **kwargs)
                if kwargs.get("unit") == "B" and "Download" in str(kwargs.get("desc", "")):
                    byte_bars.append(self)

        done = threading.Event()

        def report():
            while not done.wait(1.0):
                got = byte_bars[0].n if byte_bars else dir_size(path)
                if total:
                    self._js("onStatus", f"Downloading {name}: {min(99, got * 100 // total)}% of "
                                         f"{total / 1e9:.1f} GB", "busy")
                else:
                    self._js("onStatus", f"Downloading {name}: {got / 1e9:.2f} GB", "busy")

        threading.Thread(target=report, daemon=True).start()
        try:
            snapshot_download(model_id, local_dir=path, tqdm_class=SilentProgress)
        finally:
            done.set()
        if not is_downloaded(model_id):
            raise RuntimeError(f"{model_id} is not an OpenVINO chat model (no openvino_model.xml).")
        return path

    def _load(self, device, model_id):
        name = model_name(model_id)
        try:
            self._pipe = None  # release the previous model first - two models may not fit in memory
            if device == "NPU" and npu_status(model_id) is False:
                raise RuntimeError("this model doesn't run on this NPU. Choose GPU or CPU at the top.")
            path = model_dir(model_id) if is_downloaded(model_id) else self._download(model_id, name)
            if device == "NPU" and npu_status(model_id) is None:
                self._js("onStatus", f"Checking {name} works on the NPU (first time only, 1-3 min)...", "busy")
                ok = probe_npu(path)
                probes = load_settings().get("npu_probe", {})
                probes[model_id] = ok
                save_settings(npu_probe=probes)
                if not ok:
                    raise RuntimeError("this model doesn't run on this NPU. Choose GPU or CPU at the top.")
            self._js("onStatus", f"Loading {name} on {device}...", "busy")
            t = time.perf_counter()
            self._pipe = ov_genai.LLMPipeline(path, device, **device_config(device))
            self.device, self.model_id = device, model_id
            save_settings(device=device, model=model_id)
            print(f"Loaded {model_id} on {device} in {time.perf_counter() - t:.1f}s", flush=True)
            self._js("onLoaded", device, round(time.perf_counter() - t, 1), model_id, name)
        except Exception as e:
            traceback.print_exc()
            self.device = None
            self._js("onError", f"Could not load {name} on {device}: {e}")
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
        looped = []
        start = time.perf_counter()

        def streamer(sub):
            if not first:
                first.append(time.perf_counter())
            parts.append(sub)
            self._js("onToken", sub)
            if not looped and is_looping("".join(parts)):
                looped.append(True)
            return (ov_genai.StreamingStatus.STOP if self.stop_flag or looped
                    else ov_genai.StreamingStatus.RUNNING)

        try:
            cfg = self._pipe.get_generation_config()  # keeps the model's stop tokens (e.g. <|end|>)
            cfg.max_new_tokens = MAX_NEW_TOKENS
            # light sampling + repetition penalty: small 4-bit models loop with pure greedy decoding
            cfg.do_sample, cfg.temperature, cfg.top_p, cfg.top_k = True, 0.6, 0.9, 40
            cfg.repetition_penalty = 1.05
            res = self._pipe.generate(self._history(), cfg, streamer)
            end = time.perf_counter()
            reply = ("".join(parts) if self.stop_flag or looped or not hasattr(res, "texts")
                     else res.texts[0])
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
                                "model": model_name(self.model_id),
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
    if len(sys.argv) >= 3 and sys.argv[1] == "--probe-npu":  # child process started by probe_npu()
        try:
            ov_genai.LLMPipeline(sys.argv[2], "NPU", **device_config("NPU"))
            print(f"NPU probe OK: {sys.argv[2]}", flush=True)
            os._exit(0)
        except Exception:
            traceback.print_exc()
            os._exit(1)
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
