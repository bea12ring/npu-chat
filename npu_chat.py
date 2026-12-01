"""
npu_chat.py - chat with a local large language model running on the Intel AI Boost NPU.

Uses OpenVINO GenAI and a 4-bit model pre-converted by Intel for the NPU
(default: Microsoft Phi-3.5-mini-instruct, 3.8B parameters). Everything runs offline
after the first download.

Usage:
    python npu_chat.py                                   # interactive chat on the NPU
    python npu_chat.py --prompt "Explain NPUs simply"    # one question, then exit
    python npu_chat.py --device CPU                      # compare against CPU / GPU
Type 'exit' to quit, 'reset' to clear the conversation.
"""
import argparse
import os
import sys
import time

import openvino_genai as ov_genai

DEFAULT_MODEL = "OpenVINO/Phi-3.5-mini-instruct-int4-cw-ov"
MODEL_ROOT = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "npu_models")


def get_model(repo_id: str) -> str:
    path = os.path.join(MODEL_ROOT, repo_id.split("/")[-1])
    if not os.path.exists(os.path.join(path, "openvino_model.xml")):
        from huggingface_hub import snapshot_download
        print(f"Downloading {repo_id} (one time, a few GB) to {path} ...")
        snapshot_download(repo_id, local_dir=path)
    return path


def load_pipeline(path: str, device: str) -> ov_genai.LLMPipeline:
    config = {"CACHE_DIR": os.path.join(MODEL_ROOT, "cache")}  # makes the 2nd start much faster
    if device == "NPU":
        config.update({"MAX_PROMPT_LEN": 2048, "MIN_RESPONSE_LEN": 512})
    note = " (first NPU compile can take a minute or two)" if device == "NPU" else ""
    print(f"Loading model on {device}{note}...")
    t = time.perf_counter()
    pipe = ov_genai.LLMPipeline(path, device, **config)
    print(f"Ready in {time.perf_counter() - t:.1f} s\n")
    return pipe


def ask(pipe, history, max_new_tokens, repetition_penalty=1.0):
    """Generate the assistant's reply to the conversation in `history`; returns the reply text."""
    cfg = pipe.get_generation_config()  # keeps the model's stop tokens (e.g. <|end|>)
    cfg.max_new_tokens = max_new_tokens
    cfg.repetition_penalty = repetition_penalty
    status = getattr(ov_genai, "StreamingStatus", None)
    running = status.RUNNING if status else False
    first = []

    def streamer(subword: str):
        if not first:
            first.append(time.perf_counter())
        print(subword, end="", flush=True)
        return running

    start = time.perf_counter()
    res = pipe.generate(history, cfg, streamer)
    end = time.perf_counter()
    text = res.texts[0] if hasattr(res, "texts") else str(res)
    n_tokens = pipe.get_tokenizer().encode(text).input_ids.data.size
    if first:
        ttft = first[0] - start
        rate = (n_tokens - 1) / (end - first[0]) if n_tokens > 1 and end > first[0] else 0.0
        print(f"\n  [{n_tokens} tokens | first token {ttft * 1000:.0f} ms | {rate:.1f} tokens/s]\n")
    return text


def main():
    ap = argparse.ArgumentParser(description="Chat with an LLM on the Intel NPU")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face repo id or local folder")
    ap.add_argument("--device", default="NPU", help="NPU, CPU or GPU")
    ap.add_argument("--prompt", help="ask one question and exit")
    ap.add_argument("--max-new-tokens", type=int, default=400)
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="e.g. 1.05 if replies start repeating; higher values hurt recall of earlier messages")
    args = ap.parse_args()

    path = args.model if os.path.isdir(args.model) else get_model(args.model)
    pipe = load_pipeline(path, args.device.upper())

    history = ov_genai.ChatHistory()
    if args.prompt:
        print(f"> {args.prompt}")
        history.append({"role": "user", "content": args.prompt})
        ask(pipe, history, args.max_new_tokens, args.repetition_penalty)
        return

    print("Chat started - type 'exit' to quit, 'reset' to start over.\n")
    while True:
        try:
            prompt = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.lower() in ("exit", "quit"):
            break
        if prompt.lower() == "reset":
            history.clear()
            print("(conversation cleared)\n")
            continue
        if prompt:
            print("AI> ", end="")
            history.append({"role": "user", "content": prompt})
            reply = ask(pipe, history, args.max_new_tokens, args.repetition_penalty)
            history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    sys.exit(main())
