#!/usr/bin/env python3
"""Minimal local Ollama chat client (no external deps)."""
import json, os, time, urllib.request

HOST = os.environ.get("LLM_HOST", "http://127.0.0.1:11434")
MODEL = os.environ.get("LLM_MODEL", "qwen3.5:9b")


def chat(messages, model=MODEL, host=HOST, think=False, fmt="json", temperature=0.0, num_ctx=16384, num_predict=4096, timeout=300):
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": think,
        "format": fmt,
        "options": {"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict},
    }
    _ka = os.environ.get("LLM_KEEP_ALIVE")
    if _ka:
        payload["keep_alive"] = _ka
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(host + "/api/chat", data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        obj = json.loads(r.read().decode("utf-8"))
    content = obj.get("message", {}).get("content", "")
    return content, obj, time.time() - t0
