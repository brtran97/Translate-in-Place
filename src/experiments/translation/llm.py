"""Minimal client for a local llama.cpp server (OpenAI-compatible chat endpoint)."""

from __future__ import annotations

import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿]")


def chat(messages: list[dict], port: int = 8091, timeout: float = 300, **params) -> str:
    body = {"messages": messages, "stream": False} | params
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        reply = json.loads(response.read().decode("utf-8"))
    return reply["choices"][0]["message"].get("content") or ""


def chat_many(prompts: list[list[dict]], workers: int = 8, **params) -> list[str]:
    def one(messages):
        try:
            return chat(messages, **params)
        except Exception as exc:  # keep going; the caller records the failure
            return f"<<ERROR {type(exc).__name__}: {exc}>>"
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, prompts))


def strip_reply(text: str) -> tuple[str, str | None]:
    """Remove thinking blocks and wrappers; return (english, issue)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if text.startswith("<<ERROR"):
        return "", "request_error"
    text = text.strip().strip("`").strip()
    if text.lower().startswith("english:"):
        text = text[8:].strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    if not text:
        return "", "empty"
    if CJK.search(text) or not re.search("[A-Za-z]", text):
        return "", "non_english"
    return text, None
