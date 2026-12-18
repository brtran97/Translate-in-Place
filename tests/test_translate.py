"""Tests for the pipeline translators: page context, the Hy-MT3 client against a fake llama.cpp server,
quality presets, and (when the local models are present) the distilled Sugoi."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from src.pipeline import translate as T


def test_page_context_skips_empty_and_respects_k():
    texts = ["a", "", "b", "c", "d", "e"]
    assert T.page_context(texts, 3, 2, 1) == (["a", "b"], ["d"])
    assert T.page_context(texts, 0, 4, 2) == ([], ["b", "c"])
    assert T.page_context(texts, 5, 0, 2) == ([], [])


ENGLISH = {"おはよう": "good morning", "BADCTX です": "badctx", "BADALL です": "badall", "またね": "see you",
           "BADPAGE です": "badpage"}


class FakeLlama:
    """Answers /health and /v1/chat/completions. Prompts containing a marker get a Japanese reply
    (fails validation): 'BADCTX' only for the context prompt, 'BADALL' for every prompt."""

    def __init__(self):
        self.prompts = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, obj):
                body = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._send({"status": "ok"})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt = req["messages"][-1]["content"]
                outer.prompts.append(prompt)
                if "numbered speech bubbles" in prompt:  # page format: one "k. ..." line per bubble
                    out = []
                    for line in prompt.split("\n\n")[-1].splitlines():
                        k, text = line.split(". ", 1)
                        out.append(f"{k}. 日本語" if "BADPAGE" in text else f"{k}. PAGE: {ENGLISH[text]}")
                    self._send({"choices": [{"message": {"content": "\n".join(out)}}]})
                    return
                is_ctx = prompt.startswith("[Background Information]")
                source = prompt.rsplit("\n", 1)[-1]  # the bubble to translate (last line of both prompts)
                if "BADALL" in source or ("BADCTX" in source and is_ctx):
                    reply = "日本語のまま"
                else:
                    reply = ("CTX: " if is_ctx else "PLAIN: ") + ENGLISH[source]
                self._send({"choices": [{"message": {"content": reply}}]})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture
def llama():
    fake = FakeLlama()
    yield fake
    fake.close()


class Stub(T.Translator):
    def translate(self, texts):
        return [f"stub {t}" for t in texts]


def test_hymt3_uses_page_context_and_falls_back(llama):
    tr = T.HyMT3Translator(port=llama.port, k_prev=2, k_next=1, workers=2, fallback=Stub())
    texts = ["おはよう", "．．．", "BADCTX です", "BADALL です", "またね"]
    out = tr.translate(texts)
    assert out[0] == "CTX: good morning"
    assert out[1] == "..."  # punctuation only: passed through, never sent
    assert out[2] == "PLAIN: badctx"  # context reply not English -> plain retry
    assert out[3] == "stub BADALL です"  # both invalid -> fallback translator
    assert out[4] == "CTX: see you"
    assert tr.stats == {"ok": 2, "line_retry": 0, "plain_retry": 1, "fallback": 1}
    ctx_prompt = next(p for p in llama.prompts if p.endswith("BADALL です") and p.startswith("[Background"))
    assert "- ．．．\n- BADCTX です" in ctx_prompt  # the 2 previous bubbles, in order
    assert "Bubbles after it:\n- またね" in ctx_prompt


def test_hymt3_page_format_carries_previous_page(llama):
    tr = T.HyMT3Translator(port=llama.port, k_prev=2, k_next=1, workers=2, fallback=Stub(), format="page")
    out = tr.translate(["おはよう", "．．．", "BADPAGE です"])
    assert out == ["PAGE: good morning", "...", "CTX: badpage"]  # an invalid line goes through the ctx prompt
    assert tr.stats == {"ok": 1, "line_retry": 1, "plain_retry": 0, "fallback": 0}
    first = llama.prompts[0]
    assert not first.startswith("[Background") and first.endswith("1. おはよう\n2. BADPAGE です")
    assert tr.translate(["またね"]) == ["PAGE: see you"]
    second = llama.prompts[-1]
    # the last 2 bubbles of the previous page with the English used; punctuation shows no English
    assert "- ．．．\n- BADPAGE です => CTX: badpage\n\n" in second
    tr.reset()
    tr.translate(["またね"])
    assert not llama.prompts[-1].startswith("[Background")


def test_hymt3_without_server_explains_how_to_start():
    with pytest.raises(RuntimeError, match="llama-server"):
        T.HyMT3Translator(port=1)


def test_presets_pick_engine_and_resolve_fallback(llama, monkeypatch):
    monkeypatch.setattr(T, "SugoiTranslator", lambda *a, **k: Stub())
    cfg = {"quality": "best",
           "fast": {"name": "sugoi", "model_dir": "x"},
           "best": {"name": "hymt3", "port": llama.port, "fallback": "fast"}}
    tr = T.build_translator(cfg)
    assert isinstance(tr, T.HyMT3Translator) and isinstance(tr.fallback, Stub)
    assert isinstance(T.build_translator(dict(cfg, quality="fast")), Stub)
    with pytest.raises(ValueError, match="unknown quality"):
        T.build_translator(dict(cfg, quality="ultra"))


def test_fallback_device(llama, monkeypatch):
    seen = []
    monkeypatch.setattr(T, "SugoiTranslator", lambda *a, device="cpu", **k: seen.append(device) or Stub())
    cfg = {"quality": "best", "fast": {"name": "sugoi", "model_dir": "x"},
           "best": {"name": "hymt3", "port": llama.port, "fallback": "fast"}}
    T.build_translator(cfg, device="cuda")
    T.build_translator({**cfg, "best": {**cfg["best"], "fallback_device": "cpu"}}, device="cuda")
    assert seen == ["cuda", "cpu"]  # default: the pipeline device; fallback_device overrides it


def test_final_config_presets():
    import yaml
    cfg = yaml.safe_load(Path("configs/pipeline/final.yaml").read_text(encoding="utf-8"))["translator"]
    # Public release: nllb is the default and best's fallback, the only engine a fresh clone has (fast is local only)
    assert cfg["quality"] == "nllb" and cfg["best"]["fallback"] == "nllb" and cfg["best"]["fallback_device"] == "cpu"
    assert cfg["fast"]["name"] == "sugoi" and cfg["best"]["name"] == "hymt3" and cfg["nllb"]["name"] == "nllb"
    assert cfg["best"]["format"] == "page"  # hymt3_page (context_formats_findings.md)
    assert (cfg["best"]["k_prev"], cfg["best"]["k_next"]) == (4, 2)  # as in hymt3_page / hymt3_ctx


NOCTX = Path("models/sugoi_ft/noctx")
CTX2 = Path("models/sugoi_ft/ctx2")


@pytest.mark.skipif(not (NOCTX / "model.bin").exists(), reason="distilled Sugoi is local only")
def test_distilled_sugoi_translates_and_builds_context_source():
    pytest.importorskip("ctranslate2")
    tr = T.SugoiTranslator(NOCTX, context=0)
    out = tr.translate(["おはようございます", "！？", "ありがとう"])
    assert out[1] == "!?" and all(any(c.isalpha() and c.isascii() for c in s) for s in (out[0], out[2]))
    tr.context = 2
    src = tr._source(["前", "次", "今"], 2)
    assert src.count(T.SUGOI_SEP) == 2 and src[-1] != T.SUGOI_SEP
