"""Japanese-to-English translation for the pipeline.

Every translator takes one page's bubbles in reading order, so a translator can use the neighbouring
bubbles on the page as context. Two quality modes come out of Experiment 2
(docs/translation_research/findings.md, page_eval_findings.md):

* fast: the distilled Sugoi (276M, CTranslate2): 85% acceptable vs. 79% for stock Sugoi, same speed.
* best: Hy-MT3-7B behind a local llama.cpp server, with the previous 4 and next 2 bubbles of the page as
  background: 88% acceptable, and whole pages read better with real context than without.

NLLB stays as the proposal's baseline.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from pathlib import Path


def needs_translation(text: str) -> bool:
    """False for punctuation-only bubbles like "．．．" or "！？", which models hallucinate on.

    Kana and kanji count as letters (str.isalpha is True for them).
    """
    return any(ch.isalpha() for ch in text)


def passthrough(text: str) -> str:
    """Untranslated text, with full-width punctuation mapped to ASCII ("．．．！" -> "...!")."""
    return unicodedata.normalize("NFKC", text).strip()


class Translator:
    """Interface: translate(list of Japanese strings) -> list of English strings, same order."""

    def translate(self, texts: Sequence[str]) -> list[str]:
        raise NotImplementedError


class NLLBTranslator(Translator):
    def __init__(self, model: str = "facebook/nllb-200-distilled-600M", src_lang: str = "jpn_Jpan",
                 tgt_lang: str = "eng_Latn", device: str = "cpu", num_beams: int = 4,
                 max_new_tokens: int = 128, batch_size: int = 8, no_repeat_ngram_size: int = 3,
                 max_len_ratio: float = 3.0):
        """no_repeat_ngram_size and max_len_ratio stop degenerate loops
        (e.g. "いや...!!" -> "No, no, no, ..." for 128 tokens). The output is capped at
        max_len_ratio x the longest input in the batch (in tokens), plus 10."""
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(model, src_lang=src_lang)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model).to(device).eval()
        self.model.generation_config.max_length = None  # we set max_new_tokens instead
        self.device = device
        self.tgt_id = self.tok.convert_tokens_to_ids(tgt_lang)
        self.num_beams, self.max_new_tokens, self.batch_size = num_beams, max_new_tokens, batch_size
        self.no_repeat_ngram_size, self.max_len_ratio = no_repeat_ngram_size, max_len_ratio

    def translate(self, texts: Sequence[str]) -> list[str]:
        out = [passthrough(t) for t in texts]
        todo = [(i, t) for i, t in enumerate(texts) if needs_translation(t)]
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start:start + self.batch_size]
            enc = self.tok([t for _, t in batch], return_tensors="pt", padding=True).to(self.device)
            cap = min(self.max_new_tokens, int(enc["input_ids"].shape[1] * self.max_len_ratio) + 10)
            with self._torch.no_grad():
                gen = self.model.generate(**enc, forced_bos_token_id=self.tgt_id, num_beams=self.num_beams,
                                          max_new_tokens=cap, no_repeat_ngram_size=self.no_repeat_ngram_size)
            for (i, _), text in zip(batch, self.tok.batch_decode(gen, skip_special_tokens=True)):
                out[i] = text
        return out


def page_context(texts: Sequence[str], i: int, k_prev: int, k_next: int) -> tuple[list[str], list[str]]:
    """The nonempty bubbles before and after bubble i on the page, in reading order."""
    prev = [t.strip() for t in texts[:i] if t.strip()][-k_prev:] if k_prev else []
    nxt = [t.strip() for t in texts[i + 1:] if t.strip()][:k_next] if k_next else []
    return prev, nxt


SUGOI_SEP = "<s>"  # separator piece between context bubbles and the target (scripts/translation/train_sugoi.py)


class SugoiTranslator(Translator):
    """Sugoi V4 through MIT's tokenizers and output cleaning (src/experiments/translation/sugoi_ct2.py).

    model_dir=None runs MIT's stock Sugoi exactly as the archived baseline. A model_dir is a fine-tuned
    CTranslate2 export from train_sugoi.py (the distilled Sugoi); `context` must match how it was trained
    (0 for models/sugoi_ft/noctx, 2 for models/sugoi_ft/ctx2). Decoding follows MIT (beam 5, repetition
    penalty 3). Needs ctranslate2 and MIT's manga-image-translator (third_party/).
    """

    def __init__(self, model_dir: str | Path | None = None, context: int = 0, device: str = "cpu"):
        from src.experiments.translation.sugoi_ct2 import DEFAULT_DECODE, Sugoi
        self.sugoi = Sugoi("cpu")  # tokenizers and cleaning; also the stock model
        self.decode = DEFAULT_DECODE
        self.context = context
        self.model = None
        if model_dir is not None:
            import ctranslate2
            model_dir = Path(model_dir)
            if not (model_dir / "model.bin").exists():
                raise FileNotFoundError(f"{model_dir}/model.bin not found: the distilled Sugoi is local only "
                                        "(rebuild with scripts/translation/distill_teacher.py + train_sugoi.py)")
            ct2_device = "cuda" if device == "cuda" and ctranslate2.get_cuda_device_count() else "cpu"
            self.model = ctranslate2.Translator(str(model_dir), device=ct2_device)
            if ct2_device == "cuda":
                # The CUDA libraries load on the first translation, not here: CTranslate2 wheels are built
                # for CUDA 12, so a torch install that ships only CUDA 13 fails mid-run. Probe once and
                # fall back to the CPU (about 50 ms a bubble) rather than crashing the pipeline.
                try:
                    self.model.translate_batch([["▁"]], max_decoding_length=1)
                except RuntimeError as e:
                    import warnings
                    warnings.warn(f"distilled Sugoi: CUDA unusable ({e}); running on the CPU", stacklevel=2)
                    self.model = ctranslate2.Translator(str(model_dir), device="cpu")

    def _source(self, texts: Sequence[str], i: int) -> list[str]:
        prev, _ = page_context(texts, i, self.context, 0)
        sp = self.sugoi.sp_ja
        pieces = []
        for line in prev:
            pieces += sp.encode(self.sugoi.flat(line), out_type=str) + [SUGOI_SEP]
        return pieces + sp.encode(self.sugoi.flat(texts[i].strip()), out_type=str)

    def translate(self, texts: Sequence[str]) -> list[str]:
        out = [passthrough(t) for t in texts]
        todo = [i for i, t in enumerate(texts) if needs_translation(t)]
        if not todo:
            return out
        if self.model is None:
            for i, en in zip(todo, self.sugoi.translate([texts[i] for i in todo])):
                out[i] = en
            return out
        results = self.model.translate_batch([self._source(texts, i) for i in todo], max_batch_size=32,
                                             **self.decode)
        for i, r in zip(todo, results):
            out[i] = self.sugoi.clean(texts[i], self.sugoi.detok(r.hypotheses[0]).strip())
        return out


class HyMT3Translator(Translator):
    """Hy-MT3-7B behind a local llama.cpp server (OpenAI-compatible), using the page as context.

    Two formats (src/experiments/translation/prompts.py), both with greedy decoding:
      page    the hymt3_page system: the whole page in one request as numbered lines, with the last k_prev
              bubbles of the previous page translated in this run, and their English, as background.
              Lines that are missing or not English go through the bubble path below.
      bubble  the hymt3_ctx system: one request per bubble, with the previous k_prev and next k_next bubbles
              of the page as background.
    A bubble reply that is empty or not English is retried once with the plain prompt; if that fails too,
    `fallback` (e.g. the fast translator) is used. Pages are assumed to come in reading order (one chapter
    per run); call reset() between unrelated pages. Start the server first, e.g.:
        llama-server -m models/gguf/hy-mt3/Hy-MT3-7B-Q4_K_M.gguf --port 8091 -ngl 99 -np 8 -c 16384
    """

    def __init__(self, port: int = 8091, k_prev: int = 4, k_next: int = 2, max_tokens: int = 160,
                 workers: int = 8, timeout: float = 120, fallback: Translator | None = None,
                 format: str = "bubble"):
        if format not in ("page", "bubble"):
            raise ValueError(f"unknown hymt3 format {format!r}; use 'page' or 'bubble'")
        self.port, self.k_prev, self.k_next, self.workers, self.timeout = port, k_prev, k_next, workers, timeout
        self.params = dict(temperature=0.0, max_tokens=max_tokens, top_p=1.0, top_k=0, repeat_penalty=1.05)
        self.fallback = fallback
        self.format = format
        self.history: list[tuple[str, str]] = []  # (ja, en) of the previous page, for the page format
        self.stats = {"ok": 0, "line_retry": 0, "plain_retry": 0, "fallback": 0}
        self._check_server()

    def reset(self) -> None:
        """Forget the previous page (start of a new chapter or an unrelated page)."""
        self.history = []

    def _check_server(self) -> None:
        import urllib.request
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
                r.read()
        except Exception as exc:
            raise RuntimeError(
                f"no llama.cpp server on port {self.port} ({type(exc).__name__}). Start Hy-MT3 first:\n"
                f"  llama-server -m models/gguf/hy-mt3/Hy-MT3-7B-Q4_K_M.gguf --port {self.port} -ngl 99 -np 8 -c 16384\n"
                "or use --quality fast.") from exc

    def _ask(self, prompts: list[str], max_tokens: int | None = None) -> list[tuple[str, str | None]]:
        from src.experiments.translation.llm import chat_many, strip_reply
        params = dict(self.params, **({"max_tokens": max_tokens} if max_tokens else {}))
        replies = chat_many([[{"role": "user", "content": p}] for p in prompts], workers=self.workers,
                            port=self.port, timeout=self.timeout, **params)
        return [strip_reply(r) for r in replies]

    def _ask_raw(self, prompt: str, max_tokens: int) -> str:
        from src.experiments.translation.llm import chat
        try:
            return chat([{"role": "user", "content": prompt}], port=self.port, timeout=self.timeout,
                        **dict(self.params, max_tokens=max_tokens))
        except Exception:  # treated as every line missing; the bubble path takes over
            return ""

    def translate(self, texts: Sequence[str]) -> list[str]:
        out = [passthrough(t) for t in texts]
        todo = [i for i, t in enumerate(texts) if needs_translation(t)]
        if not todo:
            return out
        failed = todo
        if self.format == "page":
            from src.experiments.translation.llm import strip_reply
            from src.experiments.translation.prompts import page_prompt, parse_numbered
            prompt = page_prompt([texts[i] for i in todo], self.history[-self.k_prev:] if self.k_prev else [])
            lines = parse_numbered(self._ask_raw(prompt, self.params["max_tokens"] * len(todo)), len(todo))
            failed = []
            for i, line in zip(todo, lines):
                en, issue = strip_reply(line) if line else ("", "missing_line")
                if issue:
                    failed.append(i)
                else:
                    out[i] = en
                    self.stats["ok"] += 1
            self.stats["line_retry"] += len(failed)
        self._bubbles(texts, failed, out, count_ok=self.format == "bubble")
        if self.format == "page":
            # as in the experiment: untranslated bubbles (sound effects, punctuation) show no English
            self.history = [(t, out[i] if needs_translation(t) else "") for i, t in enumerate(texts) if t.strip()]
        return out

    def _bubbles(self, texts: Sequence[str], todo: list[int], out: list[str], count_ok: bool) -> None:
        """The hymt3_ctx prompt for these bubbles, then the plain prompt, then the fallback translator."""
        from src.experiments.translation.prompts import CTX, PLAIN, background
        if not todo:
            return
        prompts = []
        for i in todo:
            prev, nxt = page_context(texts, i, self.k_prev, self.k_next)
            prompts.append(CTX.format(background=background(prev, nxt), ja=texts[i].strip()))
        failed = []
        for i, (en, issue) in zip(todo, self._ask(prompts)):
            if issue:
                failed.append(i)
            else:
                out[i] = en
                if count_ok:
                    self.stats["ok"] += 1
        if failed:
            still = []
            for i, (en, issue) in zip(failed, self._ask([PLAIN.format(ja=texts[i].strip()) for i in failed])):
                if issue:
                    still.append(i)
                else:
                    out[i] = en
                    self.stats["plain_retry"] += 1
            if still and self.fallback is not None:
                for i, en in zip(still, self.fallback.translate([texts[i] for i in still])):
                    out[i] = en
                    self.stats["fallback"] += 1


def build_translator(cfg: dict, device: str = "cpu") -> Translator:
    """A translator from the pipeline config's `translator` block.

    Either a single engine ({"name": "nllb" | "sugoi" | "hymt3", ...}) or quality presets:
    {"quality": "fast", "fast": {...}, "best": {...}, "nllb": {...}}. A preset may name another preset as
    its `fallback` (used by hymt3 for replies that fail validation), and `fallback_device` to load it elsewhere
    (default: `device`). final.yaml loads best's NLLB fallback on the CPU, so it doesn't take ~2.5 GB of GPU
    memory next to the llama.cpp server.
    """
    if "quality" in cfg:
        presets = {k: v for k, v in cfg.items() if isinstance(v, dict)}
        if cfg["quality"] not in presets:
            raise ValueError(f"unknown quality {cfg['quality']!r}; choose from {sorted(presets)}")
        engine = dict(presets[cfg["quality"]])
        if isinstance(engine.get("fallback"), str):
            engine["fallback"] = build_translator(presets[engine["fallback"]], engine.get("fallback_device", device))
        cfg = engine
    name = cfg.get("name", "nllb")
    if name == "nllb":
        return NLLBTranslator(cfg.get("model", "facebook/nllb-200-distilled-600M"), cfg.get("src_lang", "jpn_Jpan"),
                              cfg.get("tgt_lang", "eng_Latn"), device=device, num_beams=cfg.get("num_beams", 4),
                              max_new_tokens=cfg.get("max_new_tokens", 128), batch_size=cfg.get("batch_size", 8),
                              no_repeat_ngram_size=cfg.get("no_repeat_ngram_size", 3),
                              max_len_ratio=cfg.get("max_len_ratio", 3.0))
    if name == "sugoi":
        return SugoiTranslator(cfg.get("model_dir"), context=cfg.get("context", 0), device=device)
    if name == "hymt3":
        fallback = cfg.get("fallback")
        return HyMT3Translator(port=cfg.get("port", 8091), k_prev=cfg.get("k_prev", 4), k_next=cfg.get("k_next", 2),
                               max_tokens=cfg.get("max_tokens", 160), workers=cfg.get("workers", 8),
                               fallback=fallback if isinstance(fallback, Translator) else None,
                               format=cfg.get("format", "bubble"))
    raise ValueError(f"unknown translator {name!r}")
