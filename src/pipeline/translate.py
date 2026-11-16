"""Japanese-to-English translation. Sentence-level (k=0) for now; Experiment 2 adds context."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence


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
