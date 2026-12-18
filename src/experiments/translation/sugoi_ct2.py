"""MIT's Sugoi V4 (CTranslate2) with the extra decoding modes the translation experiments need.

``translate`` goes through MIT's own ``SugoiTranslator.translate`` and so reproduces the archived
baseline. The other modes reuse MIT's tokenization and output cleaning but call CTranslate2 directly:

* ``nbest``: the top-n beam hypotheses, or n samples, per bubble.
* ``translate_with_context``: forced-prefix context decoding. The source is the previous bubble(s)
  followed by the target bubble; the decoder is forced to start with Sugoi's own translation of the
  context, and its continuation is taken as the target's translation. Sugoi was never trained with
  context, so this tests whether a sentence-level NMT model can use dialogue context zero-shot.
"""

from __future__ import annotations

import asyncio
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MIT = ROOT / "third_party" / "manga-image-translator"

# MIT's sentence split: two sentences per chunk, sentence-final dots replaced by "@".
_SPLIT = re.compile(r"(\w[.‥…!?。・]+)")
_DOTS = re.compile(r"[.。]")
DEFAULT_DECODE = dict(beam_size=5, disable_unk=True, replace_unknowns=True, repetition_penalty=3)


class Sugoi:
    def __init__(self, device: str = "cpu"):
        if str(MIT) not in sys.path:
            sys.path.insert(0, str(MIT))
        from manga_translator.translators.sugoi import SugoiTranslator
        from manga_translator.utils import is_valuable_text

        self._valuable = is_valuable_text
        self.mit = SugoiTranslator()
        asyncio.run(self.mit.load("JPN", "ENG", device))
        self.device = device
        self.model = self.mit.model
        self.sp_ja = self.mit.sentence_piece_processors["ja-sugoi"]
        self.sp_en = self.mit.sentence_piece_processors["en-sugoi"]

    # ---- the archived baseline -------------------------------------------------------------
    def translate(self, texts: list[str]) -> list[str]:
        return asyncio.run(self.mit.translate("JPN", "ENG", list(texts)))

    # ---- helpers that mirror MIT's pre/post-processing -------------------------------------
    @staticmethod
    def chunks(text: str) -> list[str]:
        sentences = _SPLIT.split(text)
        return ["".join(sentences[i:i + 4]).translate({ord("."): "@", ord("。"): "@"})
                for i in range(0, len(sentences), 4)]

    @staticmethod
    def flat(text: str) -> str:
        """One chunk, no splitting (used to build context sources)."""
        return _DOTS.sub("@", text)

    def detok(self, tokens: list[str]) -> str:
        text = self.sp_en.decode(tokens)
        return text.replace("@", ".").replace("▁", " ").replace("<unk>", "")

    def clean(self, query: str, text: str) -> str:
        return self.mit._clean_translation_output(query, text, "ENG")

    def _encode(self, texts: list[str]) -> list[list[str]]:
        return self.sp_ja.encode(texts, out_type=str)

    # ---- n-best and sampling ---------------------------------------------------------------
    def nbest(self, texts: list[str], n: int = 4, sampling_topk: int = 1, temperature: float = 1.0,
              seed: int = 0, **decode) -> list[list[dict]]:
        """n hypotheses per text, each {"text", "score"}; chunked texts combine the i-th hypothesis of each chunk."""
        options = DEFAULT_DECODE | decode
        if sampling_topk > 1:
            options |= dict(beam_size=1, sampling_topk=sampling_topk, sampling_temperature=temperature)
            import ctranslate2
            ctranslate2.set_random_seed(seed)
        else:
            options["beam_size"] = max(options["beam_size"], n)
        flat, owners = [], []
        for k, text in enumerate(texts):
            for chunk in self.chunks(text):
                flat.append(chunk)
                owners.append(k)
        results = self.model.translate_batch(self._encode(flat), num_hypotheses=n, return_scores=True,
                                             max_batch_size=32, **options)
        per_text: list[list[list[tuple]]] = [[] for _ in texts]
        for owner, result in zip(owners, results):
            per_text[owner].append([(h, s) for h, s in zip(result.hypotheses, result.scores)])
        output = []
        for text, chunk_hyps in zip(texts, per_text):
            if not self._valuable(text):
                output.append([{"text": text, "score": 0.0}])
                continue
            hyps, seen = [], set()
            for i in range(n):
                parts = [chunk[min(i, len(chunk) - 1)] for chunk in chunk_hyps]
                joined = " ".join(self.detok(tokens) for tokens, _ in parts)
                cleaned = self.clean(text, joined)
                if cleaned not in seen:
                    seen.add(cleaned)
                    hyps.append({"text": cleaned, "score": float(sum(score for _, score in parts))})
            output.append(hyps)
        return output

    # ---- forced-prefix context decoding ----------------------------------------------------
    def translate_with_context(self, targets: list[str], contexts: list[list[str]], sep: str = "@",
                               **decode) -> list[dict]:
        """For each target, its context lines (oldest first). Returns {"text", "context_en", "status"}."""
        options = DEFAULT_DECODE | decode

        def join(lines):
            out = ""
            for line in lines:
                piece = self.flat(line.strip())
                if out and not re.search(r"[@!?！？…‥]$", out):
                    out += sep
                out += piece
            return out

        ctx_src = [join(c) if c else "" for c in contexts]
        full_src = []
        for ctx, target in zip(ctx_src, targets):
            if not ctx:
                full_src.append(None)
                continue
            glue = "" if re.search(r"[@!?！？…‥]$", ctx) else sep
            full_src.append(ctx + glue + self.flat(target.strip()))
        need = [i for i, s in enumerate(full_src) if s]
        ctx_out = self.model.translate_batch(self._encode([ctx_src[i] for i in need]), max_batch_size=32,
                                             **options) if need else []
        prefixes = {i: r.hypotheses[0] for i, r in zip(need, ctx_out)}
        full_out = self.model.translate_batch(
            self._encode([full_src[i] for i in need]), target_prefix=[prefixes[i] for i in need],
            max_batch_size=32, **options) if need else []
        results = []
        lookup = dict(zip(need, full_out))
        for i, target in enumerate(targets):
            if i not in lookup:
                results.append({"text": None, "context_en": None, "status": "no_context"})
                continue
            prefix = prefixes[i]
            tokens = lookup[i].hypotheses[0]
            if tokens[:len(prefix)] != prefix:
                results.append({"text": None, "context_en": self.detok(prefix), "status": "prefix_mismatch"})
                continue
            continuation = tokens[len(prefix):]
            text = self.clean(target, self.detok(continuation).strip())
            status = "ok" if re.search(r"[A-Za-z]", text or "") else "empty"
            results.append({"text": text if status == "ok" else None,
                            "context_en": self.detok(prefix), "status": status})
        return results
