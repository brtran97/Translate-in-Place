"""Generate candidate translations with the local NMT models for every OpenMantra item.

Systems (all on the human Japanese):
  sugoi            MIT Sugoi V4, archived config (beam 5); reproduces the five-way baseline exactly
  sugoi_nbest      Sugoi top-4 beam hypotheses (list in "hyps")
  sugoi_sample     Sugoi, 4 random samples (top-k 10, T 0.8)
  sugoi_ctx{k}     forced-prefix context decoding with the k previous bubbles (falls back to sugoi)
  sugoi_ctx{k}_shuf  same, with k bubbles from a random other page of the same book (control)
  jparacrawl       JParaCrawl big ja-en (MIT's jparacrawl_big), another sentence-level NMT model

Run with the MIT venv: third_party/manga-image-translator/.venv/Scripts/python.exe -m scripts.translation.generate_nmt
"""

from __future__ import annotations

import argparse
import asyncio
import random
import sys
import time

from src.experiments.translation.items import load_items
from src.experiments.translation.store import write_candidates
from src.experiments.translation.sugoi_ct2 import MIT, Sugoi


def shuffled_contexts(items, k, seed=0):
    """Context lines taken from a random different page of the same book (same length k)."""
    rng = random.Random(seed)
    pools = {}
    for it in items:
        pools.setdefault(it.book, []).append(it)
    out = []
    for it in items:
        others = [o for o in pools[it.book] if o.page != it.page and len(o.prev) >= k]
        donor = rng.choice(others)
        out.append([c["ja"] for c in donor.prev[-k:]] if k else [])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--systems", nargs="+",
                        default=["sugoi", "sugoi_nbest", "sugoi_sample", "sugoi_ctx1", "sugoi_ctx2",
                                 "sugoi_ctx1_shuf", "jparacrawl"])
    parser.add_argument("--sep", default="@", help="separator between context lines and the target")
    parser.add_argument("--rp", type=float, default=3.0, help="repetition penalty for context decoding")
    parser.add_argument("--suffix", default="", help="appended to context system names (for variants)")
    parser.add_argument("--same-page", action="store_true", help="context only from the same page")
    parser.add_argument("--debug", action="store_true", help="first 40 items only")
    args = parser.parse_args()

    items = load_items()
    if args.debug:
        items = items[:40]
    texts = [it.ja for it in items]
    sugoi = Sugoi("cpu")
    base = None
    for system in args.systems:
        t0 = time.time()
        meta = {"system": system, "n_items": len(items)}
        if system == "sugoi":
            out = sugoi.translate(texts)
            rows = [{"id": it.id, "text": o} for it, o in zip(items, out)]
            meta |= {"decode": "MIT SugoiTranslator.translate, beam 5, repetition_penalty 3", "device": "cpu"}
        elif system == "sugoi_nbest":
            out = sugoi.nbest(texts, n=4)
            rows = [{"id": it.id, "text": h[0]["text"], "hyps": h} for it, h in zip(items, out)]
            meta |= {"decode": "beam 5, 4 hypotheses, repetition_penalty 3"}
        elif system == "sugoi_sample":
            out = sugoi.nbest(texts, n=4, sampling_topk=10, temperature=0.8, seed=0)
            rows = [{"id": it.id, "text": h[0]["text"], "hyps": h} for it, h in zip(items, out)]
            meta |= {"decode": "random sampling top-k 10, T 0.8, 4 samples, seed 0"}
        elif system.startswith("sugoi_ctx"):
            spec = system[len("sugoi_ctx"):]
            shuffled = spec.endswith("_shuf")
            k = int(spec.replace("_shuf", ""))
            if shuffled:
                contexts = shuffled_contexts(items, k)
            else:
                contexts = [[c["ja"] for c in it.prev if not args.same_page or c["page"] == it.page][-k:]
                            for it in items]
            if base is None:
                base = sugoi.translate(texts)
            res = sugoi.translate_with_context(texts, contexts, sep=args.sep, repetition_penalty=args.rp)
            rows = []
            for it, ctx, r, b in zip(items, contexts, res, base):
                rows.append({"id": it.id, "text": r["text"] if r["status"] == "ok" else b,
                             "status": r["status"], "context_ja": ctx, "context_en": r["context_en"]})
            system = system + args.suffix
            meta |= {"decode": f"forced-prefix context, k={k}, sep={args.sep!r}, rp={args.rp}, "
                               f"same_page={args.same_page}, shuffled={shuffled}; fallback to sugoi",
                     "status": {s: sum(r["status"] == s for r in res) for s in {r["status"] for r in res}}}
            meta["system"] = system
        elif system == "jparacrawl":
            sys.path.insert(0, str(MIT))
            from manga_translator.translators.sugoi import JparacrawlBigTranslator
            jp = JparacrawlBigTranslator()
            asyncio.run(jp.load("JPN", "ENG", "cpu"))
            out = asyncio.run(jp.translate("JPN", "ENG", texts))
            rows = [{"id": it.id, "text": o} for it, o in zip(items, out)]
            meta |= {"decode": "MIT JparacrawlBigTranslator, beam 5, repetition_penalty 3"}
        else:
            raise ValueError(system)
        meta["seconds"] = round(time.time() - t0, 1)
        path = write_candidates(system, rows, meta)
        print(f"{system}: {len(rows)} rows in {meta['seconds']} s -> {path}", flush=True)


if __name__ == "__main__":
    main()
