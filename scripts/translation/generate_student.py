"""Translate every OpenMantra item with a fine-tuned Sugoi (CTranslate2 export from train_sugoi.py).

The source format matches training: up to --context previous bubbles, each followed by "<s>", then the
target. --shuffled takes the context from a random other page of the same book (control).
Decoding and output cleaning follow MIT's Sugoi (beam 5, repetition penalty 3).

  python -m scripts.translation.generate_student --model models/sugoi_ft/ctx2 --name sugoift_ctx2 --context 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import ctranslate2

from scripts.translation.generate_nmt import shuffled_contexts
from scripts.translation.train_sugoi import source_pieces
from src.experiments.translation.items import load_items
from src.experiments.translation.store import write_candidates
from src.experiments.translation.sugoi_ct2 import DEFAULT_DECODE, Sugoi


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--context", type=int, default=2)
    parser.add_argument("--shuffled", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    items = load_items()
    sugoi = Sugoi("cpu")  # tokenizers and MIT's output cleaning
    model = ctranslate2.Translator(str(args.model), device=args.device)
    if args.shuffled:
        contexts = shuffled_contexts(items, args.context)
    else:
        contexts = [[c["ja"] for c in it.prev][-args.context:] if args.context else [] for it in items]
    t0 = time.time()
    src = [source_pieces(sugoi.sp_ja, ctx, it.ja, args.context) for it, ctx in zip(items, contexts)]
    out = model.translate_batch(src, max_batch_size=32, **DEFAULT_DECODE)
    rows = []
    for it, ctx, r in zip(items, contexts, out):
        text = sugoi.clean(it.ja, sugoi.detok(r.hypotheses[0]).strip())
        rows.append({"id": it.id, "text": text, "context_ja": ctx})
    meta = {"system": args.name, "model": str(args.model), "context": args.context, "shuffled": args.shuffled,
            "decode": DEFAULT_DECODE, "seconds": round(time.time() - t0, 1)}
    train_log = args.model / "train_log.json"
    if train_log.exists():
        meta["train"] = json.loads(train_log.read_text(encoding="utf-8"))["args"]
    write_candidates(args.name, rows, meta)
    print(f"{args.name}: {len(rows)} rows in {meta['seconds']} s")


if __name__ == "__main__":
    main()
