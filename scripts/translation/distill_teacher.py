"""Teacher translations of Manga109 dialogue for distilling a context-aware LLM into Sugoi.

Samples target text boxes from data/manga109_dialogue.jsonl (see manga109_dialogue.py), gives the teacher
the same background prompt as the hymt3_ctx system (4 previous and 2 following boxes), and appends
{"book","page","order","ctx","next","ja","en"} lines to data/distill/<name>.jsonl. Resumable.

  python -m scripts.translation.distill_teacher --name hymt3_ctx --n 30000 --port 8091
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from src.experiments.translation.llm import chat_many, strip_reply
from src.pipeline.translate import needs_translation
from src.experiments.translation.prompts import CTX, background

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="hymt3_ctx")
    parser.add_argument("--n", type=int, default=30000)
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chunk", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = [json.loads(l) for l in (ROOT / "data" / "manga109_dialogue.jsonl").open(encoding="utf-8")]
    seqs = {}
    for r in rows:
        seqs.setdefault(r["book"], []).append(r)
    candidates = []
    for book, seq in seqs.items():
        seq.sort(key=lambda r: (r["page"], r["order"]))
        for k, r in enumerate(seq):
            if needs_translation(r["ja"]) and 1 <= len(r["ja"]) <= 80:
                candidates.append((book, k))
    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    chosen = candidates[:args.n]
    out = ROOT / "data" / "distill" / f"{args.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in out.open(encoding="utf-8"):
            d = json.loads(l)
            done.add((d["book"], d["page"], d["order"]))
    todo = [(b, k) for b, k in chosen if (b, seqs[b][k]["page"], seqs[b][k]["order"]) not in done]
    print(f"{len(chosen)} targets, {len(done)} done, {len(todo)} to go", flush=True)
    params = dict(port=args.port, temperature=0.0, max_tokens=160, top_p=1.0, top_k=0, repeat_penalty=1.05)
    t0 = time.time()
    for start in range(0, len(todo), args.chunk):
        batch = todo[start:start + args.chunk]
        prompts, meta = [], []
        for book, k in batch:
            seq = seqs[book]
            prev = [x["ja"] for x in seq[max(0, k - 4):k]]
            nxt = [x["ja"] for x in seq[k + 1:k + 3]]
            r = seq[k]
            prompts.append([{"role": "user", "content": CTX.format(background=background(prev, nxt), ja=r["ja"])}])
            meta.append({"book": book, "page": r["page"], "order": r["order"], "ctx": prev, "next": nxt, "ja": r["ja"]})
        replies = chat_many(prompts, workers=args.workers, **params)
        with out.open("a", encoding="utf-8") as f:
            for m, reply in zip(meta, replies):
                text, issue = strip_reply(reply)
                if not issue:
                    f.write(json.dumps(m | {"en": text}, ensure_ascii=False) + "\n")
        n = start + len(batch)
        rate = n / (time.time() - t0)
        print(f"{n}/{len(todo)} done, {rate:.1f}/s, eta {(len(todo) - n) / rate / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
