"""Generate candidate translations with a local LLM behind llama-server (see src/experiments/translation/llm.py).

Prompt formats:
  plain   the model card's default translation prompt, target bubble only
  ctx     previous (and optionally following) bubbles given as background information
  shuf    ctx with context taken from a random other page of the same book (control)

Example (Hy-MT3 server on port 8091):
  python -m scripts.translation.generate_llm --name hymt3 --port 8091 --formats plain ctx shuf
"""

from __future__ import annotations

import argparse
import random
import time

from src.experiments.translation.items import load_items
from src.experiments.translation.llm import chat_many, strip_reply
from src.experiments.translation.store import write_candidates

PLAIN = ("Translate the following text into English. Note that you should only output the translated "
         "result without any additional explanation:\n\n{ja}")
CTX = ("[Background Information]\n{background}\n\nPlease translate the following text into English, taking "
       "the provided background information into consideration. Output only the English translation of the "
       "source text.\n\n[Source Text]\n{ja}")


INSTRUCT_SYSTEM = ("You are a professional Japanese-to-English manga translator. Translate exactly one speech "
                   "bubble. Use the surrounding bubbles only to understand who is speaking to whom and what "
                   "omitted subjects or objects refer to. Do not translate the surrounding bubbles and do not "
                   "add information that is not in the target bubble. Write natural, concise English that fits "
                   "a speech bubble. Output only the English translation, nothing else.")
INSTRUCT_USER = "{background}\n\nTarget bubble (translate this one only):\n{ja}"


def background(prev: list[str], nxt: list[str]) -> str:
    lines = ["Speech bubbles from the same Japanese manga, in reading order. The source text is one bubble "
             "from this scene; nearby bubbles may be spoken by different characters."]
    if prev:
        lines.append("Bubbles before it:")
        lines += [f"- {x}" for x in prev]
    if nxt:
        lines.append("Bubbles after it:")
        lines += [f"- {x}" for x in nxt]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="system name prefix, e.g. hymt3")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--formats", nargs="+", default=["plain", "ctx"])
    parser.add_argument("--k-prev", type=int, default=4)
    parser.add_argument("--k-next", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--samples", type=int, default=1, help=">1: sample n outputs (stored in hyps)")
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--books", nargs="*")
    parser.add_argument("--instruct", action="store_true",
                        help="general instruction model: system prompt + context (also disables Qwen3 thinking)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    items = load_items(args.books or None)
    if args.debug:
        items = items[:24]
    rng = random.Random(0)
    by_book = {}
    for it in items:
        by_book.setdefault(it.book, []).append(it)
    params = dict(port=args.port, temperature=args.temperature, max_tokens=args.max_tokens,
                  top_p=0.6 if args.temperature else 1.0, top_k=20 if args.temperature else 0,
                  repeat_penalty=1.05, workers=args.workers)
    if args.instruct:
        params["chat_template_kwargs"] = {"enable_thinking": False}
    for fmt in args.formats:
        prompts = []
        for it in items:
            if fmt == "plain":
                text = PLAIN.format(ja=it.ja)
            else:
                source = it
                if fmt == "shuf":
                    others = [o for o in by_book[it.book] if o.page != it.page and o.prev]
                    source = rng.choice(others)
                prev = [c["ja"] for c in source.prev[-args.k_prev:]] if args.k_prev else []
                nxt = [c["ja"] for c in source.next[:args.k_next]] if args.k_next else []
                text = (INSTRUCT_USER if args.instruct else CTX).format(background=background(prev, nxt), ja=it.ja)
            if args.instruct:
                prompts.append([{"role": "system", "content": INSTRUCT_SYSTEM}, {"role": "user", "content": text}])
            else:
                prompts.append([{"role": "user", "content": text}])
        t0 = time.time()
        system = f"{args.name}_{fmt}" + (f"_s{args.samples}" if args.samples > 1 else "")
        replies = [chat_many(prompts, **params) for _ in range(args.samples)]
        rows = []
        for i, it in enumerate(items):
            outs = [strip_reply(r[i]) for r in replies]
            hyps = [{"text": t} for t, issue in outs if not issue]
            first, issue = outs[0]
            rows.append({"id": it.id, "text": first, "issue": issue, "raw": replies[0][i],
                         **({"hyps": hyps} if args.samples > 1 else {})})
        meta = {"system": system, "format": fmt, "prompt": PLAIN if fmt == "plain" else CTX,
                "k_prev": args.k_prev, "k_next": args.k_next, "params": params, "samples": args.samples,
                "n_items": len(items), "seconds": round(time.time() - t0, 1),
                "issues": {k: sum(r["issue"] == k for r in rows) for k in {r["issue"] for r in rows}}}
        write_candidates(system, rows, meta)
        print(f"{system}: {len(rows)} rows, issues {meta['issues']}, {meta['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
