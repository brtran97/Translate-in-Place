"""LLM selector: pick one of the pooled candidate translations, never rewrite.

For each item the distinct candidates of the pool systems are shown in two random orders. The selector
switches away from the default system (Sugoi) only when both orders pick the same non-default string
("agree" rule); "first" uses the first order's pick alone. --no-context hides the surrounding bubbles
(control: does the selector use context?).

  python -m scripts.translation.select_llm --name qwen3_ctx3 --pool sugoi hymt3_ctx qwen3_ctx --port 8092
Writes results/translation/research/selections/<name>.json (agree rule) and <name>_first.json.
"""

from __future__ import annotations

import argparse
import json
import random
import re

from src.experiments.translation.items import load_items
from src.experiments.translation.llm import chat_many
from src.experiments.translation.store import RESEARCH, read_candidates

SYSTEM = ("You are an expert Japanese-to-English manga translation reviewer. You will see one target speech "
          "bubble, optionally with the surrounding bubbles, and several candidate English translations of the "
          "target bubble. Choose the candidate that best preserves the meaning of the target bubble (who does "
          "what to whom, negation, intent, key content) and reads naturally in a speech bubble. Penalize "
          "candidates that add content from other bubbles or drop content. Answer with the candidate number only.")


def prompt(it, cands, with_context):
    lines = []
    if with_context:
        before = [c["ja"] for c in it.prev[-4:]]
        after = [c["ja"] for c in it.next[:2]]
        lines.append("Bubbles before the target (oldest first):")
        lines += [f"- {x}" for x in before] or ["- (none)"]
        lines.append("Bubbles after the target:")
        lines += [f"- {x}" for x in after] or ["- (none)"]
        lines.append("")
    lines.append(f"Target bubble: {it.ja}")
    lines.append("")
    lines.append("Candidate translations of the target bubble:")
    lines += [f"{k + 1}. {c}" for k, c in enumerate(cands)]
    lines.append("")
    lines.append("Which candidate is best? Answer with its number only.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--pool", nargs="+", required=True, help="systems; the first is the default")
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--no-context", action="store_true")
    parser.add_argument("--books", nargs="*")
    args = parser.parse_args()

    items = load_items(args.books or None)
    cands = {s: read_candidates(s) for s in args.pool}
    rng = random.Random(f"select-{args.name}")
    jobs, orders = [], []
    for it in items:
        strings = []
        for s in args.pool:
            t = (cands[s][it.id]["text"] or "").strip()
            if t and t not in strings:
                strings.append(t)
        perms = []
        for _ in range(2):
            p = strings[:]
            rng.shuffle(p)
            perms.append(p)
        orders.append((strings, perms))
        for p in perms:
            jobs.append(prompt(it, p, not args.no_context))
    replies = chat_many(jobs, port=args.port, temperature=0.0, max_tokens=8,
                        chat_template_kwargs={"enable_thinking": False})
    agree, first, stats = {}, {}, {"single": 0, "agree_switch": 0, "agree_default": 0, "disagree": 0, "bad": 0}
    for n, (it, (strings, perms)) in enumerate(zip(items, orders)):
        default = strings[0] if strings else ""
        if len(strings) <= 1:
            agree[it.id] = first[it.id] = default
            stats["single"] += 1
            continue
        picks = []
        for k, p in enumerate(perms):
            m = re.search(r"\d+", re.sub(r"<think>.*?</think>", "", replies[2 * n + k], flags=re.S))
            idx = int(m.group()) - 1 if m else -1
            picks.append(p[idx] if 0 <= idx < len(p) else None)
        first[it.id] = picks[0] or default
        if picks[0] is None or picks[1] is None:
            stats["bad"] += 1
            agree[it.id] = default
        elif picks[0] == picks[1]:
            agree[it.id] = picks[0]
            stats["agree_switch" if picks[0] != default else "agree_default"] += 1
        else:
            agree[it.id] = default
            stats["disagree"] += 1
    out = RESEARCH / "selections"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(agree, ensure_ascii=False, indent=0), encoding="utf-8")
    (out / f"{args.name}_first.json").write_text(json.dumps(first, ensure_ascii=False, indent=0), encoding="utf-8")
    meta = {"pool": args.pool, "context": not args.no_context, "stats": stats, "system_prompt": SYSTEM}
    (out / f"{args.name}.meta.txt").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(args.name, stats)


if __name__ == "__main__":
    main()
