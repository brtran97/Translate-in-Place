"""Write blind 'does this bubble need context?' labelling packets for the held-out targets.

Each packet shows the Japanese target, the same 4 previous / 2 next bubbles the ctx prompt used, and both
human references. It never shows candidates or grades. Plan: docs/translation_research/context_subsets_plan.md

  python -m scripts.translation.context_pack --batches 4 --second 80
"""

from __future__ import annotations

import argparse
import json
import random

from src.experiments.translation.items import final_target_ids, load_items
from src.experiments.translation.store import RESEARCH

OUT = RESEARCH / "context_labels"

GUIDE = """# Context-need labelling, {name}

For each bubble below, decide whether translating it correctly into English needs information that is **not
in the bubble itself**. You see the Japanese target, the surrounding bubbles (4 before, 2 after, in reading
order; they may be spoken by different characters), and two human references (English and Chinese). Use the
references only to learn what the correct meaning is. There are no machine translations to judge.

Fields for every item:
- `needs_context` (true/false): true only if a competent Japanese-to-English translator who sees **only the
  target bubble** would probably get the meaning wrong, or would have to guess something the English must
  state (who does what to whom, which pronoun: I/you/he/she/they, which sense of a word, how a fragment
  continues). Being merely helpful is not enough. Interjections, names, self-contained lines: false.
- `types` (list, empty when false): any of
  - `referent`: an omitted subject/object/possessor, or the English pronoun, is not settled by the bubble
  - `sense`: an ambiguous word or phrase whose meaning only the context settles
  - `continuation`: a fragment that completes or continues another bubble's sentence
  - `tone`: the speakers' relationship decides the register in a way the meaning depends on
  - `other`
- `in_text` (`"yes"`, `"partly"`, `"no"`; use `"n/a"` when needs_context is false): do the surrounding
  bubbles shown here contain the missing information? `no` means it would come from elsewhere: who is
  speaking, the picture, or earlier pages.
- `note`: at most 15 words, only when needs_context is true.

Write a single JSON object to `{answer}`, with exactly one entry per item id:
{{"<item id>": {{"needs_context": true, "types": ["referent"], "in_text": "no", "note": "..."}}, ...}}
"""


def packet(items, name):
    lines = [GUIDE.format(name=name, answer=f"labels_{name}.json")]
    for it in items:
        prev = [c["ja"] for c in it.prev[-4:]]
        nxt = [c["ja"] for c in it.next[:2]]
        lines += [f"## Item {it.id}", "",
                  f"Before (oldest first): {' / '.join(prev) if prev else '(none)'}",
                  f"**Target (Japanese): {it.ja}**",
                  f"After: {' / '.join(nxt) if nxt else '(none)'}",
                  f"Human English reference: {it.en}",
                  f"Human Chinese reference: {it.zh}", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--second", type=int, default=80, help="random items for a second labeller")
    parser.add_argument("--seed", type=int, default=7150)
    args = parser.parse_args()
    by_id = {it.id: it for it in load_items()}
    ids = final_target_ids()
    items = [by_id[i] for i in ids]
    OUT.mkdir(parents=True, exist_ok=True)
    size = -(-len(items) // args.batches)
    for b in range(args.batches):
        chunk = items[b * size:(b + 1) * size]
        (OUT / f"packet_l1_b{b}.md").write_text(packet(chunk, f"l1_b{b}"), encoding="utf-8")
    rng = random.Random(args.seed)
    second = sorted(rng.sample(items, args.second), key=lambda it: it.id)
    (OUT / "packet_l2.md").write_text(packet(second, "l2"), encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps({"ids": ids, "second": [it.id for it in second]}, indent=1),
                                       encoding="utf-8")
    print(len(items), "items,", args.batches, "batches of", size, "; second labeller", len(second))


if __name__ == "__main__":
    main()
