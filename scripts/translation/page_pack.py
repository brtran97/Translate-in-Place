"""Blind page-level pairwise judging packets (plan: docs/translation_research/page_eval_plan.md).

Every page of the held-out works; each comparison is a pair of systems shown as A/B in random order.
Wave 2 is wave 1 with A/B swapped. Each packet holds a page at most once and mixes the comparisons.

  python -m scripts.translation.page_pack --packets 6
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict

from src.experiments.translation.items import DEV_BOOKS, HELDOUT_BOOKS, load_items
from src.experiments.translation.store import RESEARCH, read_candidates

OUT = RESEARCH / "page_judging"
COMPARISONS = [("hymt3_ctx", "hymt3_plain"), ("hymt3_ctx", "hymt3_shuf"), ("hymt3_ctx", "sugoi")]
EXTRA = {"b": [("hymt3_shuf", "hymt3_plain")],  # follow-up set: placebo vs. no context
         # dev-only search for formats that show the model its own earlier English (generate_context.py)
         "dev": [("hymt3_page", "hymt3_ctx"), ("hymt3_hist", "hymt3_ctx")],
         # held-out confirmation of the page format, with a same-format random-content control
         "ho": [("hymt3_page", "hymt3_ctx"), ("hymt3_page", "hymt3_mix"), ("hymt3_mix", "hymt3_ctx")]}
EXTRA["vis"] = [("hymt3_page_vis", "hymt3_page"), ("hymt3_page_vis", "hymt3_page_vis_shuf")]  # image notes, dev
EXTRA["gv"] = [("hymt3_page_gv", "hymt3_page"), ("hymt3_page_gv", "hymt3_page_g"),  # glossary + picture hints
               ("hymt3_page_g", "hymt3_page")]
EXTRA["gho"] = [("hymt3_page_g", "hymt3_page"), ("hymt3_page_g", "hymt3_page_g_other")]  # glossary, held-out
SET_BOOKS = {"dev": DEV_BOOKS, "vis": DEV_BOOKS, "gv": DEV_BOOKS}  # sets judged on other books than the held-out works

GUIDE = """# Page-level comparison, {name}

Each entry below is one manga page from a Japanese comic, translated into English twice (version A and
version B). Bubbles are listed in reading order; neighbouring bubbles may be spoken by different
characters. For each bubble you see the Japanese, two human references (English, Chinese; use them only to
understand the meaning, they are one acceptable rendering, not the target style), and the two English
versions.

Read each version **as a whole English page**, the way a reader of the translated comic would, and decide
which page reads better. Consider together:
- meaning: does the reader get the right story (who does what to whom, polarity, key content)?
- consistency across bubbles: names, pronouns (he/she/I/you), terms, forms of address;
- flow: sentences split over several bubbles read smoothly; replies match what they answer;
- natural English dialogue and fitting tone / character voice.
Length is not a criterion. Ignore differences that do not matter to a reader. If the pages are equally
good or the differences cancel out, answer tie.

For every entry give:
- `winner`: "A", "B" or "tie"
- `margin`: "clear" or "slight" (use "slight" for tie)
- `cross_bubble`: true if the deciding difference only shows when bubbles are read together
  (consistency, continuity, a pronoun or reply that depends on another bubble); false otherwise or on a tie
- `reason`: at most 20 words

Write one JSON object to `{answer}` with exactly one entry per entry id:
{{"<entry id>": {{"winner": "A", "margin": "clear", "cross_bubble": false, "reason": "..."}}, ...}}
Judge every entry yourself by reading it; do not use scripts or heuristics.
"""


def page_block(entry_id, bubbles, a, b):
    lines = [f"## Entry {entry_id}", ""]
    for n, it in enumerate(bubbles, 1):
        lines += [f"{n}. JA: {it.ja}",
                  f"   ref EN: {it.en} | ref ZH: {it.zh}",
                  f"   A: {a[n - 1]}",
                  f"   B: {b[n - 1]}"]
    return "\n".join(lines + [""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7150)
    parser.add_argument("--set", default="", help="follow-up set name from EXTRA (files get this prefix)")
    args = parser.parse_args()
    comparisons = EXTRA[args.set] if args.set else COMPARISONS
    tag = f"{args.set}_" if args.set else ""
    rng = random.Random(args.seed + (1 if args.set else 0))
    pages = defaultdict(list)
    for it in load_items(SET_BOOKS.get(args.set, HELDOUT_BOOKS)):
        pages[(it.book, it.page)].append(it)
    systems = sorted({s for c in comparisons for s in c})
    cands = {s: read_candidates(s) for s in systems}

    def texts(s, bubbles):
        return [((cands[s].get(it.id) or {}).get("text") or "").strip() or "(empty)" for it in bubbles]

    keys = sorted(pages)
    manifest = {"comparisons": comparisons, "entries": {}, "auto_ties": []}
    waves = {1: defaultdict(list), 2: defaultdict(list)}
    for k, key in enumerate(keys):
        bubbles = pages[key]
        for c, (x, y) in enumerate(comparisons):
            tx, ty = texts(x, bubbles), texts(y, bubbles)
            page_id = f"{key[0]}/{key[1]}"
            if tx == ty:
                manifest["auto_ties"].append({"page": page_id, "comparison": f"{x} vs {y}"})
                continue
            x_is_a = rng.random() < 0.5
            packet = (k + 2 * c) % args.packets  # a page's three comparisons land in different packets
            for wave in (1, 2):
                a_sys = x if (x_is_a == (wave == 1)) else y
                b_sys = y if a_sys == x else x
                eid = f"P{rng.randrange(16 ** 6):06x}"
                manifest["entries"][eid] = {"page": page_id, "comparison": f"{x} vs {y}", "wave": wave,
                                            "A": a_sys, "B": b_sys, "packet": packet}
                waves[wave][packet].append(page_block(eid, bubbles, texts(a_sys, bubbles), texts(b_sys, bubbles)))
    OUT.mkdir(parents=True, exist_ok=True)
    for wave, packets in waves.items():
        for p, blocks in packets.items():
            rng.shuffle(blocks)
            name = f"{tag}w{wave}_p{p}"
            (OUT / f"packet_{name}.md").write_text(GUIDE.format(name=name, answer=f"judg_{name}.json")
                                                   + "\n" + "\n".join(blocks), encoding="utf-8")
    (OUT / f"manifest{'_' + args.set if args.set else ''}.json").write_text(json.dumps(manifest, indent=1),
                                                                             encoding="utf-8")
    per = {f"{tag}w{w}_p{p}": len(b) for w, ps in waves.items() for p, b in sorted(ps.items())}
    print(len(keys), "pages;", len(manifest["entries"]) // 2, "pairs judged;", len(manifest["auto_ties"]),
          "auto ties;", per)


if __name__ == "__main__":
    main()
