"""Error-tag breakdown of major/invalid grades per system, and the items where two systems disagree.

  python -m scripts.translation.error_tags --set dev150 --systems sugoi hymt3_ctx --show sugoi hymt3_ctx
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from src.experiments.translation.items import load_items
from src.experiments.translation.store import RESEARCH, read_candidates

ACCEPT = {"good", "minor"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", required=True)
    parser.add_argument("--judge", default="j1")
    parser.add_argument("--systems", nargs="+", required=True)
    parser.add_argument("--show", nargs=2, help="print items where A is acceptable and B is not, and vice versa")
    args = parser.parse_args()
    grades = json.loads((RESEARCH / "judging" / args.set / f"grades_{args.judge}.json").read_text(encoding="utf-8"))
    items = {it.id: it for it in load_items()}
    cands = {s: read_candidates(s) for s in args.systems}
    for s in args.systems:
        tags = Counter()
        for i, g in grades.items():
            info = g.get((cands[s][i]["text"] or "").strip(), {})
            if info.get("grade") in ("major", "invalid"):
                for t in info.get("tags", ["invalid"]):
                    tags[t] += 1
        print(f"{s:14s} major/invalid tags: {dict(tags.most_common())}")
    if args.show:
        a, b = args.show
        for x, y in ((a, b), (b, a)):
            print(f"\n=== {x} acceptable, {y} not ===")
            for i, g in sorted(grades.items()):
                tx, ty = (cands[x][i]["text"] or "").strip(), (cands[y][i]["text"] or "").strip()
                gx, gy = g.get(tx, {}), g.get(ty, {})
                if gx.get("grade") in ACCEPT and gy.get("grade") not in ACCEPT:
                    it = items[i]
                    print(f"- {i} | prev: {' / '.join(c['ja'] for c in it.prev[-2:])}")
                    print(f"  JA {it.ja} | REF {' '.join(it.en.split())}")
                    print(f"  {x}: {tx}  [{gx.get('grade')}]")
                    print(f"  {y}: {ty}  [{gy.get('grade')} {gy.get('tags')} {gy.get('note', '')}]")


if __name__ == "__main__":
    main()
