"""Tally page-level pairwise judgments (plan: docs/translation_research/page_eval_plan.md).

Combines the two A/B orders per pair: a win in one order and a tie or a win in the other counts as a win;
opposite wins count as a tie. Reports wins/losses/ties, exact sign test, cross-bubble share, wave agreement.

  python -m scripts.translation.page_tally --json page_eval.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

from scripts.translation.analyze_pool import sign_test
from src.experiments.translation.store import RESEARCH

DIR = RESEARCH / "page_judging"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", help="aggregate table file under results/translation/research/tables/")
    parser.add_argument("--set", default="", help="follow-up set name (page_pack --set)")
    args = parser.parse_args()
    tag = f"{args.set}_" if args.set else ""
    manifest = json.loads((DIR / f"manifest{'_' + args.set if args.set else ''}.json").read_text(encoding="utf-8"))
    judg = {}
    for path in sorted(DIR.glob(f"judg_{tag}w*_p*.json")):
        judg.update(json.loads(path.read_text(encoding="utf-8")))
    missing = [e for e in manifest["entries"] if e not in judg]
    if missing:
        raise SystemExit(f"{len(missing)} entries not judged yet (e.g. {missing[:3]})")

    # verdict per (comparison, page, wave) from the first-listed system's point of view
    per = defaultdict(dict)
    meta = defaultdict(dict)
    position = Counter()
    for eid, e in manifest["entries"].items():
        j = judg[eid]
        x = e["comparison"].split(" vs ")[0]
        w = j.get("winner", "tie")
        position[w] += 1
        if w == "tie":
            v = 0
        else:
            v = 1 if e[w] == x else -1
        per[(e["comparison"], e["page"])][e["wave"]] = v
        meta[(e["comparison"], e["page"])][e["wave"]] = j

    rows = []
    for comp in [f"{x} vs {y}" for x, y in manifest["comparisons"]]:
        auto = sum(t["comparison"] == comp for t in manifest["auto_ties"])
        wins = losses = ties = agree = clear_wins = clear_losses = 0
        cross_dec = decisive = 0
        n_pairs = 0
        for (c, page), v in per.items():
            if c != comp:
                continue
            n_pairs += 1
            a, b = v.get(1, 0), v.get(2, 0)
            agree += a == b
            final = 0 if a * b < 0 else (a or b)
            if final:
                decisive += 1
                js = [meta[(c, page)][w] for w in (1, 2) if v.get(w) == final]
                cross_dec += any(j.get("cross_bubble") for j in js)
                clear = all(j.get("margin") == "clear" for j in js)
            if final > 0:
                wins += 1
                clear_wins += clear
            elif final < 0:
                losses += 1
                clear_losses += clear
            else:
                ties += 1
        rows.append({"comparison": comp, "pages": n_pairs + auto, "judged": n_pairs, "auto_ties": auto,
                     "wins_first": wins, "losses_first": losses, "ties": ties + auto,
                     "clear_wins_first": clear_wins, "clear_losses_first": clear_losses,
                     "p_sign": round(sign_test(wins, losses), 4),
                     "wave_agreement": round(agree / n_pairs, 3) if n_pairs else None,
                     "cross_bubble_share_of_decisive": round(cross_dec / decisive, 3) if decisive else None})
    for r in rows:
        print(f"{r['comparison']:28s} pages {r['pages']:3d}  first wins {r['wins_first']:3d} "
              f"(clear {r['clear_wins_first']})  losses {r['losses_first']:3d} (clear {r['clear_losses_first']})  "
              f"ties {r['ties']:3d}  p={r['p_sign']:.4f}  wave agreement {r['wave_agreement']}  "
              f"cross-bubble share {r['cross_bubble_share_of_decisive']}")
    print("raw label counts (position check):", dict(position))
    if args.json:
        out = {"plan": "docs/translation_research/page_eval_plan.md", "rows": rows, "label_counts": dict(position)}
        (RESEARCH / "tables" / args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
