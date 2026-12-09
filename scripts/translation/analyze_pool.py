"""Score systems and selection methods against pooled blind grades (see judge_pack.py).

Every method maps an item to one candidate string; its grade is looked up in the pooled grades.
Reports good / minor / major / invalid counts, acceptable rate (good+minor), and fixes/breaks against
the Sugoi baseline with an exact sign test and a page-clustered bootstrap CI on the acceptable rate gap.

  python -m scripts.translation.analyze_pool --set dev150 --judge j1
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter

from src.experiments.translation.store import RESEARCH, read_candidates
from scripts.translation import selectors
from scripts.translation.length_fit import best_size

ACCEPT = {"good", "minor"}


def sign_test(fixes, breaks):
    n = fixes + breaks
    if n == 0:
        return 1.0
    k = min(fixes, breaks)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def bootstrap_gap(ids, a, b, draws=2000, seed=0):
    """Page-clustered bootstrap of acceptable(a) - acceptable(b)."""
    pages = {}
    for i in ids:
        pages.setdefault(i.rsplit("/", 1)[0], []).append(i)
    keys = list(pages)
    rng = random.Random(seed)
    gaps = []
    for _ in range(draws):
        sample = [i for _ in keys for i in pages[rng.choice(keys)]]
        gaps.append(sum(a[i] - b[i] for i in sample) / len(sample))
    gaps.sort()
    return gaps[int(0.025 * draws)], gaps[int(0.975 * draws)]


def load(set_name, judges):
    """Several sets (judging waves over the same items) are merged string by string."""
    systems, per_judge = [], [{} for _ in judges]
    for name in set_name:
        out = RESEARCH / "judging" / name
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        systems += [s for s in manifest["systems"] if s not in systems]
        for k, j in enumerate(judges):
            path = out / f"grades_{j}.json"
            if path.exists():
                for item_id, by_string in json.loads(path.read_text(encoding="utf-8")).items():
                    per_judge[k].setdefault(item_id, {}).update(by_string)
    return {"systems": systems}, per_judge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", nargs="+", required=True)
    parser.add_argument("--judge", nargs="+", default=["j1"])
    parser.add_argument("--methods", nargs="*", help="restrict to these method names")
    parser.add_argument("--json", help="write the table to this file under results/translation/research/")
    parser.add_argument("--base", default="sugoi", help="method the fixes/breaks and CI are paired against")
    args = parser.parse_args()
    manifest, per_judge = load(args.set, args.judge)
    grades = per_judge[0]
    ids = sorted(grades)
    pooled = manifest["systems"]
    cands = {s: read_candidates(s) for s in pooled}
    methods = selectors.methods(args.set[0], ids, cands, grades)
    if args.methods:
        methods = {k: v for k, v in methods.items() if k in args.methods or k in ("sugoi", args.base)}

    def grade_of(i, text):
        g = grades[i].get((text or "").strip())
        return g["grade"] if g else None

    base = {i: grade_of(i, methods[args.base].get(i)) in ACCEPT for i in ids}
    rows = []
    for name, pick in methods.items():
        counts, ok, missing = Counter(), {}, 0
        for i in ids:
            g = grade_of(i, pick.get(i))
            if g is None:
                missing += 1
                g = "ungraded"
            counts[g] += 1
            ok[i] = g in ACCEPT
        fixes = sum(ok[i] and not base[i] for i in ids)
        breaks = sum(base[i] and not ok[i] for i in ids)
        lo, hi = bootstrap_gap(ids, ok, base) if name != args.base else (0.0, 0.0)
        small = sum(best_size(pick.get(i) or "", selectors.items()[i].box) < 12 for i in ids) / len(ids)
        rows.append({"method": name, "n": len(ids), "small_font_pct": round(100 * small, 1),
                     **{k: counts[k] for k in ("good", "minor", "major", "invalid")},
                     "ungraded": missing, "acceptable": sum(ok.values()), "fixes": fixes, "breaks": breaks,
                     "p_sign": round(sign_test(fixes, breaks), 4), "gap_ci95": [round(lo, 3), round(hi, 3)]})
    print(f"{'method':34s} {'good':>5s} {'minor':>5s} {'major':>5s} {'inv':>4s} {'acc':>4s} "
          f"{'acc%':>6s} {'fix':>4s} {'brk':>4s} {'p':>7s} {'<12px':>6s}  gap CI95")
    for r in rows:
        print(f"{r['method']:34s} {r['good']:5d} {r['minor']:5d} {r['major']:5d} {r['invalid']:4d} "
              f"{r['acceptable']:4d} {100 * r['acceptable'] / r['n']:6.1f} {r['fixes']:4d} {r['breaks']:4d} "
              f"{r['p_sign']:7.4f} {r['small_font_pct']:5.1f}%  {r['gap_ci95']}"
              + (f"  (ungraded {r['ungraded']})" if r["ungraded"] else ""))
    if len(per_judge) > 1:
        a, b = per_judge[0], per_judge[1]
        pairs = [(a[i][s]["grade"], b[i][s]["grade"]) for i in a if i in b for s in a[i] if s in b[i]]
        agree = sum(x == y for x, y in pairs) / len(pairs)
        bx = [(x in ACCEPT, y in ACCEPT) for x, y in pairs]
        po = sum(x == y for x, y in bx) / len(bx)
        pa = sum(x for x, _ in bx) / len(bx)
        pb = sum(y for _, y in bx) / len(bx)
        pe = pa * pb + (1 - pa) * (1 - pb)
        print(f"\njudge agreement over {len(pairs)} strings: 4-way {agree:.3f}; acceptable vs not "
              f"{po:.3f}, Cohen kappa {(po - pe) / (1 - pe):.3f}")
    if args.json:
        path = RESEARCH / "tables" / args.json
        path.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
