"""Context effect on subsets of the held-out targets (plan: docs/translation_research/context_subsets_plan.md).

Uses existing candidates and blind j1 grades only (judging/final316 + final316b) and the blind context-need
labels from context_pack.py (results/translation/research/context_labels/labels_*.json).

  python -m scripts.translation.context_subsets --json context_subsets.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter

from scripts.translation.analyze_pool import sign_test
from src.experiments.translation.items import final_target_ids, load_items
from src.experiments.translation.store import RESEARCH, read_candidates

ACCEPT = {"good", "minor"}
SYSTEMS = ["sugoi", "hymt3_plain", "hymt3_ctx", "hymt3_shuf", "qwen3_ctx",
           "sugoift_noctx", "sugoift_ctx2", "sugoift_ctx2_shuf"]
PAIRS = [("hymt3_ctx", "hymt3_shuf"), ("hymt3_ctx", "hymt3_plain"), ("hymt3_shuf", "hymt3_plain"),
         ("sugoift_ctx2", "sugoift_ctx2_shuf"), ("sugoift_ctx2", "sugoift_noctx"), ("hymt3_ctx", "sugoi")]
PRONOUN = re.compile(r"\b(he|she|him|her|his|hers|himself|herself|they|them|their|themselves)\b", re.I)
LABELS = RESEARCH / "context_labels"


def load_grades():
    grades = {}
    for name in ("final316", "final316b"):
        path = RESEARCH / "judging" / name / "grades_j1.json"
        for item_id, by_string in json.loads(path.read_text(encoding="utf-8")).items():
            grades.setdefault(item_id, {}).update(by_string)
    return grades


def load_labels(prefix):
    out = {}
    for path in sorted(LABELS.glob(f"labels_{prefix}*.json")):
        out.update(json.loads(path.read_text(encoding="utf-8")))
    return out


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    cats = {x for p in pairs for x in p}
    pe = sum((sum(a == c for a, _ in pairs) / n) * (sum(b == c for _, b in pairs) / n) for c in cats)
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", help="aggregate table file under results/translation/research/tables/")
    args = parser.parse_args()
    ids = final_target_ids()
    items = {it.id: it for it in load_items()}
    grades = load_grades()
    cands = {s: read_candidates(s) for s in SYSTEMS}
    l1, l2 = load_labels("l1_"), load_labels("l2")
    missing = [i for i in ids if i not in l1]
    if missing:
        raise SystemExit(f"{len(missing)} targets have no l1 label, e.g. {missing[:3]}")

    def info(s, i):
        text = ((cands[s].get(i) or {}).get("text") or "").strip()
        return grades.get(i, {}).get(text) or {"grade": "ungraded", "tags": []}

    ok = {s: {i: info(s, i)["grade"] in ACCEPT for i in ids} for s in SYSTEMS}
    ref_err = {s: {i: info(s, i)["grade"] not in ACCEPT and "referent" in info(s, i).get("tags", [])
                   for i in ids} for s in SYSTEMS}
    any_ref = {i: any("referent" in g.get("tags", []) for g in grades.get(i, {}).values()) for i in ids}

    need = {i for i in ids if l1[i].get("needs_context")}
    subsets = {
        "all": set(ids),
        "label_needs_context": need,
        "label_in_text": {i for i in need if l1[i].get("in_text") in ("yes", "partly")},
        "label_not_in_text": {i for i in need if l1[i].get("in_text") == "no"},
        "label_no_need": set(ids) - need,
        "label_type_referent": {i for i in need if "referent" in l1[i].get("types", [])},
        "label_type_sense": {i for i in need if "sense" in l1[i].get("types", [])},
        "label_type_continuation": {i for i in need if "continuation" in l1[i].get("types", [])},
        "pronoun_in_reference": {i for i in ids if PRONOUN.search(items[i].en or "")},
        "referent_error_any_system": {i for i in ids if any_ref[i]},
    }

    rows = []
    for name, sub in subsets.items():
        sub = sorted(sub)
        n = len(sub)
        row = {"subset": name, "n": n,
               "acceptable_pct": {s: round(100 * sum(ok[s][i] for i in sub) / n, 1) if n else None for s in SYSTEMS},
               "referent_errors": {s: sum(ref_err[s][i] for i in sub) for s in SYSTEMS}, "pairs": {}}
        for a, b in PAIRS:
            fx = sum(ok[a][i] and not ok[b][i] for i in sub)
            br = sum(ok[b][i] and not ok[a][i] for i in sub)
            row["pairs"][f"{a} vs {b}"] = {"fixes": fx, "breaks": br, "p_sign": round(sign_test(fx, br), 4)}
        rows.append(row)

    show = ["sugoi", "hymt3_plain", "hymt3_shuf", "hymt3_ctx", "sugoift_noctx", "sugoift_ctx2_shuf", "sugoift_ctx2"]
    short = {"sugoi": "sugoi", "hymt3_plain": "H.plain", "hymt3_shuf": "H.shuf", "hymt3_ctx": "H.ctx",
             "sugoift_noctx": "S.none", "sugoift_ctx2_shuf": "S.shuf", "sugoift_ctx2": "S.ctx"}
    print("acceptable %   " + "".join(f"{short[s]:>9s}" for s in show))
    for r in rows:
        print(f"{r['subset']:27s} n={r['n']:3d} " + "".join(
            f"{r['acceptable_pct'][s]:9.1f}" if r["n"] else "      -  " for s in show))
    print("\nreferent errors (major/invalid with referent tag)")
    for r in rows:
        print(f"{r['subset']:27s} n={r['n']:3d} " + "".join(f"{r['referent_errors'][s]:9d}" for s in show))
    print("\npaired fixes/breaks (p)")
    for r in rows:
        print(f"{r['subset']:27s} " + "  ".join(
            f"{k.replace('hymt3_', 'H.').replace('sugoift_', 'S.')}: {v['fixes']}/{v['breaks']} ({v['p_sign']:.2f})"
            for k, v in r["pairs"].items()))

    types = Counter(t for i in need for t in l1[i].get("types", []))
    in_text = Counter(l1[i].get("in_text") for i in need)
    print(f"\nl1: needs_context {len(need)}/{len(ids)}; types {dict(types)}; in_text {dict(in_text)}")
    agree = {}
    both = [i for i in l2 if i in l1]
    if both:
        po, k = kappa([(bool(l1[i].get("needs_context")), bool(l2[i].get("needs_context"))) for i in both])
        bt = [i for i in both if l1[i].get("needs_context") and l2[i].get("needs_context")]
        agree = {"n": len(both), "needs_context_agreement": round(po, 3), "kappa": round(k, 3),
                 "l2_needs_context": sum(bool(l2[i].get("needs_context")) for i in both),
                 "l1_needs_context": sum(bool(l1[i].get("needs_context")) for i in both),
                 "both_true": len(bt),
                 "in_text_agreement_when_both_true":
                     round(sum((l1[i].get("in_text") == "no") == (l2[i].get("in_text") == "no") for i in bt) / len(bt), 3)
                     if bt else None}
        print("labeller agreement:", agree)
    if args.json:
        out = {"plan": "docs/translation_research/context_subsets_plan.md", "judge": "j1", "rows": rows,
               "label_summary": {"needs_context": len(need), "types": dict(types), "in_text": dict(in_text)},
               "labeller_agreement": agree}
        (RESEARCH / "tables" / args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
