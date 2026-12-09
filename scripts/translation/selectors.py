"""Selection methods over candidate pools. Each method maps item id -> chosen English string.

* system outputs:    the top output of every pooled system
* oracle_<pool>:     best graded string in a sub-pool (a ceiling, uses the grades)
* mbr_<pool>:        minimum Bayes risk with COMET utility; each system's output is one pseudo-reference
* llm_select_<name>: choices made by an LLM selector (results/translation/research/selections/<name>.json)
"""

from __future__ import annotations

import hashlib
import json

from src.experiments.translation.items import load_items
from src.experiments.translation.store import RESEARCH

RANK = {"good": 3, "minor": 2, "major": 1, "invalid": 0}
CACHE = RESEARCH / "comet_cache.jsonl"
_cache = None
_items = None

POOLS = {
    "sugoi+hymt3ctx": ["sugoi", "hymt3_ctx"],
    "sugoi+hymt3": ["sugoi", "hymt3_plain", "hymt3_ctx"],
    "nmt": ["sugoi", "jparacrawl"],
    "sugoi_nbest": ["sugoi_nbest*"],
    "llm": ["hymt3_plain", "hymt3_ctx", "qwen3_ctx"],
    "all_ctx": ["sugoi", "hymt3_ctx", "qwen3_ctx"],
    "all": ["sugoi", "jparacrawl", "hymt3_plain", "hymt3_ctx", "qwen3_ctx"],
}


def comet_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if CACHE.exists():
            for line in CACHE.open(encoding="utf-8"):
                row = json.loads(line)
                _cache[row["k"]] = row["s"]
    return _cache


def items():
    global _items
    if _items is None:
        _items = {it.id: it for it in load_items()}
    return _items


def utility(src, mt, ref):
    k = hashlib.sha1(f"{src}\x1f{mt}\x1f{ref}".encode("utf-8")).hexdigest()
    return comet_cache().get(k)


def pool_strings(i, systems, cands):
    """Candidate strings (deduplicated) and pseudo-references (one per system output, with repeats)."""
    strings, refs = [], []
    for s in systems:
        if s.endswith("*"):
            row = cands.get(s[:-1], {}).get(i)
            texts = [h["text"] for h in row.get("hyps", [])] if row else []
        else:
            row = cands.get(s, {}).get(i)
            texts = [row["text"]] if row else []
        for t in texts:
            t = (t or "").strip()
            if t:
                refs.append(t)
                if t not in strings:
                    strings.append(t)
    return strings, refs


def mbr_pick(i, systems, cands):
    strings, _ = pool_strings(i, systems, cands)
    return mbr_pick_among(i, systems, cands, strings)


def mbr_pick_among(i, systems, cands, strings):
    """MBR choice restricted to `strings`, with every pooled system output as a pseudo-reference."""
    _, refs = pool_strings(i, systems, cands)
    if not strings:
        return None
    if len(strings) == 1:
        return strings[0]
    src = items()[i].ja
    best, best_u = None, None  # None when COMET utilities are missing: the method is then skipped
    for c in strings:
        us = [utility(src, c, r) for r in refs if r != c]
        us = [u for u in us if u is not None]
        if not us:
            continue
        # a string produced by several systems also counts its agreement with itself (utility 1)
        agree = sum(1 for r in refs if r == c) - 1
        u = (sum(us) + agree) / (len(us) + agree)
        if best_u is None or u > best_u:
            best, best_u = c, u
    return best


def methods(set_name, ids, cands, grades):
    out = {}
    for s, rows in cands.items():
        out[s] = {i: (rows[i]["text"] if i in rows else None) for i in ids}
    for name, systems in POOLS.items():
        if not all(x.rstrip("*") in cands for x in systems):
            continue
        oracle, mbr = {}, {}
        for i in ids:
            strings, _ = pool_strings(i, systems, cands)
            graded = [(RANK.get(grades[i].get(t, {}).get("grade"), -1), t) for t in strings]
            # ties keep pool order, so the first listed system wins
            oracle[i] = max(graded, key=lambda x: x[0])[1] if graded else None
            mbr[i] = mbr_pick(i, systems, cands)
        out[f"oracle_{name}"] = oracle
        if all(m is not None for m in mbr.values()):
            out[f"mbr_{name}"] = mbr
    # fit-aware rules (layout proxy from length_fit.py): prefer candidates that fit at >= SMALL px
    from scripts.translation.length_fit import best_size
    SMALL = 12
    if "hymt3_ctx" in cands:
        fb = {}
        for i in ids:
            h, s = cands["hymt3_ctx"][i]["text"] or "", cands["sugoi"][i]["text"] or ""
            box = items()[i].box
            fb[i] = s if (best_size(h, box) < SMALL <= best_size(s, box)) else h
        out["fit_hymt3ctx_else_sugoi"] = fb
    if all(s in cands for s in POOLS["all_ctx"]):
        fm = {}
        for i in ids:
            strings, _ = pool_strings(i, POOLS["all_ctx"], cands)
            box = items()[i].box
            fitting = [t for t in strings if best_size(t, box) >= SMALL]
            if fitting and len(fitting) < len(strings):
                pick = mbr_pick_among(i, POOLS["all_ctx"], cands, fitting)
            else:
                pick = mbr_pick(i, POOLS["all_ctx"], cands)
            fm[i] = pick
        if all(v is not None for v in fm.values()):
            out["fit_mbr_all_ctx"] = fm
    sel_dir = RESEARCH / "selections"
    if sel_dir.exists():
        for path in sorted(sel_dir.glob("*.json")):
            picks = json.loads(path.read_text(encoding="utf-8"))
            if all(i in picks for i in ids):
                out[f"llm_select_{path.stem}"] = {i: picks[i] for i in ids}
    return out
