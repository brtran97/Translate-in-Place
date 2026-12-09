"""Score candidate files with COMET (wmt22-comet-da), caching every (src, mt, ref) triple.

Run with the COMET venv (requirements-comet.txt), e.g.
  .venv-comet/Scripts/python.exe -m scripts.translation.comet_score --systems sugoi jparacrawl

Also scores the "hyps" lists (n-best / samples) when --hyps is given, which the MBR selector needs.
With --mbr SYSTEM..., it also writes pairwise COMET utilities (candidate vs. pseudo-reference) for
reference-free MBR over the pooled candidates of those systems.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RESEARCH = ROOT / "results" / "translation" / "research"
CACHE = RESEARCH / "comet_cache.jsonl"
COMET_MODEL = "Unbabel/wmt22-comet-da"
COMET_REVISION = "2760a223ac957f30acfb18c8aa649b01cf1d75f2"


def key(src, mt, ref):
    return hashlib.sha1(f"{src}\x1f{mt}\x1f{ref}".encode("utf-8")).hexdigest()


def load_cache():
    cache = {}
    if CACHE.exists():
        for line in CACHE.open(encoding="utf-8"):
            row = json.loads(line)
            cache[row["k"]] = row["s"]
    return cache


def score_triples(triples, cache, model_holder):
    todo = [t for t in dict.fromkeys(triples) if key(*t) not in cache]
    if todo:
        if not model_holder:
            from comet import load_from_checkpoint
            from huggingface_hub import hf_hub_download
            ckpt = hf_hub_download(COMET_MODEL, "checkpoints/model.ckpt", revision=COMET_REVISION)
            model_holder.append(load_from_checkpoint(ckpt))
        model = model_holder[0]
        print(f"COMET: scoring {len(todo)} new triples", flush=True)
        out = model.predict([{"src": s, "mt": m, "ref": r} for s, m, r in todo], batch_size=64, gpus=1,
                            progress_bar=False, num_workers=0).scores
        with CACHE.open("a", encoding="utf-8") as f:
            for t, s in zip(todo, out):
                cache[key(*t)] = s
                f.write(json.dumps({"k": key(*t), "s": s}) + "\n")
    return [cache[key(*t)] for t in triples]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", nargs="*", default=[])
    parser.add_argument("--hyps", action="store_true", help="also score every hypothesis in 'hyps'")
    parser.add_argument("--mbr", nargs="*", default=[], help="systems whose candidates form the MBR pool")
    parser.add_argument("--ids", type=Path, help="optional file with one item id per line (restricts MBR)")
    args = parser.parse_args()

    from src.experiments.translation.items import load_items
    from src.experiments.translation.store import read_candidates

    items = {it.id: it for it in load_items()}
    cache, holder = load_cache(), []
    for system in args.systems:
        rows = read_candidates(system)
        triples, owners = [], []
        for item_id, row in rows.items():
            it = items[item_id]
            texts = [h["text"] for h in row.get("hyps", [])] if args.hyps and row.get("hyps") else []
            for text in dict.fromkeys([row["text"]] + texts):
                if text:
                    triples.append((it.ja, text, it.en))
                    owners.append(item_id)
        scores = score_triples(triples, cache, holder)
        top = {}
        for (src, mt, ref), s, owner in zip(triples, scores, owners):
            if mt == rows[owner]["text"]:
                top[owner] = s
        from sacrebleu.metrics import CHRF
        from src.experiments.translation.items import DEV_BOOKS, final_target_ids
        final = set(final_target_ids())
        parts = []
        for split, keep in (("dev", lambda i: i.split("/")[0] in DEV_BOOKS), ("final316", lambda i: i in final)):
            ids = [i for i in rows if keep(i)]
            hyp = [rows[i]["text"] or "" for i in ids]
            chrf = CHRF().corpus_score(hyp, [[items[i].en for i in ids]]).score
            comet = [top.get(i, 0.0) for i in ids]  # empty output scores 0
            parts.append(f"{split}: n={len(ids)} chrF {chrf:.2f} COMET {sum(comet) / max(len(comet), 1):.4f}")
        print(f"{system:22s} " + " | ".join(parts), flush=True)

    if args.mbr:
        restrict = set(Path(args.ids).read_text().split()) if args.ids else None
        pools = {}
        for system in args.mbr:
            for item_id, row in read_candidates(system).items():
                if restrict and item_id not in restrict:
                    continue
                cands = [row["text"]] + [h["text"] for h in row.get("hyps", [])]
                pools.setdefault(item_id, [])
                pools[item_id] += [c for c in cands if c and c not in pools[item_id]]
        triples = []
        for item_id, cands in pools.items():
            src = items[item_id].ja
            for a in cands:
                for b in cands:
                    if a != b:
                        triples.append((src, a, b))
        score_triples(triples, cache, holder)
        print(f"MBR utilities cached for {len(pools)} items, {len(triples)} pairs", flush=True)


if __name__ == "__main__":
    main()
