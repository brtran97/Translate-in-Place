"""Build blinded judging packets over a pool of candidate systems, and merge the judges' grades back.

Pool-based evaluation: for each item, every distinct candidate string from the pooled systems is shown
once, shuffled, with no system names. Judges grade each string. Any method that picks one of the pooled
strings (a system, a selector, a fallback rule) can then be scored by lookup without new judging.

  pack:   python -m scripts.translation.judge_pack pack --set dev150 --systems sugoi ... --batch-size 25
  merge:  python -m scripts.translation.judge_pack merge --set dev150
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from src.experiments.translation.items import dev_sample, final_target_ids, load_items
from src.experiments.translation.store import RESEARCH, read_candidates

JUDGING = RESEARCH / "judging"

RUBRIC = """\
You are grading English translations of Japanese manga speech bubbles. For each item you get the target
bubble in Japanese, nearby bubbles for context, a human English reference, a human Chinese reference,
and several candidate translations labelled A, B, C, ... Candidates come from different systems in random
order. Grade every candidate independently.

Grades:
- "good": the meaning of the target bubble is fully preserved (who does what to whom, polarity, modality,
  key content) and it reads naturally enough to put in the bubble.
- "minor": the core meaning is right, but there is a small problem: awkward or unnatural English, a nuance
  or tone/register slightly off, a small loss that a reader would barely notice, a slightly wrong name
  romanization.
- "major": the meaning a reader would take away is wrong or seriously incomplete: wrong subject/object/
  speaker (e.g. "I" vs "you"), wrong sense of a word or idiom, flipped polarity or modality (want vs must),
  key content omitted, content added that is not in the target bubble (including text that belongs to a
  neighbouring bubble), or a hallucination.
- "invalid": not English, empty, garbage, or translates a different bubble.

Rules:
- The references are one acceptable rendering, not the only one. Do not penalize valid paraphrases,
  different but correct pronoun/word choices, or capitalization/punctuation style. The references
  themselves can be loose or wrong; trust the Japanese.
- Use the context bubbles only to decide what the target bubble means (omitted subjects, who is
  addressed, what "it" refers to). Bubbles can be split mid-sentence; a fragment that matches its
  Japanese fragment is fine.
- Judge only meaning and usability for this bubble; length is not a criterion unless content is added
  or dropped.
- For "minor" and "major", give one or more error tags from: referent, sense, omission, addition,
  polarity, tone, fluency, name, other. Add a short note (under 15 words) for "major".
"""

OUTPUT_SPEC = """\
Write your grades as a JSON file at {out_path} with exactly this structure (one entry per item, every
candidate label graded):
{{"batch": "{batch}", "grades": {{"<item key>": {{"A": {{"grade": "good"}},
  "B": {{"grade": "major", "tags": ["referent"], "note": "says I instead of you"}}, ...}}, ...}}}}
"""


def item_key(set_name, item_id):
    return "Q" + hashlib.sha1(f"{set_name}:{item_id}".encode()).hexdigest()[:6]


def pool_for(item_id, cand_by_system, systems, include_hyps):
    strings = {}
    for system in systems:
        row = cand_by_system[system].get(item_id)
        if not row:
            continue
        texts = [row.get("text") or ""]
        if include_hyps and row.get("hyps"):
            texts += [h["text"] for h in row["hyps"]]
        for t in texts:
            t = (t or "").strip()
            strings.setdefault(t, set()).add(system)
    return strings


def pack(args):
    if args.set.startswith("dev"):
        items = dev_sample(args.n)
    elif args.set.startswith("final"):
        wanted = set(final_target_ids())
        items = [it for it in load_items() if it.id in wanted]
    else:
        raise ValueError(args.set)
    cands = {s: read_candidates(s) for s in args.systems}
    known = {}  # strings already graded in earlier waves (--prior), skipped here
    for prior in args.prior or []:
        path = JUDGING / prior / f"grades_{args.judge}.json"
        for item_id, by_string in json.loads(path.read_text(encoding="utf-8")).items():
            known.setdefault(item_id, set()).update(by_string)
    rng = random.Random(f"{args.set}-shuffle")
    rng.shuffle(items)
    out_dir = JUDGING / args.set
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"set": args.set, "systems": args.systems, "hyps": args.hyps, "items": {}}
    if known:
        items = [it for it in items
                 if set(pool_for(it.id, cands, args.systems, args.hyps)) - known.get(it.id, set())]
    batches = [items[i:i + args.batch_size] for i in range(0, len(items), args.batch_size)]
    for b, batch in enumerate(batches):
        name = f"batch{b:02d}"
        lines = [f"# Judging packet {name}", ""]
        for it in batch:
            key = item_key(args.set, it.id)
            pool = pool_for(it.id, cands, args.systems, args.hyps)
            strings = [s for s in pool if s not in known.get(it.id, set())]
            rng.shuffle(strings)
            labels = {}
            lines += [f"## Item {key}", ""]
            before = [c["ja"] for c in it.prev[-4:]]
            after = [c["ja"] for c in it.next[:2]]
            lines.append("Context before (oldest first): " + (" / ".join(before) if before else "(none)"))
            lines.append(f"**Target (Japanese): {it.ja}**")
            lines.append("Context after: " + (" / ".join(after) if after else "(none)"))
            lines.append("Human English reference: " + " ".join(it.en.split()))
            lines.append("Human Chinese reference: " + " ".join(it.zh.split()))
            lines.append("Candidates:")
            for j, s in enumerate(strings):
                label = chr(ord("A") + j)
                labels[label] = s
                lines.append(f"- {label}: {s if s else '(empty)'}")
            lines.append("")
            manifest["items"][key] = {"id": it.id, "batch": name, "labels": labels,
                                      "systems_by_label": {l: sorted(pool[s]) for l, s in labels.items()}}
        (out_dir / f"{name}.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "RUBRIC.md").write_text(RUBRIC, encoding="utf-8")
    n_strings = sum(len(v["labels"]) for v in manifest["items"].values())
    print(f"{len(items)} items, {len(batches)} batches, {n_strings} strings to grade -> {out_dir}")


def merge(args):
    out_dir = JUDGING / args.set
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    grades = {}  # item id -> string -> {"grade", "tags", "note"}
    missing = []
    for path in sorted(out_dir.glob(f"grades_{args.judge}_batch*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for key, by_label in data["grades"].items():
            info = manifest["items"][key]
            for label, g in by_label.items():
                if label in info["labels"]:
                    grades.setdefault(info["id"], {})[info["labels"][label]] = g
    for key, info in manifest["items"].items():
        for label, s in info["labels"].items():
            if s not in grades.get(info["id"], {}):
                missing.append((key, label))
    path = out_dir / f"grades_{args.judge}.json"
    path.write_text(json.dumps(grades, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"merged {sum(len(v) for v in grades.values())} grades for {len(grades)} items -> {path}; "
          f"missing {len(missing)}: {missing[:10]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--set", required=True)
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--systems", nargs="+", required=True)
    p.add_argument("--hyps", action="store_true", help="include n-best/sample hypotheses in the pool")
    p.add_argument("--batch-size", type=int, default=25)
    p.add_argument("--prior", nargs="*", help="earlier sets whose graded strings are not shown again")
    p.add_argument("--judge", default="j1", help="judge whose prior grades are reused")
    m = sub.add_parser("merge")
    m.add_argument("--set", required=True)
    m.add_argument("--judge", default="j1")
    args = parser.parse_args()
    pack(args) if args.cmd == "pack" else merge(args)


if __name__ == "__main__":
    main()
