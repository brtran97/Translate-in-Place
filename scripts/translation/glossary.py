"""Chapter glossary for whole-page translation (plan: docs/translation_research/image_context_plan.md, part 2).

One request per book to a local instruction model (Qwen3-VL-8B behind llama-server, text only). It reads
every bubble of the chapter in reading order as "Japanese => draft English" (draft = hymt3_page) and lists
the characters' names and the recurring terms, each with the one English form to use everywhere, plus
gender and relationship where the text makes them clear. The point is consistency across pages, which a
page-at-a-time translator cannot see. Written to results/translation/research/glossary/<book>.json
(git-ignored).

Only text is sent, to a local server. Start it first, e.g. (one slot, long context):
  llama-server -m models/gguf/qwen3-vl/Qwen3VL-8B-Instruct-Q4_K_M.gguf \
      --mmproj models/gguf/qwen3-vl/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf --port 8092 -ngl 99 -np 1 -c 32768

  python -m scripts.translation.glossary --books balloon_dream
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from scripts.translation.scene_notes import parse_json
from src.data.openmantra import load_openmantra
from src.experiments.translation.items import DATASET, DEV_BOOKS
from src.experiments.translation.llm import chat
from src.experiments.translation.prompts import one_line
from src.experiments.translation.store import RESEARCH, read_candidates
from src.pipeline.translate import needs_translation

OUT = RESEARCH / "glossary"

PROMPT = """Below is a whole chapter of a Japanese manga, bubble by bubble in reading order, as
"Japanese => draft English". Page breaks are marked with "--- page N ---". The draft was made one page at a
time, so the same name or term may be spelled differently on different pages.

{lines}

Make a glossary for the translator of this chapter:
- "names": every named character (also nicknames and titles used as names, e.g. a name + 先輩), each with the
  one English spelling to use every time. If the Japanese gives the reading of a name in kana (often in
  parentheses right after it), romanize that reading. Otherwise prefer the spelling the draft uses most,
  unless it is clearly a wrong reading. Leave out the author's credit and words that only look like names.
  "who" is a few words on who they are and how they relate to others, only from
  what the text says. "gender" is "male" or "female" only if the text makes it clear (a word like 姉, 兄, 彼女,
  a gendered title or self-reference), otherwise "unknown".
- "terms": recurring special words of this story (places, groups, invented things, ranks, techniques) whose
  English should stay the same, each with the English to use.
Leave out ordinary words (death, ghost, school) and terms that appear only once. At most {max_entries} entries in all. Answer with one JSON object and nothing else:
{{"names": [{{"ja": "...", "en": "...", "who": "...", "gender": "male|female|unknown"}}],
  "terms": [{{"ja": "...", "en": "..."}}]}}"""


def chapter_lines(book_pages, draft: dict) -> tuple[str, int]:
    lines, n = [], 0
    for page in book_pages:
        page_id = Path(page.image_path).stem
        rows = []
        for i, b in enumerate(page.bubbles):
            if not b.text_ja.strip() or not needs_translation(b.text_ja):
                continue
            en = (draft.get(f"{page.book}/{page_id}/{i + 1:02d}") or {}).get("text") or ""
            rows.append(f"{one_line(b.text_ja)} => {one_line(en)}")
        if rows:
            lines.append(f"--- page {page_id} ---")
            lines += rows
            n += len(rows)
    return "\n".join(lines), n


def clean(parsed: dict | None) -> dict:
    out = {"names": [], "terms": []}
    for key, fields in (("names", ("ja", "en", "who", "gender")), ("terms", ("ja", "en"))):
        seen = set()
        for e in (parsed or {}).get(key) or []:
            if not isinstance(e, dict) or not e.get("ja") or not e.get("en") or e["ja"] in seen:
                continue
            seen.add(e["ja"])
            out[key].append({f: (str(e.get(f)).strip() if e.get(f) is not None else None) for f in fields})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--books", nargs="*", default=list(DEV_BOOKS))
    parser.add_argument("--draft", default="hymt3_page", help="candidate system used as the draft English")
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--max-entries", type=int, default=25)
    parser.add_argument("--max-tokens", type=int, default=2000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    pages = sorted(load_openmantra(DATASET), key=lambda p: (p.book, p.index))
    draft = read_candidates(args.draft)
    OUT.mkdir(parents=True, exist_ok=True)
    for book in args.books:
        out = OUT / f"{book}.json"
        if out.exists() and not args.overwrite:
            print(book, "cached")
            continue
        lines, n = chapter_lines([p for p in pages if p.book == book], draft)
        t0 = time.time()
        try:
            reply = chat([{"role": "user", "content": PROMPT.format(lines=lines, max_entries=args.max_entries)}],
                         port=args.port, timeout=1200, temperature=0.0, max_tokens=args.max_tokens, top_k=0,
                         top_p=1.0, response_format={"type": "json_object"})
        except Exception as exc:
            reply = f"<<ERROR {type(exc).__name__}: {exc}>>"
        parsed = parse_json(reply)
        record = {"book": book, "draft": args.draft, "n_lines": n, "seconds": round(time.time() - t0, 1),
                  "ok": parsed is not None, **clean(parsed), "raw": None if parsed else reply}
        out.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        print(book, f"{n} lines, {len(record['names'])} names, {len(record['terms'])} terms, "
                    f"{record['seconds']} s, ok={record['ok']}", flush=True)


if __name__ == "__main__":
    main()
