"""Picture hints for whole-page translation (plan: docs/translation_research/image_context_plan.md, part 2).

Unlike scene_notes.py, this does not ask who speaks. A local vision model (Qwen3-VL-8B behind llama-server
with --mmproj) sees the page with the translatable bubbles outlined and numbered, plus each line as
"Japanese => draft English" (draft = hymt3_page). It returns what is drawn (setting, objects, actions) and,
only for lines whose meaning the drawing settles (an ambiguous word, an object or place that "this/that"
points at, an action or sound), a short hint. Written to results/translation/research/visual_hints/
<book>/<page>.json (git-ignored), keyed by bubble id, with the numbered overlay image.

Images never leave the machine. Start the server first (see scene_notes.py), then:
  python -m scripts.translation.visual_hints --books balloon_dream --max-pages 5
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.translation.scene_notes import data_uri, overlay, page_todo, parse_json
from src.data.openmantra import load_openmantra
from src.experiments.translation.items import DATASET, DEV_BOOKS
from src.experiments.translation.llm import chat
from src.experiments.translation.prompts import one_line
from src.experiments.translation.store import RESEARCH, read_candidates

OUT = RESEARCH / "visual_hints"

PROMPT = """This is one page of a Japanese manga. Every speech bubble or text box to be translated is outlined in red
and numbered in reading order; the numbers match these lines, given as "Japanese => draft English":

{lines}

The draft was made from the text alone, without seeing the drawing. Help the translator with what only the
picture can tell:
- "scene": one or two sentences on what is drawn: the setting, the important objects, and what is being
  done. Describe things, not people's names or who is speaking.
- "fixes": only for lines where the drawing settles the meaning and the draft gets it wrong or leaves it
  unclear: a Japanese word with several senses, an object or place that a word like これ/それ/あれ/ここ
  points at, an action, or a sound effect. Each hint says in a few words what the drawing shows and what the
  line therefore means. Do not comment on who speaks to whom, pronouns, names, tone or style, and do not
  rewrite lines that are already right. Most lines need no fix; an empty list is a good answer.
Answer with one JSON object and nothing else:
{{"scene": "...", "fixes": [{{"n": 3, "hint": "..."}}]}}"""


def hints_for(page, draft: dict, port: int, max_tokens: int, overwrite: bool) -> tuple[str, str]:
    page_id, todo = page_todo(page)
    out = OUT / page.book / f"{page_id}.json"
    if not todo:
        return f"{page.book}/{page_id}", "no bubbles"
    if out.exists() and not overwrite:
        return f"{page.book}/{page_id}", "cached"
    img = overlay(page.image_path, [(b.xmin, b.ymin, b.xmax, b.ymax) for _, b in todo])
    lines = "\n".join(f"{n}. {one_line(b.text_ja)} => {one_line((draft.get(bid) or {}).get('text') or '')}"
                      for n, (bid, b) in enumerate(todo, 1))
    content = [{"type": "image_url", "image_url": {"url": data_uri(img)}},
               {"type": "text", "text": PROMPT.format(lines=lines)}]
    t0 = time.time()
    try:
        reply = chat([{"role": "user", "content": content}], port=port, timeout=600, temperature=0.0,
                     max_tokens=max_tokens, top_k=0, top_p=1.0, response_format={"type": "json_object"})
    except Exception as exc:
        reply = f"<<ERROR {type(exc).__name__}: {exc}>>"
    parsed = parse_json(reply)
    fixes = {}
    for f in (parsed or {}).get("fixes") or []:
        if isinstance(f, dict) and isinstance(f.get("n"), int) and 1 <= f["n"] <= len(todo) and f.get("hint"):
            fixes.setdefault(todo[f["n"] - 1][0], str(f["hint"]).strip())
    record = {"page": f"{page.book}/{page_id}", "seconds": round(time.time() - t0, 1), "ok": parsed is not None,
              "scene": (parsed or {}).get("scene"), "fixes": fixes, "n_bubbles": len(todo),
              "raw": None if parsed else reply}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    img.save(out.with_suffix(".jpg"), quality=85)
    return record["page"], f"{'ok' if parsed else 'unparsed'}, {len(fixes)} fixes, {record['seconds']} s"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--books", nargs="*", default=list(DEV_BOOKS))
    parser.add_argument("--draft", default="hymt3_page", help="candidate system used as the draft English")
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--max-pages", type=int, help="first N pages of each book (pilot)")
    parser.add_argument("--pages", nargs="*", help="only these pages, as book/page (e.g. boureisougi/014)")
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    pages = sorted(load_openmantra(DATASET), key=lambda p: (p.book, p.index))
    draft = read_candidates(args.draft)
    chosen = []
    for book in args.books:
        chosen += [p for p in pages if p.book == book
                   and (not args.pages or f"{book}/{Path(p.image_path).stem}" in args.pages)][:args.max_pages]
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for page_id, status in pool.map(lambda p: hints_for(p, draft, args.port, args.max_tokens, args.overwrite),
                                        chosen):
            print(page_id, status, flush=True)
    print(f"{len(chosen)} pages, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
