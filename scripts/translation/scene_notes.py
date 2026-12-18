"""Scene notes from the page image, for whole-page translation (plan: docs/translation_research/image_context_plan.md).

A local vision model (Qwen3-VL-8B behind llama.cpp's llama-server with --mmproj) sees the page with every
translatable bubble outlined and numbered in reading order, plus the same numbered Japanese lines. It
returns JSON: a one-sentence scene summary and, per bubble, speaker, addressee, speaker gender and what a
pointing word refers to. Notes are written to results/translation/research/scene_notes/<book>/<page>.json
(git-ignored), keyed by bubble id, together with the numbered overlay image for inspection.

Images never leave the machine. Start the server first, e.g.:
  llama-server -m models/gguf/qwen3-vl/Qwen3VL-8B-Instruct-Q4_K_M.gguf \
      --mmproj models/gguf/qwen3-vl/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf --port 8092 -ngl 99 -np 2 -c 16384

  python -m scripts.translation.scene_notes --books balloon_dream --max-pages 5
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.data.openmantra import load_openmantra
from src.experiments.translation.items import DATASET, DEV_BOOKS
from src.experiments.translation.llm import chat
from src.experiments.translation.prompts import one_line
from src.experiments.translation.store import RESEARCH
from src.pipeline.translate import needs_translation

OUT = RESEARCH / "scene_notes"
MAX_SIDE = 1280

PROMPT = """This is one page of a Japanese manga. Every speech bubble or text box to be translated is outlined in red
and numbered in reading order; the numbers match these transcribed lines:

{lines}

Look at the drawing (who is in each panel, where each bubble's tail points, faces, gestures, objects) and
describe the scene so that a translator who cannot see the page can get pronouns, speakers and references
right. Answer with one JSON object and nothing else:
{{"scene": "<one sentence: who is present and what happens>",
  "characters": [{{"id": "C1", "description": "<short visual description>", "gender": "male|female|unknown",
                   "name": "<name if the page shows or says it, else null>"}}],
  "bubbles": [{{"n": 1, "speaker": "<character id, 'narration', 'sound', or 'unknown'>",
               "addressee": "<character id, 'self', 'reader', or 'unknown'>",
               "refers_to": "<what a word like this/that/there/he/she points at, or null>"}}]}}
Give exactly one entry per bubble number from 1 to {n}. Use "unknown" rather than guessing."""


def overlay(image_path: str, boxes: list[tuple[int, int, int, int]]) -> Image.Image:
    img = Image.open(image_path).convert("RGB")
    scale = min(1.0, MAX_SIDE / max(img.size))
    if scale < 1.0:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    draw = ImageDraw.Draw(img)
    size = max(18, round(img.height / 40))
    try:
        font = ImageFont.truetype("arial.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    for n, (x0, y0, x1, y1) in enumerate(boxes, 1):
        x0, y0, x1, y1 = (round(v * scale) for v in (x0, y0, x1, y1))
        draw.rectangle((x0, y0, x1, y1), outline=(230, 0, 0), width=3)
        label = str(n)
        tw, th = draw.textbbox((0, 0), label, font=font)[2:]
        lx, ly = max(0, x0 - tw // 2), max(0, y0 - th // 2)
        draw.rectangle((lx - 3, ly - 2, lx + tw + 3, ly + th + 4), fill=(230, 0, 0))
        draw.text((lx, ly), label, fill=(255, 255, 255), font=font)
    return img


def data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def parse_json(reply: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[start:end + 1]) if start >= 0 else None
    except json.JSONDecodeError:
        return None


def page_todo(page):
    page_id = Path(page.image_path).stem
    return page_id, [(f"{page.book}/{page_id}/{i + 1:02d}", b) for i, b in enumerate(page.bubbles)
                     if b.text_ja.strip() and needs_translation(b.text_ja)]


def notes_for(page, port: int, max_tokens: int, overwrite: bool) -> tuple[str, str]:
    page_id, todo = page_todo(page)
    out = OUT / page.book / f"{page_id}.json"
    if not todo:
        return f"{page.book}/{page_id}", "no bubbles"
    if out.exists() and not overwrite:
        return f"{page.book}/{page_id}", "cached"
    img = overlay(page.image_path, [(b.xmin, b.ymin, b.xmax, b.ymax) for _, b in todo])
    lines = "\n".join(f"{n}. {one_line(b.text_ja)}" for n, (_, b) in enumerate(todo, 1))
    content = [{"type": "image_url", "image_url": {"url": data_uri(img)}},
               {"type": "text", "text": PROMPT.format(lines=lines, n=len(todo))}]
    t0 = time.time()
    try:
        reply = chat([{"role": "user", "content": content}], port=port, timeout=600, temperature=0.0,
                     max_tokens=max_tokens, top_k=0, top_p=1.0, response_format={"type": "json_object"})
    except Exception as exc:
        reply = f"<<ERROR {type(exc).__name__}: {exc}>>"
    parsed = parse_json(reply)
    by_n = {}
    if parsed:
        for entry in parsed.get("bubbles") or []:
            if isinstance(entry, dict) and isinstance(entry.get("n"), int):
                by_n.setdefault(entry["n"], entry)
    record = {"page": f"{page.book}/{page_id}", "seconds": round(time.time() - t0, 1), "ok": parsed is not None,
              "scene": (parsed or {}).get("scene"), "characters": (parsed or {}).get("characters") or [],
              "bubbles": {bid: by_n.get(n) for n, (bid, _) in enumerate(todo, 1)},
              "missing": [n for n in range(1, len(todo) + 1) if n not in by_n],
              "raw": None if parsed else reply}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    img.save(out.with_suffix(".jpg"), quality=85)
    status = "ok" if parsed else "unparsed"
    return record["page"], f"{status}, {len(record['missing'])} missing, {record['seconds']} s"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--books", nargs="*", default=list(DEV_BOOKS))
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--max-pages", type=int, help="first N pages of each book (pilot)")
    parser.add_argument("--pages", nargs="*", help="only these pages, as book/page (e.g. boureisougi/014)")
    parser.add_argument("--max-tokens", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    pages = sorted(load_openmantra(DATASET), key=lambda p: (p.book, p.index))
    chosen = []
    for book in args.books:
        chosen += [p for p in pages if p.book == book
                   and (not args.pages or f"{book}/{Path(p.image_path).stem}" in args.pages)][:args.max_pages]
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for page_id, status in pool.map(lambda p: notes_for(p, args.port, args.max_tokens, args.overwrite), chosen):
            print(page_id, status, flush=True)
    print(f"{len(chosen)} pages, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
