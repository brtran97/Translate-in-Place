"""Hy-MT3 formats that let the model see its own earlier translations (exploratory, dev first).

Both formats walk each book in reading order, so earlier bubbles already have an English translation:
  hist  one bubble at a time. Background = the previous k_prev bubbles as "Japanese -> English used",
        plus the next k_next bubbles in Japanese.
  page  one request per page. The whole page as numbered lines, with the last k_prev bubbles before the
        page (and their English) as background. A page whose reply does not give one valid line per
        number falls back to the hymt3_ctx prompt for the missing bubbles.
  mix   control for page: the same numbered-page format, but each pseudo-page holds bubbles drawn at
        random from the whole book, with no background (format without the real content).
Context crosses page boundaries, as in the hymt3_ctx experiment. Books run in parallel; within a book the
requests are sequential. Rows are written for every translated bubble (scorable or not), merged into the
candidate file so dev and held-out runs can share one system name.

  python -m scripts.translation.generate_context --formats hist page --books balloon_dream boureisougi rasetugari
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.data.openmantra import load_openmantra
from src.experiments.translation.items import DATASET, DEV_BOOKS
from src.experiments.translation.llm import chat, strip_reply
from src.experiments.translation.prompts import (CTX, PAGE, PLAIN, background, one_line, page_prompt, pair,
                                                 parse_numbered)
from src.experiments.translation.store import write_candidates
from src.pipeline.translate import needs_translation

HIST = ("[Background Information]\n{background}\n\nPlease translate the following text into English, taking the "
        "provided background information into consideration. Keep names, pronouns and forms of address "
        "consistent with the English already used. Output only the English translation of the source text.\n\n"
        "[Source Text]\n{ja}")


def hist_background(prev: list[tuple[str, str]], nxt: list[str]) -> str:
    lines = ["Speech bubbles from the same Japanese manga, in reading order. The source text is one bubble "
             "from this scene; nearby bubbles may be spoken by different characters."]
    if prev:
        lines.append("Bubbles before it, each with the English translation already used:")
        lines += [pair(ja, en) for ja, en in prev]
    if nxt:
        lines.append("Bubbles after it (not yet translated):")
        lines += [f"- {one_line(x)}" for x in nxt]
    return "\n".join(lines)


def book_sequence(book_pages):
    """[(page_id, [(bubble_id, ja), ...]), ...] with every bubble that has Japanese text."""
    seq = []
    for page in book_pages:
        page_id = Path(page.image_path).stem
        bubbles = [(f"{page.book}/{page_id}/{i + 1:02d}", b.text_ja) for i, b in enumerate(page.bubbles)
                   if b.text_ja.strip()]
        seq.append((page_id, bubbles))
    return seq


class Runner:
    def __init__(self, port, k_prev, k_next, max_tokens):
        self.k_prev, self.k_next, self.max_tokens = k_prev, k_next, max_tokens
        self.params = dict(port=port, temperature=0.0, top_p=1.0, top_k=0, repeat_penalty=1.05)

    def ask(self, text, max_tokens=None):
        try:
            return chat([{"role": "user", "content": text}], max_tokens=max_tokens or self.max_tokens, **self.params)
        except Exception as exc:  # recorded as request_error by strip_reply
            return f"<<ERROR {type(exc).__name__}: {exc}>>"

    def single(self, prompts):
        """Try prompts in order; return (text, issue, raw, which)."""
        first = None
        for which, text in prompts:
            raw = self.ask(text)
            en, issue = strip_reply(raw)
            if first is None:
                first = (issue, raw)
            if not issue:
                return en, (None if which == prompts[0][0] else f"retry_{which}"), raw, which
        return "", first[0], first[1], None

    def hist(self, seq):
        flat = [(pid, bid, ja) for pid, bubbles in seq for bid, ja in bubbles]
        done, rows = [], []  # done: (ja, en) for every earlier bubble
        for pos, (pid, bid, ja) in enumerate(flat):
            if not needs_translation(ja):
                done.append((ja, ""))
                continue
            prev = done[-self.k_prev:] if self.k_prev else []
            nxt = [x[2] for x in flat[pos + 1:pos + 1 + self.k_next]]
            plain_bg = background([p[0] for p in prev], nxt)
            en, issue, raw, _ = self.single([("hist", HIST.format(background=hist_background(prev, nxt), ja=ja)),
                                             ("ctx", CTX.format(background=plain_bg, ja=ja)),
                                             ("plain", PLAIN.format(ja=ja))])
            rows.append({"id": bid, "text": en, "issue": issue, "raw": raw})
            done.append((ja, en))
        return rows

    def page(self, seq, use_background=True):
        flat = [(pid, bid, ja) for pid, bubbles in seq for bid, ja in bubbles]
        index = {bid: k for k, (_, bid, _) in enumerate(flat)}
        done, rows = {}, []  # done: bubble_id -> en
        for pid, bubbles in seq:
            todo = [(bid, ja) for bid, ja in bubbles if needs_translation(ja)]
            if not todo:
                continue
            start = index[bubbles[0][0]]
            prev = ([(ja, done.get(bid, "")) for _, bid, ja in flat[max(0, start - self.k_prev):start]]
                    if use_background else [])
            raw = self.ask(page_prompt([ja for _, ja in todo], prev), max_tokens=self.max_tokens * len(todo))
            got = parse_numbered(raw, len(todo))
            for n, (bid, ja) in enumerate(todo):
                en, issue = strip_reply(got[n]) if got[n] else ("", "missing_line")
                if issue:  # this bubble alone with the ctx prompt (page-local neighbours)
                    k = index[bid]
                    p = [x[2] for x in flat[max(0, k - 4):k]]
                    q = [x[2] for x in flat[k + 1:k + 3]]
                    en2, issue2, raw2, _ = self.single([("ctx", CTX.format(background=background(p, q), ja=ja)),
                                                        ("plain", PLAIN.format(ja=ja))])
                    rows.append({"id": bid, "text": en2, "issue": f"page_{issue}" if not issue2 else issue2,
                                 "raw": raw2})
                    en = en2
                else:
                    rows.append({"id": bid, "text": en, "issue": None, "raw": got[n]})
                done[bid] = en
        return rows

    def mix(self, seq):
        """Control for `page`: same numbered-page format, wrong content. The book's bubbles are shuffled
        (fixed seed) and cut into pseudo-pages of the real page sizes, with no background, so each
        bubble's neighbours come from random other pages."""
        import random
        sizes = [sum(needs_translation(ja) for _, ja in bubbles) for _, bubbles in seq]
        todo = [(bid, ja) for _, bubbles in seq for bid, ja in bubbles if needs_translation(ja)]
        random.Random(f"mix/{seq[0][1][0][0] if seq and seq[0][1] else ''}").shuffle(todo)
        pseudo, k = [], 0
        for n in sizes:
            if n:
                pseudo.append((f"mix{len(pseudo)}", todo[k:k + n]))
                k += n
        return self.page(pseudo, use_background=False)


def merge_write(system: str, rows: list[dict], meta: dict) -> None:
    """Write rows into the candidate file, keeping rows of other books from earlier runs."""
    from src.experiments.translation.store import CANDIDATES, read_candidates
    path = CANDIDATES / f"{system}.jsonl"
    old = read_candidates(system) if path.exists() else {}
    old.update({r["id"]: r for r in rows})
    meta_path = CANDIDATES / f"{system}.meta.json"
    if meta_path.exists():
        import json
        prev = json.loads(meta_path.read_text(encoding="utf-8"))
        meta = dict(meta, books=sorted(set(prev.get("books", [])) | set(meta["books"])),
                    runs=prev.get("runs", [{k: prev.get(k) for k in ("books", "n_rows", "seconds", "issues")}])
                    + [{k: meta[k] for k in ("books", "n_rows", "seconds", "issues")}])
    write_candidates(system, list(old.values()), meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="hymt3")
    parser.add_argument("--formats", nargs="+", default=["hist", "page"], choices=["hist", "page", "mix"])
    parser.add_argument("--books", nargs="*", default=list(DEV_BOOKS))
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--k-prev", type=int, default=4)
    parser.add_argument("--k-next", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--max-pages", type=int, help="first N pages of each book (smoke test)")
    args = parser.parse_args()

    pages = sorted(load_openmantra(DATASET), key=lambda p: (p.book, p.index))
    books = {b: book_sequence([p for p in pages if p.book == b])[:args.max_pages] for b in args.books}
    runner = Runner(args.port, args.k_prev, args.k_next, args.max_tokens)
    for fmt in args.formats:
        t0 = time.time()
        with ThreadPoolExecutor(len(books)) as pool:
            parts = list(pool.map(getattr(runner, fmt), books.values()))
        rows = [r for part in parts for r in part]
        issues = {}
        for r in rows:
            issues[r["issue"]] = issues.get(r["issue"], 0) + 1
        system = f"{args.name}_{fmt}"
        meta = {"system": system, "format": fmt, "prompt": HIST if fmt == "hist" else PAGE,
                "k_prev": args.k_prev, "k_next": args.k_next if fmt == "hist" else 0, "params": runner.params,
                "books": args.books, "n_rows": len(rows), "seconds": round(time.time() - t0, 1),
                "issues": {str(k): v for k, v in issues.items()}}
        merge_write(system, rows, meta)
        print(f"{system}: {len(rows)} rows, issues {meta['issues']}, {meta['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
