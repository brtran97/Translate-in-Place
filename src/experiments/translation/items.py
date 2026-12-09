"""Evaluation items for the translation experiments: one OpenMantra bubble plus its dialogue context.

Item IDs follow the archived designs: ``<book>/<page:03d>/<bubble:02d>`` with a 1-based bubble index,
so ``tencho_isoro/000/05`` is the fifth bubble on page 000.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.data.openmantra import load_openmantra
from src.pipeline.translate import needs_translation

ROOT = Path(__file__).resolve().parents[3]
DATASET = ROOT / "data" / "openmantra"
DEV_BOOKS = ("balloon_dream", "boureisougi", "rasetugari")
HELDOUT_BOOKS = ("tencho_isoro", "tojime_no_siora")
FINAL_DESIGNS = (
    ROOT / "configs" / "baselines" / "translation" / "context_tencho_isoro_final.json",
    ROOT / "configs" / "baselines" / "translation" / "context_tojime_no_siora_final.json",
)


@dataclass
class Item:
    id: str
    book: str
    page: str
    index: int  # 0-based position on the page
    ja: str
    en: str
    zh: str
    box: tuple[int, int, int, int]  # xmin, ymin, xmax, ymax
    # Context lines in reading order. Each entry is {"id", "ja", "page"}; earlier pages are allowed.
    prev: list[dict] = field(default_factory=list)
    next: list[dict] = field(default_factory=list)

    def to_json(self) -> dict:
        return asdict(self)


def load_items(books=None, n_prev: int = 6, n_next: int = 3, dataset: Path = DATASET) -> list[Item]:
    """All bubbles with translatable Japanese and a nonempty reference, in reading order."""
    pages = sorted(load_openmantra(dataset), key=lambda p: (p.book, p.index))
    by_book: dict[str, list] = {}
    for page in pages:
        if books is None or page.book in books:
            by_book.setdefault(page.book, []).append(page)
    items = []
    for book, book_pages in by_book.items():
        flat = []  # every bubble of the book in reading order, scorable or not
        for page in book_pages:
            page_id = Path(page.image_path).stem
            for i, bubble in enumerate(page.bubbles):
                flat.append((page_id, i, bubble))
        for pos, (page_id, i, bubble) in enumerate(flat):
            if not needs_translation(bubble.text_ja) or not bubble.text_en.strip():
                continue

            def ctx(entries):
                return [{"id": f"{book}/{p}/{j + 1:02d}", "ja": b.text_ja, "page": p}
                        for p, j, b in entries if b.text_ja.strip()]

            items.append(Item(
                id=f"{book}/{page_id}/{i + 1:02d}", book=book, page=page_id, index=i,
                ja=bubble.text_ja, en=bubble.text_en, zh=bubble.text_zh,
                box=(bubble.xmin, bubble.ymin, bubble.xmax, bubble.ymax),
                prev=ctx(flat[max(0, pos - n_prev):pos]), next=ctx(flat[pos + 1:pos + 1 + n_next]),
            ))
    return items


def final_target_ids() -> list[str]:
    """The 316 frozen held-out targets of the archived five-way comparison."""
    ids = []
    for path in FINAL_DESIGNS:
        design = json.loads(path.read_text(encoding="utf-8"))
        ids += [f"{design['book']}/{t['bubble']}" for t in design["targets"]]
    return ids


def dev_sample(n: int, seed: int = 7150, exclude: set[str] | None = None) -> list[Item]:
    """A random dev sample stratified by book, at most one bubble per page per draw round."""
    rng = random.Random(seed)
    items = [it for it in load_items(DEV_BOOKS) if not exclude or it.id not in exclude]
    by_page: dict[tuple, list] = {}
    for it in items:
        by_page.setdefault((it.book, it.page), []).append(it)
    for group in by_page.values():
        rng.shuffle(group)
    keys = list(by_page)
    rng.shuffle(keys)
    chosen = []
    while len(chosen) < n and any(by_page.values()):
        for key in keys:
            if by_page[key] and len(chosen) < n:
                chosen.append(by_page[key].pop())
    return sorted(chosen, key=lambda it: it.id)
