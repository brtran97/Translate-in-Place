"""Write OpenMantra dev-work items as a validation file for train_sugoi.py (human references, 4 previous bubbles)."""

import json

from src.experiments.translation.items import DEV_BOOKS, ROOT, load_items

out = ROOT / "data" / "distill" / "val_openmantra_dev.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", encoding="utf-8") as f:
    for it in load_items(DEV_BOOKS):
        f.write(json.dumps({"ctx": [c["ja"] for c in it.prev[-4:]], "ja": it.ja,
                            "en": " ".join(it.en.split())}, ensure_ascii=False) + "\n")
print(out)
