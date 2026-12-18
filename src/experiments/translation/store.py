"""Candidate files: results/translation/research/candidates/<system>.jsonl, one {"id", "text", ...} per line."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESEARCH = ROOT / "results" / "translation" / "research"
CANDIDATES = RESEARCH / "candidates"


def write_candidates(system: str, rows: list[dict], meta: dict | None = None) -> Path:
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    path = CANDIDATES / f"{system}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if meta is not None:
        (CANDIDATES / f"{system}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                                         encoding="utf-8")
    return path


def read_candidates(system: str) -> dict[str, dict]:
    path = CANDIDATES / f"{system}.jsonl"
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def systems() -> list[str]:
    return sorted(p.stem for p in CANDIDATES.glob("*.jsonl"))
