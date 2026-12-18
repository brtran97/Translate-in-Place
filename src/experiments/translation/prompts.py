"""Hy-MT3 prompts shared by the experiments (scripts/translation/generate_*.py) and the pipeline.

PLAIN is the model card's default translation prompt; CTX adds neighbouring bubbles as background
(the hymt3_ctx system: 4 previous + 2 next bubbles). PAGE translates a whole page as numbered lines, with
the bubbles just before the page and their English as background (the hymt3_page system).
"""

from __future__ import annotations

import re

PLAIN = ("Translate the following text into English. Note that you should only output the translated "
         "result without any additional explanation:\n\n{ja}")
CTX = ("[Background Information]\n{background}\n\nPlease translate the following text into English, taking "
       "the provided background information into consideration. Output only the English translation of the "
       "source text.\n\n[Source Text]\n{ja}")


def background(prev: list[str], nxt: list[str]) -> str:
    lines = ["Speech bubbles from the same Japanese manga, in reading order. The source text is one bubble "
             "from this scene; nearby bubbles may be spoken by different characters."]
    if prev:
        lines.append("Bubbles before it:")
        lines += [f"- {x}" for x in prev]
    if nxt:
        lines.append("Bubbles after it:")
        lines += [f"- {x}" for x in nxt]
    return "\n".join(lines)


PAGE = ("{background}Translate the following numbered speech bubbles of one Japanese manga page into English. "
        "They are in reading order and may be spoken by different characters; use the whole page to resolve "
        "who is meant, and keep names, pronouns and forms of address consistent. Translate every line "
        "separately, even a single word or sound: do not merge or split lines. Output exactly {n} lines, each "
        "in the form \"<number>. <translation>\", and nothing else.\n\n{lines}")


def one_line(text: str) -> str:
    """A bubble's text on one line: a line break inside a bubble would break the numbered list."""
    return " ".join(text.split())


def pair(ja: str, en: str) -> str:
    return f"- {one_line(ja)} => {one_line(en)}" if en else f"- {one_line(ja)}"


def page_background(prev: list[tuple[str, str]]) -> str:
    """Background for PAGE: the bubbles just before the page, each with the English already used."""
    if not prev:
        return ""
    lines = ["[Background Information]", "The bubbles just before this page, each with the English translation "
             "already used:"]
    lines += [pair(ja, en) for ja, en in prev]
    return "\n".join(lines) + "\n\n"


def visual_notes(notes: dict | None, n_bubbles: int) -> str:
    """Background block from scene notes (scripts/translation/scene_notes.py), for the page_vis format.

    `notes` has "scene", "characters" and "bubbles", a list of n_bubbles entries (None when missing), in
    the same order as the numbered lines.
    """
    if not notes:
        return ""
    chars = {}
    lines = ["[Visual Notes]", "Automatic notes from the page image, written by a vision model. They may be "
             "wrong; use them only as hints for speakers, pronouns and references."]
    if notes.get("scene"):
        lines.append(f"Scene: {one_line(notes['scene'])}")
    for c in notes.get("characters") or []:
        if not isinstance(c, dict) or not c.get("id"):
            continue
        name = c.get("name") if c.get("name") not in (None, "", "null", "unknown") else None
        gender = c.get("gender") if c.get("gender") in ("male", "female") else None
        chars[c["id"]] = name or c["id"]
        desc = ", ".join(x for x in (name, gender, one_line(c.get("description") or "")) if x)
        lines.append(f"{c['id']}: {desc}")
    for n, b in enumerate(notes.get("bubbles") or [], 1):
        if n > n_bubbles or not isinstance(b, dict):
            continue
        parts = []
        if b.get("speaker") not in (None, "", "unknown"):
            parts.append(f"speaker {b['speaker']}")
        if b.get("addressee") not in (None, "", "unknown"):
            parts.append(f"to {b['addressee']}")
        if b.get("refers_to") not in (None, "", "null", "unknown"):
            parts.append(f"refers to {one_line(str(b['refers_to']))}")
        if parts:
            lines.append(f"Line {n}: " + "; ".join(parts))
    return "\n".join(lines) + "\n\n"


def glossary_block(gloss: dict | None) -> str:
    """Background block from a chapter glossary (scripts/translation/glossary.py): fixed English names/terms."""
    if not gloss:
        return ""
    lines = []
    for e in gloss.get("names") or []:
        if not isinstance(e, dict) or not e.get("ja") or not e.get("en"):
            continue
        info = ", ".join(x for x in (e.get("gender") if e.get("gender") in ("male", "female") else None,
                                     one_line(e.get("who") or "")) if x)
        lines.append(f"- {one_line(e['ja'])} = {one_line(e['en'])}" + (f" ({info})" if info else ""))
    for e in gloss.get("terms") or []:
        if isinstance(e, dict) and e.get("ja") and e.get("en"):
            lines.append(f"- {one_line(e['ja'])} = {one_line(e['en'])}")
    if not lines:
        return ""
    return ("[Names and Terms]\nCharacters and terms of this chapter, with the English to use for them every "
            "time:\n" + "\n".join(lines) + "\n\n")


def hints_block(hints: dict | None, n_bubbles: int) -> str:
    """Background block from picture hints (scripts/translation/visual_hints.py): what the drawing shows, and
    notes for the lines whose meaning depends on it."""
    if not hints:
        return ""
    lines = []
    if hints.get("scene"):
        lines.append(f"What the page shows: {one_line(hints['scene'])}")
    for f in hints.get("fixes") or []:
        if isinstance(f, dict) and isinstance(f.get("n"), int) and 1 <= f["n"] <= n_bubbles and f.get("hint"):
            lines.append(f"Line {f['n']}: {one_line(str(f['hint']))}")
    if not lines:
        return ""
    return "[Picture Notes]\nFrom the drawing on this page:\n" + "\n".join(lines) + "\n\n"


def page_prompt(texts: list[str], prev: list[tuple[str, str]], notes: dict | None = None, extra: str = "") -> str:
    """PAGE for these bubbles. `notes` (scene notes) and `extra` (ready-made background blocks) are optional."""
    lines = "\n".join(f"{n}. {one_line(t)}" for n, t in enumerate(texts, 1))
    return PAGE.format(background=page_background(prev) + extra + visual_notes(notes, len(texts)), n=len(texts),
                       lines=lines)


def parse_numbered(reply: str, n: int) -> list[str]:
    """The text after "<k>." for k = 1..n ("" where a number is missing; the first occurrence wins)."""
    out = [""] * n
    for line in (reply or "").splitlines():
        m = re.match(r"\s*(\d+)[.):]\s*(.*)", line)
        if m and 1 <= int(m.group(1)) <= n and not out[int(m.group(1)) - 1]:
            out[int(m.group(1)) - 1] = m.group(2).strip()
    return out
