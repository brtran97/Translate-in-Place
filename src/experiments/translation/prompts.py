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


def page_prompt(texts: list[str], prev: list[tuple[str, str]]) -> str:
    lines = "\n".join(f"{n}. {one_line(t)}" for n, t in enumerate(texts, 1))
    return PAGE.format(background=page_background(prev), n=len(texts), lines=lines)


def parse_numbered(reply: str, n: int) -> list[str]:
    """The text after "<k>." for k = 1..n ("" where a number is missing; the first occurrence wins)."""
    out = [""] * n
    for line in (reply or "").splitlines():
        m = re.match(r"\s*(\d+)[.):]\s*(.*)", line)
        if m and 1 <= int(m.group(1)) <= n and not out[int(m.group(1)) - 1]:
            out[int(m.group(1)) - 1] = m.group(2).strip()
    return out
