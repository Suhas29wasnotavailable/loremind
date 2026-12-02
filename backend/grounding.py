"""Entity grounding: refuse questions about names the archive has never recorded.

The cross-encoder gate separates on-topic from off-topic questions almost perfectly (AUROC 0.98 on
the benchmark), but it cannot tell "about something in the archive" from "about something *like*
something in the archive". Asked "What kind of droid is IG-88?", it finds a strong passage about
R2-D2 and C-3PO and scores it well above the gate, because the passage really is about droids. Every
in-domain unanswerable question that passed the gate in the benchmark had the same shape: it named a
character the corpus never mentions -- Jyn Erso, IG-88, Porkins, L3-37, Biggs Darklighter.

So before generating, check the names. A *name* here is a token that is capitalised mid-sentence or
that mixes letters and digits (``IG-88``, ``L3-37``); if any name in the question never appears
anywhere in the corpus, the archive cannot be the source of an answer about it, whatever the
reranker thinks. The check is lexical, deterministic, explainable in one sentence, and costs
microseconds -- and it is measured, not assumed: see ``eval/results/retrieval.md``.
"""

from __future__ import annotations

import re
from pathlib import Path

_WORD = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")

# Capitalised words that are not names of anything in particular.
_COMMON = frozenset(
    "i what who whom whose which when where why how is was were are did do does can could would "
    "should will tell explain describe give list name the a an in on of and or to for from with "
    "star wars galaxy galactic".split()
)


def vocabulary(text: str) -> frozenset[str]:
    """Every lower-cased word in the corpus, including the halves of hyphenated names."""
    words: set[str] = set()
    for token in _WORD.findall(text):
        lower = token.lower()
        words.add(lower)
        words.update(part for part in re.split(r"['-]", lower) if part)
        if lower.endswith("'s"):
            words.add(lower[:-2])
    return frozenset(words)


def names_in(query: str) -> list[str]:
    """Tokens in the query that look like proper names."""
    names = []
    for i, match in enumerate(_WORD.finditer(query)):
        token = match.group(0)
        bare = token[:-2] if token.lower().endswith("'s") else token
        if bare.lower() in _COMMON:
            continue
        has_digit = any(ch.isdigit() for ch in bare) and any(ch.isalpha() for ch in bare)
        capitalised = bare[:1].isupper() and i > 0
        if has_digit or capitalised:
            names.append(bare)
    return names


def unknown_names(query: str, known: frozenset[str]) -> list[str]:
    """Names in the query that never appear in the corpus, allowing for a plural either way."""

    def seen(name: str) -> bool:
        lower = name.lower()
        return lower in known or f"{lower}s" in known or (lower.endswith("s") and lower[:-1] in known)

    return [n for n in names_in(query) if not seen(n)]


def load_vocabulary(path: Path) -> frozenset[str]:
    return vocabulary(path.read_text(encoding="utf-8"))
