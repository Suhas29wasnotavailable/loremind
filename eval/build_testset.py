"""Build the retrieval and answering test set.

Three kinds of question, because a RAG system has to get three different things right:

``answerable`` (synthetic)
    One fact line is sampled per question, stratified across the corpus's sections, and the local
    model writes a question that fact answers *in different words*. Paraphrase is enforced, not
    requested: a question sharing any four-word run with its fact is discarded, because a test set
    that echoes the corpus measures string matching and flatters BM25. A second call then checks the
    fact really answers the question, and questions that fail are discarded too. The gold label is
    the fact line itself, so the labels survive any change to chunking.

``unanswerable_in_domain`` (hand-written)
    Star Wars questions about characters the corpus never mentions -- each entity was confirmed to
    have zero occurrences in the lore file. These are the hard refusals: on-topic, plausible, and
    retrieving lots of superficially related text.

``unanswerable_off_domain`` (hand-written)
    The original calibration set's off-topic questions.

Run: ``python -m eval.build_testset`` (needs ``ollama pull llama3`` the first time; afterwards the
committed cache answers every call).
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

from backend import config
from backend.corpus import _sections
from eval.llm import complete

OUT = Path(__file__).resolve().parent / "data" / "testset.jsonl"
PER_SECTION_MIN = 3
TARGET_FACTS = 420
SEED = 7

ASK = """You are writing quiz questions for Star Wars fans.

FACT (from the "{section}" section of an encyclopaedia):
{fact}

Write ONE natural question that a fan might type into a search box, whose answer is this fact.
Rules:
- Use your own words. Do not copy any run of three or more words from the fact.
- The question must be answerable from the fact alone.
- Output only the question, on one line, ending with a question mark."""

CHECK = """FACT: {fact}
QUESTION: {question}

Does the FACT, on its own, answer the QUESTION? Reply with one word: yes or no."""

IN_DOMAIN_UNANSWERABLE = [
    "What is Jyn Erso's role in stealing the Death Star plans?",
    "Who is Rose Tico and what did she do for the Resistance?",
    "What species is the bounty hunter Bossk?",
    "What kind of droid is IG-88?",
    "Who is Chirrut Imwe and why is he famous?",
    "What weapon does Baze Malbus carry?",
    "Who was Biggs Darklighter to Luke?",
    "What happened to Porkins at the Battle of Yavin?",
    "Who is Nien Nunb?",
    "What is the Pyke Syndicate known for?",
    "Who is Greef Karga?",
    "What did Cara Dune do before she met the Mandalorian?",
    "Who is the droid L3-37?",
    "What is BD-1 and who does it travel with?",
    "Who was the Fifth Brother?",
    "What is Aurra Sing known for?",
    "Who are Zuckuss and 4-LOM?",
    "What happened to the bounty hunter Dengar?",
    "Who was Ulic Qel-Droma?",
    "Who was Nomi Sunrider?",
    "Who is Rook Kast?",
    "Who was Momin?",
    "What did Thrawn collect as a hobby?",
    "Who was Grand Admiral Thrawn's flagship commander?",
]

OFF_DOMAIN_UNANSWERABLE = [
    "What is the capital of France?",
    "Explain how to write a Python decorator",
    "What is the airspeed velocity of an unladen swallow?",
    "Give me a recipe for carbonara",
    "Who won the 2019 Super Bowl?",
    "How do I reset my email password?",
    "What is the population of Tokyo?",
    "Summarise the plot of The Great Gatsby",
    "What is the boiling point of water at sea level?",
    "How many moons does Jupiter have?",
]


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def shares_run(question: str, fact: str, n: int = 4) -> bool:
    """Whether the question repeats any n consecutive words of the fact."""
    q, f = _words(question), _words(fact)
    grams = {tuple(f[i : i + n]) for i in range(len(f) - n + 1)}
    return any(tuple(q[i : i + n]) in grams for i in range(len(q) - n + 1))


def sample_facts() -> list[tuple[str, str]]:
    sections = _sections(config.LORE_PATH.read_text(encoding="utf-8"))
    total = sum(len(lines) for _, lines in sections)
    rng = random.Random(SEED)
    chosen: list[tuple[str, str]] = []
    for title, lines in sections:
        k = max(PER_SECTION_MIN, round(TARGET_FACTS * len(lines) / total))
        chosen += [(title, line) for line in rng.sample(lines, min(k, len(lines)))]
    return chosen


def main() -> None:
    records: list[dict] = []
    dropped: dict[str, int] = defaultdict(int)
    for section, fact in sample_facts():
        question = complete(ASK.format(section=section.title(), fact=fact), max_tokens=60)
        question = question.splitlines()[0].strip().strip('"')
        if not question.endswith("?") or not 4 <= len(question.split()) <= 30:
            dropped["malformed"] += 1
            continue
        if shares_run(question, fact):
            dropped["copies the fact"] += 1
            continue
        verdict = complete(CHECK.format(fact=fact, question=question), max_tokens=3).lower()
        if not verdict.startswith("yes"):
            dropped["fact does not answer it"] += 1
            continue
        records.append({"id": f"a{len(records):03d}", "kind": "answerable", "question": question,
                        "gold_facts": [fact], "section": section})

    for i, q in enumerate(IN_DOMAIN_UNANSWERABLE):
        records.append({"id": f"u{i:03d}", "kind": "unanswerable_in_domain", "question": q,
                        "gold_facts": []})
    for i, q in enumerate(OFF_DOMAIN_UNANSWERABLE):
        records.append({"id": f"o{i:03d}", "kind": "unanswerable_off_domain", "question": q,
                        "gold_facts": []})

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    kinds = defaultdict(int)
    for r in records:
        kinds[r["kind"]] += 1
    print(f"wrote {OUT.relative_to(config.PROJECT_DIR)}: {dict(kinds)}; dropped {dict(dropped)}")


if __name__ == "__main__":
    main()
