"""Answer-level evaluation: are LoreMind's answers faithful to what it retrieved, and correct?

Retrieval metrics say whether the right passage was found. They say nothing about what the model
then wrote. This script runs the production pipeline end to end -- retrieval, both grounding checks,
the production prompt -- on a fixed sample of the test set, and scores each answer with an LLM judge:

* **Faithfulness** (RAGAS-style): the judge splits the answer into atomic claims and marks each one
  supported or unsupported by the retrieved fragments; the score is the supported fraction. This is
  the hallucination measure.
* **Correctness**: whether the answer states the gold fact the question was written from.
* **Refusals**: answerable questions refused, and unanswerable questions answered.

The judge is the same 8B model that generates, at temperature 0, which is a known weakness -- a model
grading itself tends to be lenient (self-preference bias). The numbers are therefore an upper bound
on quality and are most useful *comparatively*, before and after a change.

Run: ``python -m eval.answer_eval``. Writes ``eval/results/answers.{json,md}``.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from backend import config
from backend.generation.rag_pipeline import build_prompt
from eval.llm import complete

HERE = Path(__file__).resolve().parent
SAMPLE_ANSWERABLE = 40
SAMPLE_UNANSWERABLE = 12

CLAIMS = """Split the ANSWER into its individual factual claims (names, events, relationships, \
outcomes). Ignore atmosphere and style. Then, for each claim, decide whether the FRAGMENTS state or \
directly imply it.

FRAGMENTS:
{context}

ANSWER:
{answer}

Reply with one line per claim, in exactly this format and nothing else:
SUPPORTED: <claim>
or
UNSUPPORTED: <claim>"""

CORRECT = """GOLD FACT: {gold}

ANSWER: {answer}

Does the ANSWER state the information in the GOLD FACT (wording may differ)? Reply with one word: \
yes or no."""


def _verbatim(claim: str, context: str) -> bool:
    text = re.sub(r"\[[A-Z /'-]+\]|\(.*?\)", "", claim).strip(" .:")
    return len(text) > 25 and text.lower() in context.lower()


_VERDICT = re.compile(r"\b(UNSUPPORTED|SUPPORTED)\b")


def parse_verdicts(text: str) -> list[tuple[str, bool]]:
    """One (claim, supported) per line carrying a verdict.

    The 8B judge does not hold to the requested format: it writes ``SUPPORTED: claim``, ``* claim.
    SUPPORTED`` and ``* claim SUPPORTED: [SECTION]`` in the same run. Any line with a verdict word
    counts as one claim, and UNSUPPORTED is checked first because it contains SUPPORTED.
    """
    out = []
    for line in text.splitlines():
        found = _VERDICT.search(line.upper())
        if not found:
            continue
        claim = _VERDICT.sub("", line).strip(" *-:.\t") or line.strip()
        out.append((claim, found.group(1) == "SUPPORTED"))
    return out


def main() -> None:
    from backend.retrieval import get_retriever  # loads models and the embedded store

    tests = [json.loads(line) for line in (HERE / "data" / "testset.jsonl").read_text().splitlines()]
    rng = random.Random(11)
    answerable = rng.sample([t for t in tests if t["kind"] == "answerable"], SAMPLE_ANSWERABLE)
    unanswerable = rng.sample([t for t in tests if t["kind"] != "answerable"], SAMPLE_UNANSWERABLE)

    retriever = get_retriever()
    rows = []
    for t in answerable + unanswerable:
        context, _sources, grounded = retriever.retrieve(t["question"])
        if not grounded or not context:
            rows.append({**t, "answer": config.NO_CONTEXT_MESSAGE, "refused": True})
            continue
        answer = complete(build_prompt(t["question"], context), max_tokens=config.MAX_OUTPUT_TOKENS)
        refused = config.NO_CONTEXT_MESSAGE.lower()[:40] in answer.lower()
        row = {**t, "answer": answer, "refused": refused, "context": context}
        if not refused:
            verdicts = complete(CLAIMS.format(context=context, answer=answer), max_tokens=400)
            judged = parse_verdicts(verdicts)
            row["claims"] = len(judged)
            row["faithfulness"] = (
                sum(ok for _, ok in judged) / len(judged) if judged else None
            )
            row["unsupported_claims"] = [claim for claim, ok in judged if not ok]
            # An objective check on the judge: a flagged claim whose text appears verbatim in the
            # fragments cannot be unsupported. Each one is a judge error, not a hallucination.
            row["judge_errors"] = [c for c in row["unsupported_claims"] if _verbatim(c, context)]
            if t["gold_facts"]:
                verdict = complete(CORRECT.format(gold=t["gold_facts"][0], answer=answer),
                                   max_tokens=3)
                row["correct"] = verdict.strip().lower().startswith("yes")
        rows.append(row)
        print(f"{t['id']} refused={row['refused']} faith={row.get('faithfulness')} "
              f"correct={row.get('correct')}", flush=True)

    ans = [r for r in rows if r["kind"] == "answerable"]
    una = [r for r in rows if r["kind"] != "answerable"]
    answered = [r for r in ans if not r["refused"]]
    faith = [r["faithfulness"] for r in rows if r.get("faithfulness") is not None]
    summary = {
        "answerable": len(ans),
        "answerable_refused": sum(r["refused"] for r in ans),
        "answerable_correct": sum(bool(r.get("correct")) for r in ans),
        "unanswerable": len(una),
        "unanswerable_answered": sum(not r["refused"] for r in una),
        "mean_faithfulness": sum(faith) / len(faith) if faith else None,
        "answers_fully_faithful": sum(f == 1.0 for f in faith),
        "answers_scored": len(faith),
        "claims_total": sum(r.get("claims", 0) for r in rows),
        "mean_faithfulness_audited": (
            sum((r["claims"] - len(r["unsupported_claims"]) + len(r["judge_errors"])) / r["claims"]
                for r in rows if r.get("claims")) / max(sum(1 for r in rows if r.get("claims")), 1)
        ),
        "claims_flagged": sum(len(r.get("unsupported_claims", [])) for r in rows),
        "flags_verbatim_in_context": sum(len(r.get("judge_errors", [])) for r in rows),
    }
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "answers.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1,
                                                 ensure_ascii=False))
    lines = [
        "# Answer evaluation",
        "",
        "Generated by `python -m eval.answer_eval`: the production pipeline end to end on "
        f"{len(ans)} answerable and {len(una)} unanswerable questions sampled from the test set, "
        f"judged by {complete.__module__ and 'the local llama3 model'} at temperature 0. A model judging "
        "its own family's output is lenient, so read these as an upper bound and as a baseline "
        "for comparing changes.",
        "",
        "| Measure | Result |",
        "|---|---|",
        f"| Answerable questions answered correctly | {summary['answerable_correct']} / {len(ans)} "
        f"({100 * summary['answerable_correct'] / len(ans):.0f}%) |",
        f"| Answerable questions refused | {summary['answerable_refused']} / {len(ans)} |",
        f"| Unanswerable questions answered anyway | {summary['unanswerable_answered']} / {len(una)} |",
        f"| Mean faithfulness (supported claims / claims) | {summary['mean_faithfulness']:.3f} |"
        if faith else "| Mean faithfulness | – |",
        f"| Answers with every claim supported | {summary['answers_fully_faithful']} / "
        f"{summary['answers_scored']} |",
        f"| Faithfulness, counting provable judge errors as supported | "
        f"{summary['mean_faithfulness_audited']:.3f} |",
        f"| Judge audit: flagged claims that appear verbatim in the fragments | "
        f"{summary['flags_verbatim_in_context']} / {summary['claims_flagged']} |",
        "",
        "**Read the faithfulness row with the audit row.** A claim copied word for word from the "
        "fragments cannot be unsupported, so every flag in the audit row is a judge error, and "
        "that check only catches the copied ones. The 8B judge also flags fragment text it was "
        "shown and misreads which fragment says what. Faithfulness from this judge is a noisy "
        "lower bound; correctness and the refusal counts are the reliable rows. A stronger judge "
        "model is the fix, and the harness takes one through `LOREMIND_EVAL_MODEL`.",
        "",
        "## Unsupported claims the judge flagged",
        "",
    ]
    for r in rows:
        for claim in r.get("unsupported_claims", []):
            lines.append(f"- *{r['question']}* → {claim}")
    (out / "answers.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:14]))


if __name__ == "__main__":
    main()
