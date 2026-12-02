"""Retrieval benchmark: every retrieval design LoreMind has used or considered, on one test set.

Measures, per system, over the answerable questions of ``eval/data/testset.jsonl``:

* **Recall@k** -- does a chunk containing the gold fact appear in the top k;
* **MRR@10** and **nDCG@10** -- how high it appears;

and over *all* questions, using the system's top cross-encoder score as an answerability signal:

* **AUROC** of answerable-vs-unanswerable, and the **refusal rates** at the production gate.

The systems are built from the production pieces (``backend.corpus``, ``backend.config``, the same
fastembed models), but search runs in memory with exact cosine similarity instead of through Qdrant.
For 154 chunks exact search is what HNSW would return anyway, and it lets the benchmark run while
the server holds the embedded store's lock.

Run: ``python -m eval.retrieval_bench``. Writes ``eval/results/retrieval.md`` and ``.json``.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from rank_bm25 import BM25Okapi

from backend import config
from backend.corpus import Chunk, load_chunks
from backend.grounding import load_vocabulary, unknown_names
from eval.llm import complete

HERE = Path(__file__).resolve().parent
TESTSET = HERE / "data" / "testset.jsonl"
CONTEXTS = HERE / "data" / "chunk_contexts.json"
RESULTS = HERE / "results"
K_VALUES = (1, 3, 5, 10)

# ----------------------------------------------------------------------------- tokenisation

STOPWORDS = frozenset(
    "a an and are as at be by did do does for from had has have he her his how i in is it its of "
    "on or she that the their them they this to was were what when where which who whom whose why "
    "with you your about into than then there these those".split()
)


def tokenize(text: str) -> list[str]:
    """The tokenizer production used before this benchmark: ``text.lower().split()``."""
    return text.lower().split()


def tokenize_v2(text: str) -> list[str]:
    """Lower-cased word tokens without punctuation or stopwords (now ``backend.corpus.tokenize``).

    The old tokenizer made "Vader?", "Vader," and "Vader" three different terms, so a question's
    trailing punctuation never matched anything.
    """
    return [t for t in re.findall(r"[a-z0-9]+(?:['-][a-z0-9]+)*", text.lower()) if t not in STOPWORDS]


# ----------------------------------------------------------------------------- the systems


@dataclass
class Index:
    """Everything the systems share, built once."""

    chunks: list[Chunk]
    embedder: TextEmbedding
    reranker: TextCrossEncoder
    dense: np.ndarray
    bm25: BM25Okapi
    bm25_v2: BM25Okapi
    contexts: dict[int, str] = field(default_factory=dict)
    dense_ctx: np.ndarray | None = None
    bm25_ctx: BM25Okapi | None = None
    binary: np.ndarray | None = None

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.asarray(list(self.embedder.embed(texts)), dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def query_vector(self, query: str) -> np.ndarray:
        return self.embed([config.EMBED_QUERY_PREFIX + query])[0]


def _top(scores: np.ndarray, k: int) -> list[int]:
    return [int(i) for i in np.argsort(-scores, kind="stable")[:k]]


def rrf(*rankings: list[int], k: int = config.RRF_K) -> list[int]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(fused, key=lambda i: -fused[i])


Ranker = Callable[[Index, str], tuple[list[int], float | None]]
"""``(index, query) -> (ranked chunk ids, top cross-encoder score or None)``."""


def bm25(ix: Index, q: str) -> tuple[list[int], None]:
    return _top(ix.bm25.get_scores(tokenize(q)), 20), None


def bm25_v2(ix: Index, q: str) -> tuple[list[int], None]:
    return _top(ix.bm25_v2.get_scores(tokenize_v2(q)), 20), None


def dense(ix: Index, q: str) -> tuple[list[int], None]:
    return _top(ix.dense @ ix.query_vector(q), 20), None


def dense_binary(ix: Index, q: str) -> tuple[list[int], None]:
    """1-bit quantised search (sign of each dimension, Hamming distance), then float rescoring.

    32x less memory for the index. The standard recipe: over-fetch candidates with the cheap
    binary score, then re-rank only those with the full-precision query vector.
    """
    assert ix.binary is not None
    qv = ix.query_vector(q)
    hamming = (ix.binary != (qv > 0)).sum(axis=1)
    candidates = np.argsort(hamming, kind="stable")[:40]
    rescored = ix.dense[candidates] @ qv
    return [int(candidates[i]) for i in np.argsort(-rescored, kind="stable")[:20]], None


def hybrid(ix: Index, q: str) -> tuple[list[int], None]:
    """Production's first stage: RRF of the top 12 dense and the top 12 BM25 (BM25 > 0 only)."""
    d = _top(ix.dense @ ix.query_vector(q), config.SEMANTIC_TOP_K)
    scores = ix.bm25.get_scores(tokenize(q))
    b = [i for i in _top(scores, config.BM25_TOP_K) if scores[i] > 0]
    return rrf(d, b), None


def hybrid_v2(ix: Index, q: str) -> tuple[list[int], None]:
    d = _top(ix.dense @ ix.query_vector(q), config.SEMANTIC_TOP_K)
    scores = ix.bm25_v2.get_scores(tokenize_v2(q))
    b = [i for i in _top(scores, config.BM25_TOP_K) if scores[i] > 0]
    return rrf(d, b), None


def hybrid_contextual(ix: Index, q: str) -> tuple[list[int], None]:
    """Both indexes built over chunks with an LLM-written line situating them in their section."""
    assert ix.dense_ctx is not None and ix.bm25_ctx is not None
    d = _top(ix.dense_ctx @ ix.query_vector(q), config.SEMANTIC_TOP_K)
    scores = ix.bm25_ctx.get_scores(tokenize_v2(q))
    b = [i for i in _top(scores, config.BM25_TOP_K) if scores[i] > 0]
    return rrf(d, b), None


HYDE = """Write two sentences of encyclopaedia text about Star Wars that answer this question. \
State facts plainly; do not hedge or mention that you are guessing.

Question: {q}"""


def hyde(ix: Index, q: str) -> tuple[list[int], None]:
    """HyDE: embed a hypothetical answer as well as the question, and fuse the two dense rankings."""
    guess = complete(HYDE.format(q=q), max_tokens=90)
    d_q = _top(ix.dense @ ix.query_vector(q), config.SEMANTIC_TOP_K)
    d_h = _top(ix.dense @ ix.embed([guess])[0], config.SEMANTIC_TOP_K)
    scores = ix.bm25_v2.get_scores(tokenize_v2(q))
    b = [i for i in _top(scores, config.BM25_TOP_K) if scores[i] > 0]
    return rrf(d_q, d_h, b), None


def reranked(first: Ranker, candidates: int = config.RERANK_CANDIDATES) -> Ranker:
    def run(ix: Index, q: str) -> tuple[list[int], float]:
        shortlist = first(ix, q)[0][:candidates]
        if not shortlist:
            return [], -100.0
        scores = list(ix.reranker.rerank(q, [ix.chunks[i].text for i in shortlist]))
        order = np.argsort(-np.asarray(scores), kind="stable")
        return [shortlist[i] for i in order], float(max(scores))
    return run


SYSTEMS: dict[str, Ranker] = {
    "BM25 (whitespace tokenizer)": bm25,
    "BM25 (word tokenizer, stopwords)": bm25_v2,
    "Dense, bge-small": dense,
    "Dense, 1-bit quantised + rescoring": dense_binary,
    "Hybrid RRF": hybrid,
    "Hybrid RRF + rerank (previous production)": reranked(hybrid),
    "Hybrid RRF, word tokenizer + rerank (production)": reranked(hybrid_v2),
    "Hybrid RRF, word tokenizer + rerank 16": reranked(hybrid_v2, 16),
    "Contextual chunks + rerank": reranked(hybrid_contextual),
    "HyDE + rerank": reranked(hyde),
}

# ----------------------------------------------------------------------------- metrics


def relevant_chunks(chunks: list[Chunk], gold_facts: list[str]) -> set[int]:
    return {c.index for c in chunks if any(f in c.text for f in gold_facts)}


def metrics(ranked: list[int], relevant: set[int]) -> dict[str, float]:
    out = {f"recall@{k}": float(any(i in relevant for i in ranked[:k])) for k in K_VALUES}
    rr = next((1.0 / (r + 1) for r, i in enumerate(ranked[:10]) if i in relevant), 0.0)
    dcg = sum(1.0 / math.log2(r + 2) for r, i in enumerate(ranked[:10]) if i in relevant)
    ideal = sum(1.0 / math.log2(r + 2) for r in range(min(len(relevant), 10)))
    out["mrr@10"] = rr
    out["ndcg@10"] = dcg / ideal if ideal else 0.0
    return out


def auroc(pos: list[float], neg: list[float]) -> float:
    """Probability a random answerable question outscores a random unanswerable one."""
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def bootstrap_ci(values: list[float], *, reps: int = 2_000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values)
    means = arr[rng.integers(0, len(arr), (reps, len(arr)))].mean(axis=1)
    return float((np.percentile(means, 97.5) - np.percentile(means, 2.5)) / 2)


# ----------------------------------------------------------------------------- building

CONTEXT_PROMPT = """<section>{section}</section>
<chunk>{chunk}</chunk>

Write one short sentence that situates this chunk within the section, naming the main people, \
places or things it is about, to improve search retrieval of the chunk. Answer only with the \
sentence."""


def build_index(chunks: list[Chunk], *, contextual: bool) -> Index:
    cache = str(config.MODEL_CACHE_DIR) if config.MODEL_CACHE_DIR else None
    embedder = TextEmbedding(config.EMBED_MODEL, cache_dir=cache)
    reranker = TextCrossEncoder(config.RERANK_MODEL, cache_dir=cache)
    ix = Index(
        chunks=chunks, embedder=embedder, reranker=reranker, dense=np.zeros(0),
        bm25=BM25Okapi([tokenize(c.text) for c in chunks]),
        bm25_v2=BM25Okapi([tokenize_v2(c.text) for c in chunks]),
    )
    ix.dense = ix.embed([c.text for c in chunks])
    ix.binary = ix.dense > 0
    if contextual:
        contexts = {
            c.index: complete(CONTEXT_PROMPT.format(section=c.section, chunk=c.text), max_tokens=60)
            .splitlines()[0]
            for c in chunks
        }
        CONTEXTS.write_text(json.dumps(contexts, indent=1, ensure_ascii=False))
        enriched = [f"{contexts[c.index]} {c.text}" for c in chunks]
        ix.contexts = contexts
        ix.dense_ctx = ix.embed(enriched)
        ix.bm25_ctx = BM25Okapi([tokenize_v2(t) for t in enriched])
    return ix


def main() -> None:
    chunks = load_chunks()
    tests = [json.loads(line) for line in TESTSET.read_text().splitlines()]
    answerable = [t for t in tests if t["kind"] == "answerable"]
    ix = build_index(chunks, contextual=True)
    vocabulary = load_vocabulary(config.LORE_PATH)

    results: dict[str, dict] = {}
    for name, system in SYSTEMS.items():
        per_q: list[dict[str, float]] = []
        top: dict[str, list[float]] = {"answerable": [], "unanswerable": []}
        started = time.perf_counter()
        for t in tests:
            ranked, best = system(ix, t["question"])
            if t["kind"] == "answerable":
                per_q.append(metrics(ranked, relevant_chunks(chunks, t["gold_facts"])))
            if best is not None:
                top["answerable" if t["kind"] == "answerable" else "unanswerable"].append(best)
        elapsed = (time.perf_counter() - started) / len(tests)
        row: dict = {key: float(np.mean([q[key] for q in per_q])) for key in per_q[0]}
        row["ndcg@10_ci"] = bootstrap_ci([q["ndcg@10"] for q in per_q])
        row["ms_per_query"] = 1000 * elapsed
        if top["answerable"]:
            row["auroc"] = auroc(top["answerable"], top["unanswerable"])
            gate = config.GROUNDING_MIN_SCORE
            row["false_refusal"] = float(np.mean([s < gate for s in top["answerable"]]))
            row["false_answer"] = float(np.mean([s >= gate for s in top["unanswerable"]]))
        results[name] = row
        if name.endswith("(production)"):
            # The same ranking, with the entity grounding check applied after the score gate.
            gated = dict(row)
            refused = {t["id"] for t in tests if unknown_names(t["question"], vocabulary)}
            ans = [(t, s) for t, s in zip([t for t in tests if t["kind"] == "answerable"],
                                          top["answerable"], strict=True)]
            una = [(t, s) for t, s in zip([t for t in tests if t["kind"] != "answerable"],
                                          top["unanswerable"], strict=True)]
            gated["false_refusal"] = float(np.mean(
                [s < gate or t["id"] in refused for t, s in ans]))
            gated["false_answer"] = float(np.mean(
                [s >= gate and t["id"] not in refused for t, s in una]))
            results[name.replace("(production)", "+ entity check (production)")] = gated
            results[name] = {**row}
        print(f"{name:42s} R@5 {row['recall@5']:.3f}  nDCG@10 {row['ndcg@10']:.3f}  "
              f"{row['ms_per_query']:.0f} ms")

    # The un-gated row exists to show what the entity check adds; production is the gated one.
    results = {k.replace("rerank (production)", "rerank"): v for k, v in results.items()}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "retrieval.json").write_text(json.dumps(results, indent=2))
    (RESULTS / "retrieval.md").write_text(render(results, len(answerable), len(tests)))
    print((RESULTS / "retrieval.md").read_text())


def render(results: dict[str, dict], n_answerable: int, n_total: int) -> str:
    header = ("| System | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 | AUROC | False refusals | "
              "False answers | ms/query |")
    lines = [
        "# Retrieval benchmark",
        "",
        f"Generated by `python -m eval.retrieval_bench`. {n_answerable} answerable questions with a "
        f"gold fact each, {n_total - n_answerable} unanswerable. nDCG@10 is ± a bootstrap 95% "
        "interval. AUROC and the refusal rates use the top cross-encoder score, so they exist only "
        f"for reranked systems; refusals are at the production gate ({config.GROUNDING_MIN_SCORE}). "
        "The in-domain unanswerable questions were written about characters the corpus never "
        "mentions, so the entity check catching them is partly by construction: its independent "
        "measurement is the false-refusal rate on the answerable questions.",
        "",
        header,
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        cells = [
            name, f"{r['recall@1']:.3f}", f"{r['recall@5']:.3f}", f"{r['recall@10']:.3f}",
            f"{r['mrr@10']:.3f}", f"{r['ndcg@10']:.3f} ± {r['ndcg@10_ci']:.3f}",
            f"{r['auroc']:.3f}" if "auroc" in r else "–",
            f"{100 * r['false_refusal']:.1f}%" if "false_refusal" in r else "–",
            f"{100 * r['false_answer']:.1f}%" if "false_answer" in r else "–",
            f"{r['ms_per_query']:.0f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
