"""retrieve(): hybrid fusion, the reranker shortlist, both grounding gates and their metrics.

The models and the vector store are replaced by fakes whose outputs the test chooses, so this checks
LoreMind's own logic (RRF, the shortlist cut, the score and entity gates, context filtering, the
refusal metrics) without downloading anything. fastembed, qdrant-client and rank-bm25 are stubbed at
import time when they are not installed, as in CI.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import types

import numpy as np
import pytest
from prometheus_client import REGISTRY


def _stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module


if importlib.util.find_spec("fastembed") is None:
    _stub("fastembed", TextEmbedding=object)
    _stub("fastembed.rerank")
    _stub("fastembed.rerank.cross_encoder", TextCrossEncoder=object)
if importlib.util.find_spec("qdrant_client") is None:
    _stub("qdrant_client", QdrantClient=object)
    _stub("qdrant_client.models", Distance=object, PointStruct=object, VectorParams=object)
if importlib.util.find_spec("rank_bm25") is None:
    _stub("rank_bm25", BM25Okapi=object)

from backend import config, retrieval  # noqa: E402
from backend.corpus import Chunk  # noqa: E402
from backend.grounding import vocabulary  # noqa: E402

CHUNKS = [
    Chunk(text="[YODA] Yoda trained Jedi for eight hundred years.", section="YODA", index=0),
    Chunk(text="[YODA] Yoda lived in exile on Dagobah.", section="YODA", index=1),
    Chunk(text="[VADER] Darth Vader was once Anakin Skywalker.", section="VADER", index=2),
    Chunk(text="[DROIDS] R2-D2 and C-3PO served the Skywalker family.", section="DROIDS", index=3),
    Chunk(text="[ENDOR] The Battle of Endor destroyed the second Death Star.", section="ENDOR", index=4),
]


class Hit:
    def __init__(self, payload):
        self.payload = payload


class FakeClient:
    def __init__(self, dense):
        self.dense = dense  # chunk indices in dense-rank order

    def query_points(self, **kwargs):
        hits = [Hit({retrieval._FINGERPRINT_KEY: "fp"})]  # the sentinel point must be skipped
        hits += [Hit({"index": i}) for i in self.dense]
        hits.append(Hit({"index": 99}))  # an out-of-range payload must be ignored
        return types.SimpleNamespace(points=hits[: kwargs["limit"] + 2])


class FakeBM25:
    def __init__(self, scores):
        self.scores = np.array(scores, dtype=float)

    def get_scores(self, tokens):
        return self.scores


class FakeReranker:
    """Scores by chunk index, and records what it was asked to rank."""

    def __init__(self, scores):
        self.scores = scores
        self.seen = []

    def rerank(self, query, texts):
        self.seen.append(list(texts))
        return [self.scores[next(c.index for c in CHUNKS if c.text == t)] for t in texts]


def make(dense, bm25, rerank):
    r = object.__new__(retrieval.Retriever)
    r._lock = threading.Lock()
    r.chunks = CHUNKS
    r.vocabulary = vocabulary(" ".join(c.text for c in CHUNKS))
    r._bm25 = FakeBM25(bm25)
    r.client = FakeClient(dense)
    r.reranker = FakeReranker(rerank)
    r._embed_query = lambda q: [0.0]
    return r


def sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    for key, value in dict(SEMANTIC_TOP_K=12, BM25_TOP_K=12, RERANK_CANDIDATES=8, FINAL_TOP_K=5,
                           RRF_K=60, GROUNDING_MIN_SCORE=-2.0, CONTEXT_MIN_SCORE=-6.0,
                           ENTITY_GROUNDING=True).items():
        monkeypatch.setattr(config, key, value)


GOOD = {0: 8.0, 1: 3.0, 2: -9.0, 3: -9.0, 4: -9.0}


def test_rrf_puts_agreement_first_and_skips_sentinels_and_bad_payloads():
    # chunk 1 is 2nd in both lists; 0 is 1st dense only, 4 is 1st BM25 only. Agreement should win.
    r = make(dense=[0, 1], bm25=[0, 0.5, 0, 0, 1.0], rerank=GOOD)
    r.retrieve("Who is Yoda?")
    assert r.reranker.seen[0][0] == CHUNKS[1].text
    assert set(r.reranker.seen[0]) == {CHUNKS[i].text for i in (0, 1, 4)}


def test_zero_bm25_scores_are_not_candidates():
    r = make(dense=[], bm25=[0, 0, 2.0, 0, 0], rerank=GOOD)
    r.retrieve("Who is Vader?")
    assert r.reranker.seen[0] == [CHUNKS[2].text]


def test_only_the_rrf_shortlist_reaches_the_reranker(monkeypatch):
    monkeypatch.setattr(config, "RERANK_CANDIDATES", 2)
    r = make(dense=[0, 1, 2, 3, 4], bm25=[1, 1, 1, 1, 1], rerank=GOOD)
    r.retrieve("Who is Yoda?")
    assert len(r.reranker.seen[0]) == 2


def test_grounded_answer_keeps_supporting_passages_and_drops_irrelevant_ones():
    before = sample("loremind_retrieval_seconds_count")
    context, sources, grounded = make(dense=[0, 1, 2], bm25=[1, 1, 1, 0, 0], rerank=GOOD).retrieve("Who is Yoda?")
    assert grounded
    assert [s["section"] for s in sources] == ["YODA", "YODA"]  # -9.0 is below CONTEXT_MIN_SCORE
    assert sources[0] == {"text": CHUNKS[0].text, "section": "YODA", "score": 8.0}
    assert context == f"- {CHUNKS[0].text}\n\n- {CHUNKS[1].text}"
    assert sample("loremind_retrieval_seconds_count") == before + 1


def test_final_top_k_caps_the_sources(monkeypatch):
    monkeypatch.setattr(config, "FINAL_TOP_K", 1)
    _, sources, _ = make(dense=[0, 1], bm25=[1, 1, 0, 0, 0], rerank=GOOD).retrieve("Who is Yoda?")
    assert len(sources) == 1


def test_low_reranker_score_is_refused_and_counted():
    before = sample("loremind_refusals_total", reason="score")
    scores = sample("loremind_rerank_best_score_count")
    _, sources, grounded = make(dense=[2], bm25=[0, 0, 1, 0, 0],
                                rerank={**GOOD, 2: -7.5}).retrieve("Who painted the Mona Lisa?")
    assert not grounded
    assert len(sources) == 1, "the best passage is kept even when every score is below the context bar"
    assert sample("loremind_refusals_total", reason="score") == before + 1
    assert sample("loremind_rerank_best_score_count") == scores + 1


def test_unknown_name_is_refused_even_with_a_strong_passage():
    before = sample("loremind_refusals_total", reason="entity")
    _, _, grounded = make(dense=[3], bm25=[0, 0, 0, 1, 0], rerank={**GOOD, 3: 6.0}).retrieve(
        "What kind of droid is IG-88?")
    assert not grounded
    assert sample("loremind_refusals_total", reason="entity") == before + 1


def test_entity_gate_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(config, "ENTITY_GROUNDING", False)
    _, _, grounded = make(dense=[3], bm25=[0, 0, 0, 1, 0], rerank={**GOOD, 3: 6.0}).retrieve(
        "What kind of droid is IG-88?")
    assert grounded


def test_no_candidates_at_all_is_refused_without_reranking():
    before = sample("loremind_refusals_total", reason="no_candidates")
    r = make(dense=[], bm25=[0, 0, 0, 0, 0], rerank=GOOD)
    assert r.retrieve("zzz") == ("", [], False)
    assert r.reranker.seen == []
    assert sample("loremind_refusals_total", reason="no_candidates") == before + 1
