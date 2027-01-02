# LoreMind

[![live demo](https://img.shields.io/badge/live_demo-loremind.onrender.com-e3b341)](https://loremind.onrender.com)
[![tests](https://github.com/Suhas29wasnotavailable/loremind/actions/workflows/tests.yml/badge.svg)](https://github.com/Suhas29wasnotavailable/loremind/actions/workflows/tests.yml)

A Star Wars lore engine: hybrid retrieval (dense + BM25, cross-encoder reranked)
over a curated corpus, answered in the voice of a galactic archive and rendered
as an opening crawl.

**[▶ Try it live](https://loremind.onrender.com)**: ask a question about Star Wars lore. It runs on Render's
free tier, so the first request after a quiet spell takes about 30 seconds while the server wakes up.

**Measured, not asserted.** A 178-question benchmark ([`eval/`](eval/)) scores
ten retrieval designs and the full answer pipeline:

| | Before | Now |
|---|---|---|
| Retrieval nDCG@10 | 0.898 | **0.912** |
| Recall@5 (gold passage in the top 5) | 0.944 | **0.972** |
| Unanswerable questions answered anyway | 14.7% | **0%** |
| Answerable questions refused | 1.4% | 1.4% |
| End-to-end answers correct (LLM-judged, 40 sampled) | – | 37 / 40 |

```
frontend/            index.html + js/app.js — no build step
backend/
  config.py          all settings; the single source of truth
  corpus.py          the one chunking implementation
  retrieval.py       embed + BM25 + rerank + grounding gate
  llm.py             generation providers (ollama | groq)
  ingest.py          python -m backend.ingest
  generation/        prompt construction
  api/main.py        FastAPI; also serves the frontend
  data/              starwars_lore.txt
calibrate.py         choose the grounding threshold from data
compare_backends.py  torch-vs-ONNX equivalence check
regression_test.py   asserts the audited failures stay fixed (needs the server)
tests/               pytest suite, offline; runs in CI
render.yaml          Render Blueprint for one-click deploy
```

## Run it locally

```bash
python -m venv venv && source venv/bin/activate
pip install -r backend/requirements.txt

# generation on this machine (needs `ollama pull llama3`)
uvicorn backend.api.main:app --reload --port 8000
```

Open <http://127.0.0.1:8000>. The API serves the frontend, so there is no second
server and no CORS to configure.

On first start the app downloads two small models (~150MB) and builds the vector
index. Both are cached afterwards.

To run generation off-device instead — recommended on a laptop, since an 8B model
will peg the GPU — put a free [Groq](https://console.groq.com/keys) key in `.env`:

```bash
cp .env.example .env
# LOREMIND_LLM_PROVIDER=groq
# GROQ_API_KEY=gsk_...
```

Check everything is wired up:

```bash
curl -s localhost:8000/health | python -m json.tool
```

## Deploy

The container serves API + frontend on one port and needs no GPU, no Qdrant
server and no Ollama. Models and the vector index are baked into the image, so a
cold start does not download anything.

```bash
docker build -t loremind .
docker run -p 7860:7860 -e GROQ_API_KEY=gsk_... loremind
# -> http://localhost:7860
```

Measured on the built image:

| | |
|---|---|
| image size | 849MB |
| cold start to serving | 2s (models and index are baked in) |
| idle RSS | 340MB |
| peak RSS, 6 concurrent under a 512MB cap | 450MB, no OOM |
| query latency | ~1.5s |

### Render (free plan, signs in with GitHub)

`render.yaml` is a Blueprint, so Render configures itself from the repo.

1. Get a free Groq key: <https://console.groq.com/keys>
2. <https://render.com> → **Sign in with GitHub** (no separate account, no card)
3. **New → Blueprint** → select this repo → Apply
4. Render prompts for `GROQ_API_KEY` (declared `sync: false`, so it is never
   committed). Paste it.

The free plan sleeps after 15 minutes idle; the next request pays a cold start.

### Hugging Face Spaces (free CPU tier)

A better fit if you have an account — 2 vCPU and 16GB RAM, and it sleeps only
after 48 hours rather than 15 minutes.

1. Create a **Docker** Space: <https://huggingface.co/new-space>
2. **Settings → Variables and secrets** → add secret `GROQ_API_KEY`
3. Push:

```bash
hf auth login                                   # needs a write token
git remote add space https://huggingface.co/spaces/<user>/loremind
git push space main
```

The Space's root `README.md` must carry the YAML front-matter from
`README-hf.md` (`sdk: docker`, `app_port: 7860`) or the build is ignored.

### Before exposing it publicly

| Setting | Default | Change to |
|---|---|---|
| `LOREMIND_CORS_ORIGINS` | `*` | your own origin |
| `LOREMIND_TRUST_PROXY_HEADERS` | `0` | `1` behind Spaces/Fly/Render, so rate limiting sees the real client IP rather than the proxy's |
| `LOREMIND_TRUSTED_PROXY_HOPS` | `1` | the number of proxies that append to `X-Forwarded-For`. Check `/whoami` after deploying — if `source` is not `cf-connecting-ip`, this must match reality or the limiter attributes requests to the wrong address |
| `LOREMIND_IPV6_RATE_LIMIT_PREFIX` | `64` | IPv6 clients share one rate-limit bucket per network of this size, since one subscriber normally holds a whole /64. `/whoami` shows the key as `rate_limit_key` |
| `LOREMIND_RATE_LIMIT_PER_MINUTE` | `12` | lower if the Groq free quota is a concern |
| `LOREMIND_METRICS_TOKEN` | empty (open) | a secret, so `/metrics` needs `Authorization: Bearer <token>` |

## Observability

**Metrics.** `GET /metrics` serves Prometheus text. Alongside request rate, latency and status per
route template, it tracks the failures a RAG service has that never show up as an HTTP error:

| Metric | Why it is there |
|---|---|
| `loremind_queries_total{outcome}` | answered / refused / llm_error / error / rate_limited / cancelled. A refusal rate that creeps up means the corpus, index or gate changed |
| `loremind_refusals_total{reason}` | which gate refused: reranker `score`, unknown `entity`, or `no_candidates` |
| `loremind_rerank_best_score` | the distribution the grounding gate thresholds. Calibration put answerable questions at 2.5..9.7 and unanswerable ones at −6.7..−11.2; scores drifting into that gap are the early warning that the threshold has stopped separating them |
| `loremind_time_to_first_token_seconds` | the latency a user actually perceives on a streamed answer. Request duration is measured to the last byte and hides it |
| `loremind_retrieval_seconds`, `loremind_generation_seconds` | where a slow answer spent its time |
| `loremind_inflight_queries`, `loremind_generated_chunks_total` | saturation against `LOREMIND_MAX_CONCURRENT`, and provider throughput |
| `loremind_build_info` | provider and model names, to line a regression up with a config change |

Route labels are path templates, so unknown paths can't create new series, and scrapes of `/metrics`
aren't counted.

**Logs.** With `LOREMIND_LOG_FORMAT=json` (the container default), each line is one JSON object.
Every line logged while handling a request carries its `request_id`, including lines logged from
inside the streamed body. The id is taken from `X-Request-ID` if the caller sent a plain one, minted
otherwise, and returned in the response header. Each request also gets an access line with `route`,
`status` and `duration_ms`, and each query an `outcome` line. Query text is logged only truncated,
and client addresses aren't logged at all.

```bash
curl -s localhost:8000/metrics | grep loremind_queries_total
```

## Design notes

**One place decides the embedding model.** Ingestion and querying previously
named different models. Both were 384-dimensional, so Qdrant accepted the
mismatched vectors without error and returned effectively random neighbours —
"Tell me about the Death Star" retrieved Han Solo, Yoda and Ahsoka. Both paths
now read `config.EMBED_MODEL`, and the index stores a fingerprint of the model
and chunking settings that is verified at startup, so a stale index fails loudly
instead of degrading silently.

**Chunking keeps section context and drops the banners.** The corpus is
`# SECTION` headers over one-fact-per-line prose. Splitting on blank lines made
every ASCII banner its own chunk — half the index was `# ===== # THE FORCE
# =====`, which embeds strongly against topical queries while carrying no
information. Chunks are now overlapping 6-line windows prefixed with their
section, and BM25 and the vector store index the identical list.

**Retrieval failure is handled before generation.** The cross-encoder already
scores relevance; nothing used to read it. Calibrated over 22 answerable and 10
unanswerable questions, answerable queries score 2.5–9.7 and unanswerable ones
−6.7 to −11.2, so the gate sits at the midpoint (−2.0). Below it, no generation
call is made at all. Previously the model received irrelevant context and
invented — asked about Thrawn, whose entire corpus presence is one sentence, it
produced paragraphs on Chiss civilisation and a battle with Poe Dameron. Re-run
`calibrate.py` after changing the corpus or either model.

**The prompt separates voice from fact.** It used to ask for "emotional depth,
character motivations, consequences of events" *and* "use ONLY the information
provided". Those conflict when the context is a handful of terse facts, and the
model resolved the conflict by inventing. Embellishment is now explicitly scoped
to tone. The instructions and the question also sit *after* the fragments,
because context windows truncate from the left — with the old ordering a long
query silently evicted the persona and the grounding rules.

**Streaming does something.** Tokens were accumulated and nothing rendered until
the stream closed, so the user watched an empty starfield for the whole
generation. Tokens now drive a live transmission panel; the crawl starts when the
text is complete, because a constant-speed crawl genuinely needs the full text.
Short answers are shown statically rather than crawled for 45 seconds.

**Sources are shown.** They were computed, streamed and discarded, which made
answers impossible for a reader to check.

**Client identity comes only from headers a proxy vouches for.** `X-Forwarded-For`
is a list whose left-hand side is whatever the caller sent; each trusted proxy
appends the peer it actually saw on the right. Reading index 0 — the obvious
implementation, and the one deployed first — reads attacker-supplied data: ten
concurrent requests with ten forged values all succeeded against a limiter that
allows five. `CF-Connecting-IP` is preferred because Cloudflare overwrites it and
rejects client attempts to set it (verified: forging it returns 403 before the
request reaches the app), falling back to indexing `X-Forwarded-For` from the
right. `/whoami` reports which header was used, because getting this wrong is
silent — the limiter keeps returning 429s, just for the wrong identity.

**Retrieval runs on ONNX, not PyTorch.** Same two model weights, via `fastembed`.
Verified equivalent before switching: query embeddings agree with the
sentence-transformers versions to cosine 0.999998, and cross-encoder logits agree
to three decimals across the calibration set, so the grounding threshold did not
need recalibrating (`compare_backends.py`). Dropping torch took the image from
3.6GB to 849MB and cold start from ~30s to 2s, which is what makes a 512MB free
tier viable.

**Embedded Qdrant takes an exclusive directory lock.** Only one process may use
it at a time, which is why the container runs a single uvicorn worker and why
reindexing requires stopping the server. Set `LOREMIND_QDRANT_URL` to use a
Qdrant server if you ever need concurrent accessors.

## Evaluation

```bash
python -m eval.build_testset     # the test set (committed; rebuilding needs ollama)
python -m eval.retrieval_bench   # -> eval/results/retrieval.md
python -m eval.answer_eval       # -> eval/results/answers.md (stop the server first)
```

Every LLM call in the evaluation is cached in `eval/cache/llm_cache.json`, which is
committed, so the published numbers reproduce exactly without a model installed.

**The test set** ([`eval/data/testset.jsonl`](eval/data/testset.jsonl)) has three
parts. 144 answerable questions were generated by the local model from facts
sampled across all 26 sections. Each was kept only if it shares no four-word run
with its fact (so it tests retrieval, not string matching) and the model confirms
the fact answers it; 274 of 418 were discarded. Gold labels are the fact lines,
so they survive any change to chunking. 24 in-domain unanswerable questions are
hand-written about characters the corpus never mentions, and 10 are off-topic.

**What the [retrieval benchmark](eval/results/retrieval.md) found:**

- **The tokenizer was the biggest single problem.** BM25 tokenised with
  `str.split()`, so "Vader?" never matched "Vader". A word tokenizer with
  stopwords takes BM25 alone from nDCG 0.688 to 0.819 and lifts end-to-end
  Recall@5 from 0.944 to 0.972. Now in production.
- **The reranker is worth its 100 ms**: Recall@1 0.70 → 0.84 over hybrid
  fusion alone.
- **Two popular techniques did not help here.** Contextual chunk headers
  (an LLM sentence situating each chunk; Anthropic, 2024) scored *lower*
  (0.883): chunks already carry their section name, and the 8B model's
  summaries add noise. HyDE (embedding a hypothetical answer) matched the
  baseline at 30× the latency. Both stay in the benchmark as measured
  negatives.
- **1-bit quantisation of the embeddings is nearly free** (nDCG 0.800 →
  0.795, 32× less memory), so it is the scaling path if the corpus grows.
- **The grounding gate let through 15% of unanswerable questions**, all of the
  same shape: they named a character the archive never mentions (Jyn Erso,
  IG-88, Porkins), and the cross-encoder scored on-topic passages about
  *similar* things highly. [`backend/grounding.py`](backend/grounding.py) now
  refuses a question that names something absent from the corpus vocabulary:
  false answers 14.7% → 0%, at no cost in false refusals. (The in-domain
  unanswerable set was written about absent names, so catching them is partly
  by construction. The independent measurement is the zero added false refusals
  across 144 answerable questions.)

**The [answer evaluation](eval/results/answers.md)** runs the real pipeline and
an LLM judge with RAGAS-style claim decomposition. It also audits the judge: of
the 80 claims the 8B judge called unsupported, 36 appear word for word in the
retrieved fragments, so they are judge errors by construction. Faithfulness is
0.736 as judged and 0.858 after removing provable errors. That gap is the
reason correctness and refusal counts are the headline numbers.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                      # 100 offline tests, under 2 seconds
pytest --cov                # with coverage; fails below the floor in .coveragerc
```

The pytest suite needs no models, no vector store and no API key, and runs in CI on every push and
pull request (`.github/workflows/tests.yml`, Python 3.11 and 3.12, plus a Ruff error check). CI also measures line and branch coverage
and fails below 80% (about 83% when the gate was added; scripts that need the real models are omitted).
The per-file report is on each run's summary page:

| File | Covers |
|------|--------|
| `tests/test_corpus.py` | banner handling, sliding-window chunking, the BM25 tokenizer |
| `tests/test_grounding.py` | entity-gate name extraction, plurals, known vs. unknown names on the real corpus |
| `tests/test_ratelimit.py` | token bucket burst, refill, cap and LRU eviction, on a fake clock |
| `tests/test_api.py` | SSE framing, query validation, 413/422/429 paths, X-Forwarded-For anti-spoofing |
| `tests/test_retrieval.py` | `retrieve()` against fake models: RRF fusion and agreement, the reranker shortlist cut, the score and entity gates, context filtering, refusal-reason and latency metrics |
| `tests/test_observability.py` | `/metrics` content and auth, outcome/TTFT counters, label cardinality, request ids through streamed bodies, the JSON log format |
| `tests/test_llm_groq.py` | the Groq client against `mock_groq.py`: streaming quirks, bad key, unreachable host |
| `tests/test_llm_ollama.py` | the Ollama client via `httpx.MockTransport`, provider switch, health probes, and the pipeline skipping generation for ungrounded queries |

The Groq tests matter because the deployed configuration uses Groq while local development uses
Ollama — without them, a bug in the Groq client would only appear in production. The API tests
pin the proxy-header fix: reintroducing the left-most-entry read fails three of them.

Lint settings live in `ruff.toml`, so CI, editors and the hooks agree. To run the same checks
before they reach CI:

```bash
pip install pre-commit && pre-commit install --hook-type pre-commit --hook-type pre-push
```

Commits run ruff plus whitespace, YAML, merge-marker and private-key checks; pushes run the offline
suite. The corpus and evaluation data are excluded, since their bytes are data.

The checks that need the real models stay as scripts:

```bash
python regression_test.py   # 19 checks; needs the server running
python calibrate.py         # grounding-threshold separation report
```
