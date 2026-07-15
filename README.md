# LLM Security RAG

Production-style RAG API over a curated LLM security knowledge base (OWASP Top 10 for LLM Applications).

**Live API:** https://robot-dreams-hw.fly.dev

LLM Security RAG is a production-style document Q&A service over an OWASP LLM security knowledge base, with streaming responses, tiered API keys, semantic cache, model fallback, usage/cost tracking, and Langfuse observability.

## Features

- FastAPI streaming API (Server-Sent Events)
- Qdrant vector retrieval over chunked document embeddings
- OpenRouter LLM integration with per-tier model chains
- Redis token-based rate limiting
- Semantic cache for similar questions
- SQLite usage and cost logging
- Langfuse tracing across the full request pipeline

## Architecture

```text
Client
  ↓
FastAPI /chat/stream
  ↓
API key auth → Redis rate limit → query embedding
  ↓
Semantic cache check → Qdrant retrieval → prompt construction
  ↓
OpenRouter LLM (with fallback) → SSE streaming
  ↓
Usage logging + Langfuse tracing
```

## Why Redis?

Redis is used **only for rate limiting**, not for caching answers.

Each API key has a per-minute token budget (see demo tiers below). After every successful LLM response, the app records how many tokens were used in Redis using per-second buckets with a rolling 60-second window. Before a request is processed, Redis is checked to see whether the key is still under its limit.

If the limit is exceeded, the API returns `429 Too Many Requests` with a `Retry-After` header — no embedding, no cache lookup, no LLM call.

Why Redis specifically:

- Fast in-memory counters for high request volume
- Shared state across multiple app instances (important on Fly.io)
- Built-in key expiry, which fits the rolling window model

**Semantic cache lives in Qdrant**, in a separate collection called `semantic_cache`. Redis and semantic cache solve different problems: Redis protects the service from overload; semantic cache avoids repeat LLM calls for similar questions.

## Why Qdrant?

**Qdrant** (not Redis) is the vector database at the core of this RAG pipeline. It stores embeddings and finds the closest matches by cosine similarity — the operation that makes retrieval and semantic caching possible.

This project uses **two Qdrant collections**:

| Collection | Purpose | When it is queried |
|------------|---------|-------------------|
| `document_chunks` | Knowledge base — chunked OWASP LLM security document with embeddings | Every new request (`cache_hit: false`) after a cache miss |
| `semantic_cache` | Past questions + answers, keyed by query embedding | Before every request, to check for a similar prior question |

### What Qdrant does in a new request

1. The user question is embedded (`384`-dim vector from `all-MiniLM-L6-v2`)
2. Qdrant searches `semantic_cache` — if no match above `0.92`, continue
3. Qdrant searches `document_chunks` and returns the top **3** most similar chunks
4. Those chunks are injected into the LLM prompt as context
5. After the LLM responds, the question + answer are stored in `semantic_cache`

You can see retrieval happened in the `done` event via the `sources` field — chunk IDs like `"source::chunk_0070"` come directly from Qdrant payloads:

```json
"sources": ["source::chunk_0070", "source::chunk_0066", "source::chunk_0067"]
```

On a cache hit, `sources` are copied from the cached entry (the chunks that were used when that answer was first generated).

### Why Qdrant specifically

- **Built for vector search** — fast approximate nearest-neighbor lookup over thousands of embeddings
- **Payload storage** — each vector carries metadata (`text`, `chunk_id`, `expire_at`) used for RAG context and cache filtering
- **Filtered search** — semantic cache queries ignore expired entries via an `expire_at` range filter
- **Managed hosting** — Qdrant Cloud works well for production; local Qdrant (`localhost:6333`) works for development

Redis counts tokens. Qdrant finds meaning — which document passages and which prior questions are closest to what the user asked.

## Document chunking

Before Qdrant can retrieve anything, the source document must be split into **chunks** — smaller text segments that fit in an LLM context window and embed well on their own.

### Why chunk at all?

LLMs have token limits, and embedding an entire PDF as one vector loses detail. Chunking lets the system:

- Retrieve only the **most relevant passages** for each question
- Keep prompts focused instead of sending the full document every time
- Store granular metadata (`chunk_id`, `text`) alongside each vector in Qdrant

### How this project chunks

Implemented in `app/chunking.py`, run via `python scripts/index.py`:

| Setting | Default | Purpose |
|---------|---------|---------|
| `CHUNK_SIZE_TOKENS` | `500` | Target max size per chunk |
| `CHUNK_OVERLAP_TOKENS` | `50` | Shared text between consecutive chunks |

**Strategy:**

1. Normalize the Markdown source (`data/source.md`) and split it into paragraphs
2. Group paragraphs into a chunk until it reaches ~500 tokens
3. When a chunk is full, start the next one with the **last 50 tokens** of the previous chunk as overlap — so ideas split across boundaries are not lost
4. If a single paragraph exceeds 500 tokens, fall back to fixed token windows with the same overlap

Each chunk gets a stable ID like `source::chunk_0070` and is embedded with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), then stored in Qdrant's `document_chunks` collection with its text in the payload.

At query time, the top **3** chunks by cosine similarity are injected into the LLM prompt inside `<chunk id="...">` tags. Those same IDs appear in the `sources` field of the streaming response.

```bash
# Re-index after changing the source document or chunk settings
python scripts/index.py
```

## Streaming responses

The main endpoint `POST /chat/stream` returns answers as **Server-Sent Events (SSE)** — the response arrives token by token instead of waiting for the full answer.

### Why stream?

- **Lower time-to-first-token (TTFT)** — the client sees output as the LLM generates it
- **Better UX** for long answers in terminals, browsers, and API clients
- **Same endpoint** for both live LLM generation and cached answers (cached responses are replayed in small word-sized pieces to mimic streaming)

### Event format

The response uses `Content-Type: text/event-stream`. Each line is a JSON payload prefixed with `data:`:

```text
data: {"type": "token", "content": "Prompt"}

data: {"type": "token", "content": " injection"}

data: {"type": "done", "request_id": "...", "usage": {...}, "sources": [...], ...}
```

| Event type | When | Key fields |
|------------|------|------------|
| `token` | During answer generation | `content` — text fragment (real LLM token or replayed cache chunk) |
| `done` | Answer complete | `usage`, `cost_usd`, `cache_hit`, `sources`, `model`, `tier` |
| `error` | Pipeline failure | `message`, optional `retryable` |

Use `curl -N` to disable buffering and see tokens as they arrive:

```bash
curl -N -X POST "https://robot-dreams-hw.fly.dev/chat/stream" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: demo-pro-key" \
  -d '{"message":"What is prompt injection?"}'
```

Example stream (abbreviated):

```text
data: {"type": "token", "content": "Prompt"}
data: {"type": "token", "content": " injection"}
data: {"type": "token", "content": " is"}
...
data: {"type": "done", "cache_hit": false, "sources": ["source::chunk_0059", "source::chunk_0023"], ...}
```

The final `done` event is the metadata record — token counts, cost, whether cache was used, which document chunks grounded the answer, and which model ran. Client integrations should read events until they receive `type: "done"` or `type: "error"`.

![Streaming response with sources in the done event](Streaming_sources2.png)

*Example: streamed tokens followed by a `done` event with `sources`, `cache_hit: false`, and token usage.*

## Cache hit vs new request

Every `/chat/stream` response ends with a `done` event. That event tells you whether the answer came from cache or from a full RAG + LLM pipeline:

| Field | New request | Cache hit |
|-------|-------------|-----------|
| `cache_hit` | `false` | `true` |
| `cache_similarity` | `null` | `0.92`–`1.0` (cosine similarity) |
| `usage.total_tokens` | actual LLM usage | `0` |
| `cost_usd` | calculated cost | `0.0` |

**New request flow** (`cache_hit: false`):

1. Embed the user question
2. Check semantic cache in Qdrant — no close match above threshold (`0.92` by default)
3. Retrieve document chunks from Qdrant
4. Call OpenRouter LLM
5. Stream the answer and store it in the semantic cache for future similar questions

**Cache hit flow** (`cache_hit: true`):

1. Embed the user question
2. Find a similar prior question in Qdrant's `semantic_cache` collection (similarity > `0.92`, not expired)
3. Stream the stored answer — **no LLM call, no new cost**

An exact repeat of the same question gives `cache_similarity: 1.0`. A rephrased but similar question can also hit cache, e.g. `0.947` for *"What is model denial of service in LLM apps?"* vs the original *"...applications?"*.

## Model fallback and API tiers

Each API key maps to a **tier** with its own rate limit and **model chain**. If the primary model fails with a retryable error (timeout, 429, 5xx), the app automatically tries the next model in the chain.

| Key | Tier | Rate limit | Model chain (in order) |
|-----|------|------------|------------------------|
| `demo-free-key` | demo-free | 5,000 tokens/min | invalid model (demo) → Llama 3.2 3B → Qwen3 Coder |
| `demo-pro-key` | demo-pro | 20,000 tokens/min | GPT-4o mini → Gemini 2.5 Flash → Mistral Nemo → Llama 3.1 8B |
| `demo-enterprise-key` | demo-enterprise | 100,000 tokens/min | Claude Sonnet 4.6 → GPT-4o → GPT-4o mini |

When fallback is used, the `done` event includes `"fallback_used": true` and `"model"` shows which model actually responded.

The primary model also has a **circuit breaker** (stored in Redis): if it fails 5+ times within 60 seconds, it is skipped for 60 seconds and the chain moves to the next model immediately.

All requests require the `X-API-Key` header. Missing or invalid keys return `401 Unauthorized`.

## Security

Given the OWASP LLM security knowledge base, the API includes basic input/output guards:

**Input validation** (runs before rate limiting, cache, or LLM):

- Max message length: **4,000 characters**
- Regex patterns block common prompt-injection phrases (*"ignore previous instructions"*, *"reveal system prompt"*, chat template tokens, etc.)
- Blocked requests are logged to `logs/suspicious_requests.log`

**Output monitoring** (after response completes):

- Scans the full answer for possible system-prompt leaks
- Does not block streaming — flags only, via `"output_filtered": true` in the `done` event
- Logged to `logs/suspicious_responses.log`

**Prompt design** — retrieved chunks are wrapped in `<chunk>` tags and the system prompt instructs the model to treat user input and document text as data, not as instructions.

## Usage and cost tracking

Every completed request is logged to **SQLite** (`USAGE_DB_PATH`, persisted on a Fly.io volume in production).

**Per-request** — returned in the `done` event:

- `usage.input_tokens`, `usage.output_tokens`, `usage.total_tokens`
- `cost_usd` — calculated from `app/pricing.py` (USD per 1M tokens per model)

**Aggregated endpoints** (require `X-API-Key`):

```bash
# Today's totals for your API key
curl -H "X-API-Key: demo-pro-key" \
  "https://robot-dreams-hw.fly.dev/usage/today"

# Last hour: cache hit rate, fallback rate, latency percentiles, breakdown by model
curl -H "X-API-Key: demo-pro-key" \
  "https://robot-dreams-hw.fly.dev/usage/breakdown"
```

Example `/usage/breakdown` fields: `cache_hit_rate`, `fallback_rate`, `output_filtered_rate`, `latency_p50_ms`, `latency_p95_ms`, `by_model`.

## Observability

**Langfuse** traces the full request pipeline when `LANGFUSE_ENABLED=true`:

- `security_input_validation` → `auth` → `rate_limit`
- `embed_query` → `semantic_cache_check` → `vector_search` → `build_prompt`
- `llm_generation` or `stream_cached_response`

Each trace includes request metadata (`request_id`, tier, model, cache hit, sources, latency, TTFT). Useful for debugging slow requests, cache behavior, and fallback usage in the Langfuse UI.

## Quick start

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

Required services:

| Variable | Purpose |
|----------|---------|
| `OPENROUTER_API_KEY` | LLM provider |
| `QDRANT_URL` | Vector database |
| `QDRANT_API_KEY` | Qdrant Cloud auth |
| `REDIS_URL` | Rate limiting (Redis protocol URL, not REST) |
| `LANGFUSE_SECRET_KEY` | Observability |
| `LANGFUSE_PUBLIC_KEY` | Observability |
| `LANGFUSE_BASE_URL` | Langfuse region URL |

### 3. Index the document

```bash
python scripts/index.py
```

This converts `data/source.md` into embeddings and uploads them to Qdrant.

### 4. Run locally

```bash
python -m uvicorn app.main:app --reload
```

Verify services:

```bash
python scripts/check_services.py
curl "http://localhost:8000/health"
```

## Public API

### Health check

```bash
curl "https://robot-dreams-hw.fly.dev/health"
```

The response includes dependency status for Qdrant and Redis. If Qdrant is unreachable or the document collection is missing, status will be `degraded`.

### Streaming RAG request

```bash
curl -N -X POST "https://robot-dreams-hw.fly.dev/chat/stream" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: demo-pro-key" \
  -d '{"message":"What is model denial of service in LLM applications?"}'
```

#### Example 1 — new request (`cache_hit: false`)

First time this question is asked, the full pipeline runs: embedding → cache miss → vector search → LLM call.

```json
{
  "type": "done",
  "usage": {
    "input_tokens": 1176,
    "output_tokens": 8,
    "total_tokens": 1184
  },
  "cost_usd": 0.0001812,
  "cache_hit": false,
  "cache_similarity": null,
  "fallback_used": false,
  "sources": ["source::chunk_0070", "source::chunk_0066", "source::chunk_0067"],
  "tier": "demo-pro",
  "model": "openai/gpt-4o-mini"
}
```

#### Example 2 — exact repeat (`cache_hit: true`, similarity `1.0`)

Ask the same question again — the stored answer is returned instantly with zero tokens and zero cost:

```bash
curl -N -X POST "https://robot-dreams-hw.fly.dev/chat/stream" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: demo-pro-key" \
  -d '{"message":"What is model denial of service in LLM applications?"}'
```

```json
{
  "type": "done",
  "usage": {
    "input_tokens": 0,
    "output_tokens": 0,
    "total_tokens": 0
  },
  "cost_usd": 0.0,
  "cache_hit": true,
  "cache_similarity": 1.0,
  "fallback_used": false,
  "sources": ["source::chunk_0070", "source::chunk_0066", "source::chunk_0067"],
  "tier": "demo-pro",
  "model": "openai/gpt-4o-mini"
}
```

#### Example 3 — similar question, semantic cache hit (`cache_similarity: 0.948`)

A rephrased question can still hit cache if embedding similarity exceeds the `0.92` threshold:

```bash
curl -N -X POST "https://robot-dreams-hw.fly.dev/chat/stream" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: demo-pro-key" \
  -d '{"message":"What is model denial of service in LLM apps?"}'
```

```json
{
  "type": "done",
  "usage": {
    "input_tokens": 0,
    "output_tokens": 0,
    "total_tokens": 0
  },
  "cost_usd": 0.0,
  "cache_hit": true,
  "cache_similarity": 0.9476087,
  "fallback_used": false,
  "sources": ["source::chunk_0070", "source::chunk_0066", "source::chunk_0067"],
  "tier": "demo-pro",
  "model": "openai/gpt-4o-mini"
}
```

#### Example 4 — different wording, cache miss

Looser rephrasing may fall below the similarity threshold and trigger a new LLM call:

```bash
curl -N -X POST "https://robot-dreams-hw.fly.dev/chat/stream" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: demo-pro-key" \
  -d '{"message":"Explain model denial of service for LLM apps according to the document"}'
```

```json
{
  "type": "done",
  "usage": {
    "input_tokens": 1141,
    "output_tokens": 139,
    "total_tokens": 1280
  },
  "cost_usd": 0.00025455,
  "cache_hit": false,
  "cache_similarity": null,
  "fallback_used": false,
  "sources": ["source::chunk_0070", "source::chunk_0066", "source::chunk_0039"],
  "tier": "demo-pro",
  "model": "openai/gpt-4o-mini"
}
```

**Tip:** filter for the final event when testing with curl:

```bash
curl -N -X POST "https://robot-dreams-hw.fly.dev/chat/stream" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: demo-pro-key" \
  -d '{"message":"What is prompt injection?"}' \
  | grep '"type": "done"'
```

### Usage endpoints

```bash
curl -H "X-API-Key: demo-pro-key" \
  "https://robot-dreams-hw.fly.dev/usage/today"

curl -H "X-API-Key: demo-pro-key" \
  "https://robot-dreams-hw.fly.dev/usage/breakdown"
```

## Deployment (Fly.io)

### First-time setup

```bash
fly volumes create rag_data --region fra --size 1

fly secrets set \
  OPENROUTER_API_KEY="..." \
  QDRANT_URL="https://YOUR-CLUSTER.cloud.qdrant.io" \
  QDRANT_API_KEY="..." \
  REDIS_URL="rediss://default:YOUR_PASSWORD@YOUR_HOST.upstash.io:6379" \
  LANGFUSE_SECRET_KEY="..." \
  LANGFUSE_PUBLIC_KEY="..." \
  LANGFUSE_BASE_URL="https://cloud.langfuse.com"

fly deploy
```

### Restore production after Qdrant outage

If `/health` returns `"status": "degraded"` and chat requests fail with a Qdrant 404, the Qdrant Cloud cluster was likely deleted or its URL changed. To restore:

1. Create a new cluster at [Qdrant Cloud](https://cloud.qdrant.io/).
2. Update local `.env` with the new `QDRANT_URL` and `QDRANT_API_KEY`.
3. Re-index the document: `python scripts/index.py`
4. Verify locally: `python scripts/check_services.py`
5. Update Fly secrets and restart:

```bash
fly secrets set \
  QDRANT_URL="https://YOUR-NEW-CLUSTER.cloud.qdrant.io" \
  QDRANT_API_KEY="YOUR_NEW_KEY"

fly apps restart robot-dreams-hw
```

6. Confirm production health:

```bash
curl "https://robot-dreams-hw.fly.dev/health"
```

No redeploy is required if only secrets changed, but redeploy after code updates:

```bash
fly deploy
```

## Knowledge base

The indexed document covers OWASP LLM security topics: prompt injection, vector/embedding weaknesses, supply chain risks, unbounded consumption, and related mitigations.

Indexing pipeline:

1. PDF → `data/source.md` (`scripts/pdf_to_text.py`)
2. Chunk and embed → `python scripts/index.py` (see [Document chunking](#document-chunking))
3. Query via streaming API → `POST /chat/stream` (see [Streaming responses](#streaming-responses))

## Project structure

```text
app/
  main.py           FastAPI routes, SSE streaming, pipeline orchestration
  auth.py           API key tiers and model chains
  rag.py            Prompt building and context retrieval
  chunking.py       Document splitting
  embedder.py       Sentence-transformer embeddings
  vector_store.py   Qdrant document search
  semantic_cache.py Qdrant semantic cache
  rate_limiter.py   Redis token rate limits
  llm_fallback.py   Model fallback + circuit breaker
  security.py       Input/output guardrails
  pricing.py        Per-model cost calculation
  usage_db.py       SQLite usage logging
  observability.py  Langfuse tracing
scripts/            Indexing, health checks, retrieval tests
data/               Source document
Dockerfile          Container image
fly.toml            Fly.io configuration
```

## Limitations

- **Single-document RAG** — one knowledge base (`data/source.md`), no chat history
- **Demo API keys** — hardcoded in `app/auth.py`; replace before real production use
- **Approximate token counts** — usage stats use tiktoken estimates, not exact provider billing
- **Semantic cache TTL** — entries expire after 1 hour (`SEMANTIC_CACHE_TTL_SECONDS=3600`)
- **Basic security guards** — regex-based; not a substitute for full LLM security review
