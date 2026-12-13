# 🏗️ Medical Chatbot Architecture

This document describes the system **as implemented and reviewed** (see `REVIEW.md`
for the list of fixes that shaped it). The previously documented design
(`RetrievalQA`, Bootstrap/jQuery frontend, unused API key) no longer matches the
code and was updated accordingly.

## System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         USER INTERFACE                          │
│   Web Browser / Mobile (responsive)                            │
│   • templates/chat.html  — vanilla JS (fetch, localStorage)    │
│   • static/style.css      — styling (no jQuery / Bootstrap)    │
│   • chatbot.py            — alternative Streamlit UI            │
└─────────────────────────────┬───────────────────────────────────┘
                              │  JSON over HTTP (fetch)
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    FLASK WEB SERVER — app.py                     │
│   GET  /                   render chat page                     │
│   GET  /api/check-status   { models_loaded, error }             │
│   POST /api/chat           { answer, sources[] }                │
│   POST /api/reload-models  rebuild chain (localhost only)        │
│                                                                 │
│   Lazy, thread-safe chain construction via get_chain():         │
│   models are built on first request, never at import time.      │
└─────────────────────────────┬───────────────────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                 LANGCHAIN ORCHESTRATION — LCEL                   │
│   create_retrieval_chain                                       │
│   ┌───────────────────┐     ┌──────────────────────────────┐   │
│   │ Retriever         │ →   │ create_stuff_documents_chain  │   │
│   │ (FAISS, k=3)      │     │ (PROMPT_TEMPLATE  +  LLM)     │   │
│   └───────────────────┘     └──────────────────────────────┘   │
│   query: {"input": ...}  →  {"answer", "context"[docs]}         │
└──────────┬──────────────────────────────┬───────────────────────┘
           ▼                              ▼
┌─────────────────────┐        ┌──────────────────────────┐
│  Vector Store       │        │  Language Model           │
│  • FAISS flat index │        │  • Llama-2-7B-Chat       │
│  • 384-d embeddings │        │  • GGML Q4_0 (~4 GB)     │
│  • L2 similarity    │        │  • CTransformers runtime │
│  • all-MiniLM-L6-v2 │        │  • 2048 ctx, 512 output  │
└─────────┬───────────┘        └──────────────────────────┘
          ▼
┌─────────────────────┐
│  Document Store     │
│  data/*.pdf         │
│  → chunks of 500    │
│    chars, 50 overlap│
└─────────────────────┘
```

## Component Breakdown

### 1. Frontend Layer
**Technologies:** HTML5, CSS3, vanilla JavaScript (`fetch`, `localStorage`) — no
jQuery, no Bootstrap.

**Files:**
- `templates/chat.html` — markup + chat logic
- `static/style.css` — all styling and animations

**Responsibilities:**
- Render the chat interface (bubbles, avatars, source cards, status pill)
- Capture input (Enter to send, Shift+Enter for newline, 2 000-char cap)
- Show a typing indicator while waiting for the answer
- Persist chat history in `localStorage` ("New chat" clears it)
- Poll `/api/check-status` on load and disable the composer when models are missing

**Flow:**
```
User types message → JS captures input → fetch POST /api/chat →
user bubble rendered → typing indicator shown → response received →
answer + source cards rendered → auto-scroll
```

All model output is inserted with `textContent`, never `innerHTML`, so answers
cannot inject markup into the page.

### 2. Backend Layer (Flask)
**Technologies:** Flask 3.x, Python 3.10–3.12.

**Files:**
- `app.py` — main Flask application

**Endpoints:**

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Serve the chat page |
| `/api/chat` | POST | Process a chat message (≤ 2 000 chars, valid JSON object) |
| `/api/check-status` | GET | Report whether models loaded, plus init error |
| `/api/reload-models` | POST | Rebuild the chain — **requests from `127.0.0.1`/`::1` only** |

**Responsibilities:**
- Routing and JSON validation (`get_json(silent=True)` + `isinstance(dict)`)
- Lazy, thread-safe model construction (`get_chain()` + `threading.Lock`)
- Generic error messages to clients; details stay in server logs
- Timestamped logging via `logging.basicConfig` / `app.logger`
- Serving `static/style.css` through Flask's static route

### 3. LangChain Layer
**Technologies:** LangChain 0.3.x (LCEL); the deprecated `RetrievalQA` /
`langchain.chains` imports were replaced because they are removed in LangChain 1.x.

```python
prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "input"])
qa_chain = create_retrieval_chain(
    vectorstore.as_retriever(search_kwargs={"k": 3}),
    create_stuff_documents_chain(llm, prompt),
)
response = qa_chain.invoke({"input": question})   # → {"answer": ..., "context": [docs]}
```

**Responsibilities:**
- Retrieve the top-3 similar chunks (retriever)
- Fill `PROMPT_TEMPLATE` (`{context}` / `{input}` — the LCEL variable contract)
- Generate the answer and return the retrieved documents as sources

### 4. Storage Layer

#### Vector Store (FAISS)
**Files:**
- `vectorstore/medical_faiss/index.faiss` — vector index
- `vectorstore/medical_faiss/index.pkl` — document metadata

**Configuration:**
```python
dimension = 384                 # embedding size (all-MiniLM-L6-v2)
metric = "L2"                   # LangChain FAISS default (Euclidean)
k = 3                           # top-3 chunks per query
```

**Operations:**
- Flat-index similarity search, k-nearest neighbours
- Loaded with `FAISS.load_local(..., allow_dangerous_deserialization=True)` —
  only ever load an index you built yourself

#### Document Store
**Files:** `data/*.pdf` — source documents

**Processing pipeline:**
```
PDF → PyPDFLoader → Document objects →
RecursiveCharacterTextSplitter (500 chars, 50 overlap) →
HuggingFaceEmbeddings → FAISS index
```

The overlap was raised from 20 to 50 characters so that context spanning a chunk
boundary is not lost.

### 5. Model Layer

#### Embeddings
**Model:** `sentence-transformers/all-MiniLM-L6-v2`
- Dimension: 384 · Max sequence: 256 tokens · ~90 MB · CPU

#### Language Model
**Model:** Llama-2-7B-Chat (GGML Q4_0 quantised)
- Parameters: 7 B · Size: ~4 GB · Context: 2 048 tokens
- Max output: 512 tokens · Temperature: 0.5 · Runtime: CTransformers

### 6. Helper Layer
**Files:**
- `src/helper.py` — `load_pdf()`, `text_split()`, `download_hugging_face_embeddings()`
- `src/prompt.py` — the single prompt template shared by both UIs

Helper functions **raise** on failure (paths, model loading) instead of
returning `[]` / `None`, so the real error surfaces at the point of use.

### 7. Test Layer
**Files:** `tests/` (25 tests, `pytest -q`)

| Module | Covers |
|---|---|
| `test_helper.py` | chunk sizes, overlap, metadata, PDF loading errors |
| `test_prompt.py` | prompt exposes exactly `{context}` / `{input}` |
| `test_chain.py` | a real LCEL chain build with fake retriever + LLM |
| `test_app.py` | every route: validation, sources, error hiding, 403/503 paths, static CSS |

## Data Flow

### Query Processing

```
1. User input (≤ 2000 chars, checked client- and server-side)
2. fetch POST /api/chat
3. Flask validates JSON body and message
4. get_chain() — built once, reused (thread-safe)
5. Retriever queries FAISS (top-3 chunks)
6. PROMPT_TEMPLATE filled with context + question
7. LLM inference (CTransformers)
8. Answer + up to 3 sources {source, page, excerpt}
9. JSON response → bubbles + source cards rendered
```

### Indexing

```
store_index.py → load data/*.pdf → split (500/50) →
embed (all-MiniLM-L6-v2) → FAISS.from_documents →
save_local(vectorstore/medical_faiss)
```

## Configuration Management

### Environment Variables (`.env` — see `.env.example`)
| Variable | Default | Purpose |
|---|---|---|
| `VECTOR_STORE_PATH` | `vectorstore/medical_faiss` | FAISS index location |
| `MODEL_PATH` | `model/llama-2-7b-chat.ggmlv3.q4_0.bin` | LLM binary location |
| `HOST` | `127.0.0.1` | Flask bind address |
| `PORT` | `5000` | Flask port |
| `FLASK_DEBUG` | `0` | `1` enables the dev reloader |

> The previously documented `API_KEY` was never used by any code path and has
> been removed entirely.

### Runtime Configuration
```python
max_new_tokens = 512      # response length
temperature = 0.5          # creativity
context_length = 2048     # input window
search_kwargs = {"k": 3} # top-K documents
chunk_size = 500          # characters per chunk
chunk_overlap = 50        # overlap between chunks
MAX_MESSAGE_LENGTH = 2000 # request validation
```

## Scalability Considerations

### Current Limits
- **Concurrent users:** ~10 (single process; the LLM is the bottleneck)
- **Documents:** ~1 000 pages (4 GB RAM envelope)
- **Response time:** 2–5 s per answer (CPU inference)
- **Throughput:** ~2–3 req/s

### Scaling Strategies
- **Vertical:** GPU inference, more RAM for the index, faster SSD
- **Threads over processes:** the Docker/gunicorn setup runs **1 worker with
  4 threads** — the 4 GB model is held in RAM exactly once, and CTransformers
  releases the GIL during inference
- **Horizontal:** N app replicas behind a load balancer; the FAISS index is
  read-only, so every replica can share the same index volume
- **Next step at scale:** split the LLM into a dedicated model server
  (vLLM/llama.cpp server) and keep the web tier stateless

## Security Architecture

Implemented protections:

1. **Network posture** — binds `127.0.0.1` by default; the debug reloader is off
   unless `FLASK_DEBUG=1` (the Werkzeug debugger is an RCE vector when exposed)
2. **Admin actions** — `/api/reload-models` accepts localhost requests only (403 otherwise)
3. **Input validation** — JSON shape check, empty-message check, 2 000-char cap
4. **Error handling** — clients get generic messages; stack traces stay in server logs
5. **XSS** — model output rendered via `textContent`; source excerpts truncated server-side
6. **Secrets** — no API key is read, stored or echoed (it was unused and leaked a preview)
7. **Production** — TLS termination at a reverse proxy (nginx/Caddy), never direct exposure

## Monitoring & Logging

**Implemented:**
```python
logging.basicConfig(level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
```
- `app.logger.info/exception` for lifecycle and failures
- `/api/check-status` for liveness/readiness
- gunicorn access log to stdout in the container

## Deployment Options

### Local Development
```bash
python app.py                    # http://127.0.0.1:5000
streamlit run chatbot.py         # alternative UI
```

### Production (Gunicorn)
```bash
gunicorn --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:5000 app:app
```
One worker keeps a single copy of the 4 GB model in RAM; threads serve
concurrent requests during inference.

### Docker
`Dockerfile` and `.dockerignore` are included. The model and index are mounted,
not baked in:
```bash
docker build -t medichat .
docker run -p 5000:5000 \
  -v $(pwd)/model:/app/model \
  -v $(pwd)/vectorstore:/app/vectorstore medichat
```
The reload endpoint is localhost-only; from the host use
`docker exec <container> curl -XPOST http://127.0.0.1:5000/api/reload-models`.

### Cloud Platforms
AWS EC2 / Elastic Beanstalk · GCP Cloud Run · Azure App Service · any container host

---

**Related documents:** `README.md` (usage) · `REVIEW.md` (change log of this revision)
