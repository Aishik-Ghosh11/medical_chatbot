# MediChat — code review and fixes

Reviewed: `helper.py`, `prompt.py`, `app.py`, `chatbot.py`. The upload did not include
`templates/chat.html`, `store_index.py` or `download_model.py`, although the app depends on
all three; minimal versions are included so the project runs end to end.

## Findings and fixes

| # | Severity | Where | Problem | Fix |
|---|----------|-------|---------|-----|
| 1 | High | `app.py` | `models_loaded = initialize_models()` ran at import time. With `debug=True` the Werkzeug reloader imports the app twice, so the LLM was loaded twice; a failed load was cached for the whole process. | Lazy, thread-safe `get_chain()` builds the chain once on first request. `/api/reload-models` resets and rebuilds it. |
| 2 | High | `app.py` | `app.run(debug=True, host='0.0.0.0')` exposed the Werkzeug interactive debugger on every network interface (remote code execution if reachable). | `debug` comes from `FLASK_DEBUG=1`; default bind address is `127.0.0.1` (override with `HOST`). |
| 3 | High | `app.py` | `jsonify({'error': f'An error occurred: {str(e)}'})` returned raw exception text (paths, model details) to any caller, and `api_key_preview` printed the first 10 characters of the API key. | Errors are logged on the server; clients receive a generic message. The key preview is gone. |
| 4 | High | `app.py` | `API_KEY` was loaded from `.env` and reported in the UI but never used by any code path. | Removed. |
| 5 | Medium | `app.py` | `request.get_json()` raises an HTML 400 page when the body is not JSON; a JSON list body caused an unhandled `AttributeError`. | `get_json(silent=True)` plus an `isinstance(data, dict)` check; both cases return a JSON 400. |
| 6 | Medium | `app.py` | Message length was unbounded, so a caller could push an arbitrarily large prompt into the model. | Messages are capped at 2,000 characters (also enforced by `maxlength` in the UI). |
| 7 | Medium | `app.py` | `/api/reload-models` had no access control; anyone could trigger a multi-minute reload (denial of service). | The endpoint only accepts requests from `127.0.0.1` / `::1`. |
| 8 | Medium | `app.py`, `chatbot.py` | `RetrievalQA` and `return_source_documents` are deprecated; in LangChain 1.x `langchain.chains` no longer exists, so the imports fail outright on a current install. | Replaced with `create_retrieval_chain` + `create_stuff_documents_chain`; the prompt uses the LCEL variables `{context}` and `{input}`. `requirements.txt` pins the compatible 0.3 line. |
| 9 | Medium | `prompt.py`, `app.py`, `chatbot.py` | `prompt.py` was never imported; the same template was duplicated in both apps. | One template in `src/prompt.py`, imported by both apps. |
| 10 | Medium | `helper.py` | `load_pdf` and `download_hugging_face_embeddings` swallowed every exception and returned `[]` / `None`, so a bad path produced an empty index and a confusing crash later inside `FAISS.load_local(None)`. A stale comment blamed Keras 3, which this stack does not use. | Both functions raise; callers surface the real cause. Misleading comment removed. |
| 11 | Low | `helper.py` | 20 characters of overlap between 500-character chunks is too little to keep context across a chunk boundary. | Overlap raised to 50 characters. |
| 12 | Low | `app.py` | `page_content[:200] + "..."` always appended an ellipsis, even for short chunks, and discarded the file and page. | Sources now return `source`, `page` and a 300-character excerpt; no trailing ellipsis. |
| 13 | Low | `chatbot.py` | `st.cache_resource.clear()` showed a success message but nothing reloaded until the next interaction. | Clears the cache and calls `st.rerun()`. |
| 14 | Low | `chatbot.py` | The vector store and the chain were rebuilt on every Streamlit rerun. | Both are `@st.cache_resource`. |
| 15 | Low | `chatbot.py` | Missing resources were reported with `st.stop()` before the sidebar actions existed, so the user could not recover without restarting. | Resources are loaded after the sidebar; errors are shown with the exact fix (`store_index.py` / `download_model.py`). |

## Tests

`pytest -q` runs 25 tests, all passing:

- `tests/test_helper.py` — empty input, chunk size limit, metadata preservation, chunk
  overlap, missing directory, PDF glob and loader class.
- `tests/test_prompt.py` — the template exposes exactly `{context}` / `{input}` and renders
  both; grounding instructions are present.
- `tests/test_chain.py` — builds the real LCEL chain with a fake retriever and fake LLM, so a
  drift between the prompt variables and the chain contract fails the suite.
- `tests/test_app.py` — page rendering, status endpoint (ready and failed), empty / non-JSON /
  non-object / overlong messages, successful answers with sources, missing metadata, hidden
  internal errors, 503 when models are missing, localhost-only reload, and the static
  stylesheet route.

## UI changes

**Flask (`templates/chat.html`)** — new page: gradient background, sticky header with a live
status pill, suggestion chips, user/assistant bubbles with avatars, animated typing indicator,
source cards with file and page, auto-growing composer with Enter-to-send, chat history in
`localStorage`, a "New chat" action, and a mobile layout. All model output is inserted with
`textContent`, so answers cannot inject HTML.

**Streamlit (`chatbot.py`)** — hero header, teal theme (`.streamlit/config.toml`), cached
resources, sidebar with resource status and recovery actions, sample-question buttons, and a
collapsible "Sources used" section per answer.

## Running it

```bash
pip install -r requirements.txt
python download_model.py     # Llama-2-7B-Chat GGML q4_0
python store_index.py        # put your PDFs in data/
python app.py                # Flask UI on http://127.0.0.1:5000
streamlit run chatbot.py     # Streamlit UI
pytest                       # test suite (25 tests)
```

Set `FLASK_DEBUG=1` for a development reloader, `HOST=0.0.0.0` to expose the app to your
network, and `PORT` to change the port. `FAISS.load_local` uses
`allow_dangerous_deserialization=True` because the index is read from disk; only load an
index that you built yourself. For containers see `Dockerfile`.

## Follow-up: architecture alignment

The project's `ARCHITECTURE.md` and `README.md` described the pre-review design, so the
code and the docs were realigned. Code changes adopted from the documented design:

| # | Change | Why |
|---|--------|-----|
| A | `templates/chat.html` CSS extracted to `static/style.css` | The documented `static/` layout now exists; the stylesheet is a cacheable static asset |
| B | `logging.basicConfig` + `app.logger` in `app.py` | The documented logging recommendation is now implemented |
| C | `Dockerfile` + `.dockerignore` (gunicorn, 1 worker × 4 threads) | Corrects the doc's Dockerfile: fixes the `requirment.txt` typo and keeps one copy of the 4 GB model in RAM |
| D | `gunicorn` added to `requirements.txt` | The documented production entry point now installs cleanly |
| E | `.env.example` added | Documents the five real environment variables (no `API_KEY` — it was unused) |
| F | `ARCHITECTURE.md` / `README.md` rewritten | Both now describe the reviewed system: LCEL chain, vanilla-JS frontend, no API key, 50-char overlap, localhost-only reload, corrected endpoint shapes, tests |
| G | 2 new tests (stylesheet link + `/static/style.css` route) | The UI asset path is now covered by the suite (25 tests total) |

The Flask UI was re-verified after the CSS extraction: the linked stylesheet serves with
HTTP 200, all computed styles match the previous inline values, and re-rendered
screenshots are non-blank at desktop and mobile widths.
