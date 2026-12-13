# MediChat 🏥

A fully local, AI-powered medical chatbot with two interfaces: a Flask web app
and a Streamlit app. Answers are grounded in your own PDF documents using a
local FAISS vector store and a quantised Llama-2 model — no cloud services, no
API keys.

This is the **reviewed and fixed revision** of the original project; see
[`REVIEW.md`](REVIEW.md) for every change and [`ARCHITECTURE.md`](ARCHITECTURE.md)
for the system design.

## 🌟 Features

- 🧠 **Llama-2 LLM** — local inference via CTransformers (GGML Q4_0, ~4 GB)
- 📚 **Local FAISS vector store** — fast similarity search, no cloud dependencies
- 💬 **Modern web interface** — vanilla JS/CSS chat UI: bubbles, avatars, typing
  indicator, source cards, status pill, responsive layout
- 📄 **Cited answers** — every response lists the source file, page number and excerpt
- 💾 **Persistent history** — chat transcript kept in `localStorage` (nothing stored server-side)
- 🔁 **Two frontends** — Flask web app and a Streamlit app sharing one codebase
- ✅ **25 automated tests** — `pytest` covers chunking, prompts, chain wiring and every API route
- 🔄 **Hot reload** — rebuild the chain without restarting (localhost only)

## 📋 Prerequisites

- Python 3.10–3.12
- 4 GB+ RAM
- Internet connection for the initial model download

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
> ℹ️ The original repo misspelled this file as `requirment.txt`; it is now
> `requirements.txt`.

### 2. (Optional) Configure Environment
```bash
cp .env.example .env
```
All values have working defaults — you only need a `.env` to override paths,
host, port or `FLASK_DEBUG`.

### 3. Download the Llama-2 Model
```bash
python download_model.py
```
*Downloads the quantised Llama-2-7B-Chat model (~4 GB).*

### 4. Create the Vector Database
```bash
python store_index.py
```
*Indexes every PDF in `data/` into `vectorstore/medical_faiss`.*

### 5. Run the Web Application
```bash
python app.py                # Flask UI  → http://127.0.0.1:5000
streamlit run chatbot.py     # Streamlit UI → http://localhost:8501
```

### 6. Run the Tests
```bash
pytest -q     # 25 passed
```

## 📁 Project Structure

```
medichatbot/
├── app.py                 # Flask web application (MAIN ENTRY)
├── chatbot.py             # Streamlit version (alternative UI)
├── download_model.py      # Llama-2 GGML downloader
├── store_index.py         # FAISS vector database creator
├── requirements.txt       # Python dependencies (pinned)
├── pytest.ini             # test configuration
├── .env.example           # documented environment variables
├── Dockerfile             # production container image
├── .dockerignore
├── data/                  # place your PDF files here
├── model/                 # downloaded LLM binary
├── vectorstore/           # FAISS index storage
├── src/
│   ├── helper.py          # PDF loading, chunking, embeddings
│   └── prompt.py          # the single prompt template
├── templates/
│   └── chat.html          # web UI (markup + chat logic)
├── static/
│   └── style.css          # web UI styling
├── tests/                 # 25 pytest cases
├── .streamlit/config.toml # Streamlit theme
├── ARCHITECTURE.md        # system design (kept in sync with the code)
└── REVIEW.md              # change log of this revision
```

## 🌐 API Endpoints

### `GET /`
Renders the chat interface.

### `GET /api/check-status`
```json
{ "models_loaded": true, "error": null }
```

### `POST /api/chat`
Request (message is capped at 2 000 characters):
```json
{ "message": "What are the symptoms of diabetes?" }
```
Response:
```json
{
  "answer": "Diabetes symptoms include…",
  "sources": [
    {
      "source": "data/Medical_book.pdf",
      "page": 42,
      "excerpt": "Symptoms of diabetes include polyuria, polydipsia…"
    }
  ]
}
```

### `POST /api/reload-models`
Rebuilds the embeddings, vector store and LLM chain without restarting.
**Accepts requests from `127.0.0.1` / `::1` only** — a remote caller gets `403`.

## ⚙️ Configuration

| Variable | Default | Purpose |
|---|---|---|
| `VECTOR_STORE_PATH` | `vectorstore/medical_faiss` | FAISS index location |
| `MODEL_PATH` | `model/llama-2-7b-chat.ggmlv3.q4_0.bin` | LLM binary location |
| `HOST` | `127.0.0.1` | Bind address (`0.0.0.0` to expose to the network) |
| `PORT` | `5000` | Port |
| `FLASK_DEBUG` | `0` | `1` enables the development auto-reloader |

Runtime parameters (in `app.py` / `src/helper.py`): `max_new_tokens=512`,
`temperature=0.5`, `context_length=2048`, retriever `k=3`, chunks of 500
characters with 50 overlap.

> ℹ️ The `API_KEY` variable from the original README was never used by any code
> path, so it was removed — there are no API keys in this project.

## 🧪 Testing

```bash
pytest -q        # 25 tests
pytest -v        # detailed view
```

Coverage: chunking behaviour (size, overlap, metadata), prompt variable
contract, a real LCEL chain build with fake retriever/LLM, and every Flask
route — validation errors, 503 when models are missing, hidden internal errors,
localhost-only reload, and static asset serving.

## 🚢 Deployment

### Gunicorn (production)
```bash
gunicorn --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:5000 app:app
```
One worker keeps a single copy of the 4 GB model in RAM; threads serve
concurrent requests while the LLM generates.

### Docker
```bash
docker build -t medichat .
docker run -p 5000:5000 \
  -v $(pwd)/model:/app/model \
  -v $(pwd)/vectorstore:/app/vectorstore medichat
```
The image does not bake in the model or index — mount them as shown. To reload
models inside the container:
```bash
docker exec <container> curl -X POST http://127.0.0.1:5000/api/reload-models
```

## 📊 Performance Notes

- **First request:** 20–30 s (lazy model loading)
- **Subsequent requests:** 2–5 s per answer
- **RAM:** ~4–6 GB with the model loaded
- **Storage:** ~4.5 GB (model + index + dependencies)

## 🐛 Troubleshooting

| Symptom | Fix |
|---|---|
| "Models not loaded" banner on startup | `ls model/llama-2-7b-chat.ggmlv3.q4_0.bin`, else run `python download_model.py` |
| "Vector store not found" | Put PDFs in `data/` and run `python store_index.py` |
| Port already in use | `PORT=5001 python app.py` |
| `403 Forbidden` from `/api/reload-models` | Expected — call it from the machine running the app |
| Empty answers | Check that your PDFs contain extractable text (scanned images are not indexed) |

## 🔐 Security Notes

- ✅ Listens on `127.0.0.1` by default; debug reloader off unless `FLASK_DEBUG=1`
- ✅ Admin endpoint (`/api/reload-models`) restricted to localhost
- ✅ Input validated server-side (JSON shape, non-empty, ≤ 2 000 chars)
- ✅ Model output rendered as text (`textContent`), never as HTML
- ✅ Clients receive generic error messages; details stay in server logs
- ✅ No secrets are read, stored or echoed — no API key exists
- 🔒 For internet exposure: put nginx/Caddy with TLS in front, never the raw app

## 📝 License

This project is for educational purposes. Ensure compliance with the
Llama-2 licence (Meta), Sentence Transformers licence, and the licenses of any
documents you index.

## 🤝 Contributing

Areas that are still open:
- [x] ~~Add unit tests~~ (done — `tests/`)
- [ ] Add user authentication
- [ ] Server-side conversation history persistence
- [ ] Streaming (token-by-token) responses
- [ ] GPU inference support
- [x] ~~Docker containerization~~ (done — `Dockerfile`)

---

**Made with ❤️ for the medical community · not a substitute for professional medical advice.**
