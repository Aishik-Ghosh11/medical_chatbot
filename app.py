import logging
import os
import threading

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.llms import CTransformers
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate

from src.helper import download_hugging_face_embeddings
from src.prompt import PROMPT_TEMPLATE

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

app = Flask(__name__)

VECTOR_STORE_PATH = os.environ.get("VECTOR_STORE_PATH", "vectorstore/medical_faiss")
MODEL_PATH = os.environ.get("MODEL_PATH", "model/llama-2-7b-chat.ggmlv3.q4_0.bin")
MAX_MESSAGE_LENGTH = 2000

_lock = threading.Lock()
_rag_chain = None
INIT_ERROR = None


def _build_chain():
    """Load embeddings, vector store and LLM, then compose the RAG chain."""
    embeddings = download_hugging_face_embeddings()

    if not os.path.exists(VECTOR_STORE_PATH):
        raise FileNotFoundError(
            f"Vector store not found at {VECTOR_STORE_PATH}. Run 'python store_index.py' first."
        )
    vectorstore = FAISS.load_local(
        VECTOR_STORE_PATH, embeddings, allow_dangerous_deserialization=True
    )

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run 'python download_model.py' first."
        )
    llm = CTransformers(
        model=MODEL_PATH,
        model_type="llama",
        config={"max_new_tokens": 512, "temperature": 0.5, "context_length": 2048},
    )

    prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "input"])
    return create_retrieval_chain(
        vectorstore.as_retriever(search_kwargs={"k": 3}),
        create_stuff_documents_chain(llm, prompt),
    )


def get_chain():
    """Build the chain once, on first use (thread-safe and reloader-safe)."""
    global _rag_chain, INIT_ERROR
    if _rag_chain is not None or INIT_ERROR:
        return _rag_chain

    with _lock:
        if _rag_chain is None and not INIT_ERROR:
            try:
                _rag_chain = _build_chain()
                app.logger.info("Embeddings, vector store and LLM loaded.")
            except Exception as exc:
                app.logger.exception("Initialisation failed")
                INIT_ERROR = str(exc)
    return _rag_chain


@app.get("/")
def index():
    return render_template("chat.html")


@app.get("/api/check-status")
def check_status():
    return jsonify({"models_loaded": get_chain() is not None, "error": INIT_ERROR})


@app.post("/api/chat")
def chat():
    chain = get_chain()
    if chain is None:
        return jsonify({"error": INIT_ERROR or "Models are not loaded."}), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}
    message = str(data.get("message") or "").strip()
    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400
    if len(message) > MAX_MESSAGE_LENGTH:
        return jsonify({"error": f"Message must be at most {MAX_MESSAGE_LENGTH} characters."}), 400

    try:
        response = chain.invoke({"input": message})
    except Exception:
        app.logger.exception("Chat request failed")
        return jsonify({"error": "The assistant could not answer. Please try again."}), 500

    sources = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "page": doc.metadata.get("page"),
            "excerpt": doc.page_content.strip()[:300],
        }
        for doc in (response.get("context") or [])[:3]
    ]
    return jsonify({"answer": (response.get("answer") or "").strip(), "sources": sources})


@app.post("/api/reload-models")
def reload_models():
    """Rebuild the chain; only reachable from the machine running the app."""
    global _rag_chain, INIT_ERROR
    if request.remote_addr not in {"127.0.0.1", "::1"}:
        return jsonify({"error": "Forbidden."}), 403

    with _lock:
        _rag_chain = None
        INIT_ERROR = None
    return jsonify({"success": get_chain() is not None, "error": INIT_ERROR})


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG") == "1",
    )