import pytest
from langchain_core.documents import Document

import app as app_module


class FakeChain:
    def __init__(self, answer="Answer.", docs=None, error=None):
        self.answer = answer
        self.docs = docs or []
        self.error = error
        self.payloads = []

    def invoke(self, payload):
        self.payloads.append(payload)
        if self.error:
            raise self.error
        return {"answer": self.answer, "context": self.docs}


def make_doc(page=2, text="Context text"):
    return Document(page_content=text, metadata={"source": "data/test.pdf", "page": page})


@pytest.fixture
def client(monkeypatch):
    app_module._rag_chain = None
    app_module.INIT_ERROR = None
    monkeypatch.setattr(app_module, "_build_chain", lambda: FakeChain())
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def test_index_serves_chat_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"MediChat" in response.data


def test_index_links_the_static_stylesheet(client):
    response = client.get("/")
    assert b'static/style.css' in response.data


def test_static_stylesheet_is_served(client):
    response = client.get("/static/style.css")
    assert response.status_code == 200
    assert b"--accent:" in response.data
    assert b".composer" in response.data


def test_status_reports_ready(client):
    data = client.get("/api/check-status").get_json()
    assert data == {"models_loaded": True, "error": None}


def test_status_reports_initialisation_error(client):
    app_module._rag_chain = None
    app_module.INIT_ERROR = "Vector store not found"
    data = client.get("/api/check-status").get_json()
    assert data["models_loaded"] is False
    assert data["error"] == "Vector store not found"


def test_chat_rejects_empty_message(client):
    response = client.post("/api/chat", json={"message": "   "})
    assert response.status_code == 400
    assert "empty" in response.get_json()["error"].lower()


def test_chat_rejects_non_json_body(client):
    response = client.post("/api/chat", data="not json", content_type="text/plain")
    assert response.status_code == 400


def test_chat_rejects_non_object_json_body(client):
    response = client.post("/api/chat", json=["not", "an", "object"])
    assert response.status_code == 400


def test_chat_rejects_overlong_message(client):
    response = client.post(
        "/api/chat", json={"message": "x" * (app_module.MAX_MESSAGE_LENGTH + 1)}
    )
    assert response.status_code == 400


def test_chat_accepts_message_at_length_limit(client):
    response = client.post(
        "/api/chat", json={"message": "x" * app_module.MAX_MESSAGE_LENGTH}
    )
    assert response.status_code == 200


def test_chat_returns_answer_and_sources(client):
    chain = app_module.get_chain()
    chain.answer = "Paracetamol relieves mild pain."
    chain.docs = [make_doc(2, "A" * 400), make_doc(5, "B" * 10)]

    response = client.post("/api/chat", json={"message": "What treats pain?"})

    assert response.status_code == 200
    data = response.get_json()
    assert data["answer"] == "Paracetamol relieves mild pain."
    assert len(data["sources"]) == 2
    assert data["sources"][0]["source"] == "data/test.pdf"
    assert data["sources"][0]["page"] == 2
    assert len(data["sources"][0]["excerpt"]) == 300
    assert chain.payloads == [{"input": "What treats pain?"}]


def test_sources_handle_missing_metadata(client):
    app_module.get_chain().docs = [Document(page_content="text")]
    data = client.post("/api/chat", json={"message": "q"}).get_json()
    assert data["sources"] == [{"source": "unknown", "page": None, "excerpt": "text"}]


def test_chat_hides_internal_errors(client):
    app_module.get_chain().error = RuntimeError("secret model path leaked")
    response = client.post("/api/chat", json={"message": "hello"})
    assert response.status_code == 500
    assert "secret" not in response.get_json()["error"]


def test_chat_returns_503_when_models_are_missing(client):
    app_module._rag_chain = None
    app_module.INIT_ERROR = "Model not found at model/llama-2-7b-chat.ggmlv3.q4_0.bin."
    response = client.post("/api/chat", json={"message": "hello"})
    assert response.status_code == 503
    assert "Model not found" in response.get_json()["error"]


def test_reload_is_blocked_for_remote_clients(client):
    response = client.post(
        "/api/reload-models", environ_base={"REMOTE_ADDR": "203.0.113.9"}
    )
    assert response.status_code == 403


def test_reload_rebuilds_chain_for_localhost(client):
    response = client.post("/api/reload-models")
    assert response.status_code == 200
    assert response.get_json()["success"] is True
