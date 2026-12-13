import pytest
from langchain_core.documents import Document

from src import helper


def test_text_split_returns_empty_list_for_empty_input():
    assert helper.text_split([]) == []


def test_text_split_creates_multiple_chunks_within_size_limit():
    documents = [Document(page_content="A" * 1200, metadata={"source": "a.pdf", "page": 1})]
    chunks = helper.text_split(documents)
    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 500 for chunk in chunks)
    assert all(chunk.metadata == {"source": "a.pdf", "page": 1} for chunk in chunks)


def test_text_split_keeps_overlap_between_chunks():
    words = [f"term{i}" for i in range(300)]
    chunks = helper.text_split([Document(page_content=" ".join(words))])
    assert len(chunks) > 1
    tail = chunks[0].page_content.split()[-10:]
    assert any(word in chunks[1].page_content for word in tail)


def test_load_pdf_raises_for_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        helper.load_pdf(str(tmp_path / "missing"))


def test_load_pdf_uses_pdf_glob(monkeypatch, tmp_path):
    captured = {}

    class FakeLoader:
        def __init__(self, path, **kwargs):
            captured["path"] = path
            captured.update(kwargs)

        def load(self):
            return [Document(page_content="pdf text")]

    monkeypatch.setattr(helper, "DirectoryLoader", FakeLoader)
    documents = helper.load_pdf(str(tmp_path))
    assert documents[0].page_content == "pdf text"
    assert captured["path"] == str(tmp_path)
    assert captured["glob"] == "*.pdf"
    assert captured["loader_cls"] is helper.PyPDFLoader
