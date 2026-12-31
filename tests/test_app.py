import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import MAX_BYTES, create_app
from app.retrieval import Index, chunk_text


def test_chunks_respect_size_and_overlap():
    chunks = chunk_text("a.txt", " ".join(f"w{i}" for i in range(300)), size=100, overlap=20)
    assert all(len(c.text) <= 100 for c in chunks)
    assert chunks[0].text.split()[-1] in chunks[1].text.split()
    assert chunks[-1].text.endswith("w299")


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_text("a.txt", "text", size=10, overlap=10)


def test_bm25_prefers_the_matching_passage():
    index = Index()
    index.add(chunk_text("cats.txt", "cats purr and sleep"))
    index.add(chunk_text("cars.txt", "engines need oil"))
    assert index.search("why do cats purr", mode="bm25")[0].source == "cats.txt"
    assert index.search("submarine") == []


def test_dense_search_uses_the_embedder():
    index = Index(lambda texts: np.array([[1.0, 0.0] if "feline" in t or "cat" in t else [0.0, 1.0] for t in texts]))
    index.add(chunk_text("cars.txt", "engines need oil"))
    index.add(chunk_text("cats.txt", "a cat"))
    assert index.search("feline", mode="dense")[0].source == "cats.txt"


@pytest.fixture
def client():
    return TestClient(create_app(Index()))


def test_upload_then_search(client):
    assert client.post("/documents", files={"file": ("n.txt", b"the invoice is due in March")}).status_code == 200
    hits = client.get("/search", params={"q": "invoice due"}).json()
    assert hits[0]["source"] == "n.txt"


def test_upload_rejects_bad_files(client):
    post = lambda name, data: client.post("/documents", files={"file": (name, data)}).status_code
    assert post("x.exe", b"abc") == 415
    assert post("x.pdf", b"not a pdf") == 422
    assert post("x.txt", b"   ") == 422
    assert post("x.txt", b"a" * (MAX_BYTES + 1)) == 413
    assert post("y.txt", b"one") == 200
    assert post("y.txt", b"two") == 409


def test_home_page(client):
    assert "Document search" in client.get("/").text
