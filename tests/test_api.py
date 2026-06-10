"""Smoke test for the FastAPI app (import + index loads)."""
from fastapi.testclient import TestClient

from web.main import app


def test_index_loads():
    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    assert "local-pronunce" in r.text


def test_backends_endpoint():
    client = TestClient(app)
    r = client.get("/api/backends")
    assert r.status_code == 200
    data = r.json()
    assert "backends" in data
    assert "cuda_available" in data
    assert "espeak_available" in data


def test_practice_requires_text():
    client = TestClient(app)
    r = client.post("/api/practice")
    assert r.status_code in (400, 422)
