from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_health():
    assert client.get("/health").json()["status"] == "ok"

def test_search_requires_key():
    assert client.post("/search", json={"query":"leave"}).status_code == 401

def test_search_top_k_validation():
    response = client.post("/search", headers={"X-API-Key":"change-this-key"},
                           json={"query":"leave","top_k":21})
    assert response.status_code == 422

def test_search_empty_query_validation():
    response = client.post("/search", headers={"X-API-Key":"change-this-key"},
                           json={"query":"","top_k":5})
    assert response.status_code == 422

def test_search_requires_query_field():
    response = client.post("/search", headers={"X-API-Key":"change-this-key"},
                           json={"top_k":5})
    assert response.status_code == 422

def test_search_valid_shape(monkeypatch):
    import src.api as api
    monkeypatch.setattr(api, "search_chunks", lambda *a, **k: [
        {"source":"sample.txt","page":1,"section":"General","score":0.9,"text":"sample"}
    ])
    response = client.post("/search", headers={"X-API-Key":"change-this-key"},
                           json={"query":"sample","top_k":1})
    assert response.status_code == 200
    assert response.json()["results"][0]["source"] == "sample.txt"
