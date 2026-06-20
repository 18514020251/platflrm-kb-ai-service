from fastapi.testclient import TestClient

from app.main import app


def test_rag_chat() -> None:
    client = TestClient(app)
    response = client.post("/rag/chat", json={"question": "Python 服务跑通了吗？", "topK": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["rejected"] is False
    assert body["citations"]
