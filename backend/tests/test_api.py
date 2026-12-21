from conftest import LEAVE_MD
from fastapi.testclient import TestClient

import rag.api.main as api


def _client(pipeline):
    api.pipeline = pipeline
    return TestClient(api.app)


def test_upload_list_query_delete(pipeline):
    with _client(pipeline) as client:
        assert client.get("/health").json() == {"status": "ok"}

        r = client.post("/documents", files={"file": ("leave.md", LEAVE_MD, "text/markdown")})
        assert r.status_code == 200 and r.json()["status"] == "ingested"
        doc_id = r.json()["doc_id"]

        assert client.get("/documents").json()[0]["source"] == "leave.md"

        out = client.post("/query", json={"question": "How many days of annual leave?"}).json()
        assert out["citations"][0]["source"] == "leave.md"

        assert client.delete(f"/documents/{doc_id}").status_code == 200
        assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_rejects_bad_input(pipeline):
    with _client(pipeline) as client:
        assert client.post("/documents", files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 415
        assert client.post("/query", json={"question": "hi"}).status_code == 422


def test_stream_endpoint(pipeline):
    with _client(pipeline) as client:
        client.post("/documents", files={"file": ("leave.md", LEAVE_MD, "text/markdown")})
        with client.stream("POST", "/query/stream", json={"question": "How many sick leave days?"}) as r:
            body = "".join(r.iter_text())
        assert body.startswith("event: sources") and "event: token" in body and "event: done" in body
