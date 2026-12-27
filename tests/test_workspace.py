import sys
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from main import app
from notebooklm.config import RAGConfig
from notebooklm.generator import SGLangGenerator


def test_index_and_openapi_show_product_name():
    client = TestClient(app)
    assert "<title>NexusRAG AI</title>" in client.get("/").text
    assert client.get("/openapi.json").json()["info"]["title"] == "NexusRAG AI"


def test_workspace_requires_uuid_and_rejects_unsupported_upload():
    client = TestClient(app)
    assert client.get("/api/v1/files", headers={"X-Session-ID": "../outside"}).status_code == 422
    response = client.post(
        "/api/v1/upload/files",
        headers={"X-Session-ID": str(uuid4())},
        files={"file": ("script.exe", b"example")},
    )
    assert response.status_code == 415


def test_numbered_evidence_matches_across_result_groups():
    generator = SGLangGenerator(RAGConfig())
    citations = []
    context = generator.format_context(
        {
            "text_documents": [{"text": "First fact", "source": "one.md"}],
            "more_text": [{"text": ""}, {"text": "Second fact", "source": "two.md"}],
        },
        citations,
    )
    assert "[1]" in context and "[2]" in context
    assert [(item["id"], item["source"]) for item in citations] == [(1, "one.md"), (2, "two.md")]
