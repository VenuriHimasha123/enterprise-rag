import pytest
from qdrant_client import QdrantClient

from rag.config import Settings
from rag.pipeline import build_pipeline


@pytest.fixture
def settings(tmp_path):
    # fully offline: hash embedder, lexical reranker, fake LLM, in-memory Qdrant
    return Settings(_env_file=None, embedding_provider="hash", reranker="none", llm_provider="fake",
                    bm25_path=str(tmp_path / "bm25.json"), chunk_size=300, chunk_overlap=50)


@pytest.fixture
def pipeline(settings):
    return build_pipeline(settings, qdrant_client=QdrantClient(":memory:"))


LEAVE_MD = b"""# HR Policy

## Annual Leave
Employees get 14 days of annual leave per calendar year. Unused leave expires on 31 March.

## Sick Leave
Employees get 7 days of paid sick leave. A medical certificate is required after 2 consecutive days.
"""

IT_MD = b"""# IT Policy

## Passwords
Passwords must be at least 12 characters and rotated every 90 days. Policy reference POL-2024-07.
"""
