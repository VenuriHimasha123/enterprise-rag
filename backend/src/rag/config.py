from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    qdrant_url: str | None = None          # None = local (embedded) mode
    qdrant_path: str = "./data/qdrant"
    collection: str = "documents"
    bm25_path: str = "./data/bm25.json"

    chunker: str = "markdown"              # fixed | recursive | markdown
    chunk_size: int = 800
    chunk_overlap: int = 120

    embedding_provider: str = "sentence-transformers"   # sentence-transformers | hash (tests/CI)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "

    retrieval_mode: str = "hybrid"         # vector | bm25 | hybrid
    top_k_retrieve: int = 20               # candidates
    top_k_final: int = 5                   # chunks sent to the LLM
    reranker: str = "cross-encoder"        # cross-encoder | none
    reranker_model: str = "BAAI/bge-reranker-base"
    min_relevance_score: float = 0.15      # below this -> "I don't know"

    llm_provider: str = "openai"           # openai (any OpenAI-compatible API) | fake (tests/CI)
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "llama3.1:8b"
    llm_timeout: float = 120.0
    groundedness_threshold: float = 0.6

    max_upload_mb: int = 20
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]


settings = Settings()
