from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings): 
    HF_API_TOKEN: str = ""

    MONGODB_URI: str = "mongodb://localhost:27017"
    MONGODB_DB_NAME: str = "rag_app"
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIMENSION: int = 384
    LLM_MODEL: str = "Qwen/Qwen2.5-7B-Instruct"

    # ── Qdrant Vector Store ───────────────────────────────────────
    QDRANT_PATH: str = "./qdrant_storage"
    QDRANT_COLLECTION: str = "rag_chunks"

    PARENT_CHUNK_SIZE: int = 1000
    PARENT_CHUNK_OVERLAP: int = 100
    CHILD_CHUNK_SIZE: int = 400
    CHILD_CHUNK_OVERLAP: int = 50

    # ── Retrieval ─────────────────────────────────────────────────
    TOP_K: int = 5
    SIMILARITY_THRESHOLD: float = 0.5

    # ── Generation ────────────────────────────────────────────────
    FULL_ANSWER_MAX_TOKENS: int = 1024
    SUMMARY_MAX_TOKENS: int = 256
    CONTEXT_SUMMARY_MAX_TOKENS: int = 300

    # ── Deployment & Security ──────────────────────────────────
    # Valid values: "dev" | "production"
    # In production mode ALL requests must carry a valid Bearer token.
    DEPLOYMENT_MODE: str = "dev"

    # JSON string mapping bearer-token → {"role": str, "department": str}
    # Example: {"secret-abc": {"role": "Teller", "department": "Retail"}}
    USERS_TOKEN_MAP: str = "{}"

    # ── PII Redaction ─────────────────────────────────────────────
    # NER-based PII detection augments the regex pass.
    # Set PII_NER_ENABLED=false to use regex-only (faster for large batch ingestion).
    # Default model: en_core_web_lg (best accuracy).  en_core_web_sm is faster.
    PII_NER_ENABLED: bool = True
    PII_NER_MODEL: str = "en_core_web_lg"

    # ── App ───────────────────────────────────────────────────────
    UPLOAD_DIR: str = "uploads"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
