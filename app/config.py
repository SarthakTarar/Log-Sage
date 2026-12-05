"""Central settings, read from environment variables / .env (see .env.example)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    # LLMs
    google_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    classifier_ollama_model: str = ""
    llm_timeout_seconds: float = 60.0
    # Ragas judge for evals. "auto" = Groq if its key is set (keeps the agent's Gemini quota free, and a
    # different model from the one that wrote the answer), else Gemini.
    eval_judge: Literal["auto", "groq", "gemini"] = "auto"

    # Storage
    database_url: str = "postgresql://logsage:logsage@localhost:5433/logsage"
    readonly_database_url: str = "postgresql://logsage_reader:logsage_reader@localhost:5433/logsage"
    redis_url: str = ""
    cache_ttl_seconds: int = 6 * 3600

    # Pipeline
    pipeline_mode: Literal["direct", "kafka"] = "direct"
    kafka_bootstrap_servers: str = "localhost:9092"
    rabbitmq_url: str = "amqp://guest:guest@localhost:5672/%2F"
    anomaly_threshold: int = 20
    anomaly_window_seconds: int = 60
    max_retries: int = 3

    # Retrieval
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_dim: int = 384
    rerank_model: str = "BAAI/bge-reranker-base"
    reranker_enabled: bool = True
    chunk_size_lines: int = 20
    hybrid_candidates: int = 20
    final_top_k: int = 5

    # Agent
    max_tool_calls: int = 5

    # Tracing
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    # Langfuse's own setup snippet calls this LANGFUSE_BASE_URL; older docs say LANGFUSE_HOST.
    langfuse_host: str = Field(
        default="http://localhost:3000", validation_alias=AliasChoices("LANGFUSE_BASE_URL", "LANGFUSE_HOST")
    )

    # API
    cors_origins: str = "http://localhost:5173"
    max_upload_mb: int = 20
    reports_dir: Path = ROOT / "data" / "reports"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def sqlalchemy_url(self) -> str:
        return self.database_url.replace("postgresql://", "postgresql+psycopg2://", 1)

    @property
    def sqlalchemy_async_url(self) -> str:
        return self.database_url.replace("postgresql://", "postgresql+asyncpg://", 1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
