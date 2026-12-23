"""Configuration management using Pydantic Settings."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Keys
    google_api_key: str = ""
    tavily_api_key: str = ""

    # Gemini Models
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"

    # Guardrails & Budgets
    max_steps: int = 8
    max_retries_per_subquery: int = 2
    max_tokens_per_query: int = 30000
    max_cost_usd_per_query: float = 0.05

    # Storage paths
    data_dir: Path = DATA_DIR
    docs_dir: Path = DATA_DIR / "docs"
    chroma_dir: Path = DATA_DIR / "chroma_db"
    sqlite_path: Path = DATA_DIR / "company.db"


settings = Settings()
