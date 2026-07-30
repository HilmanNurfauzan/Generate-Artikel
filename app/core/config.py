import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Centralized Application Settings using Pydantic Settings.
    Reads environment variables and .env file at the project root.
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    APP_NAME: str = "SEO Content Pipeline"
    APP_ENV: str = "production"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    # Database & Vector Store (Supabase)
    SUPABASE_URL: str
    SUPABASE_KEY: str
    SUPABASE_SERVICE_ROLE_KEY: Optional[str] = None

    # Redis Cache & Queue
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_PASSWORD: Optional[str] = None
    REDIS_DB: int = 0
    REDIS_ENABLED: bool = False

    # Multi-Tier LLM Provider API Keys
    MISTRAL_API_KEY: Optional[str] = None
    NVIDIA_API_KEY: Optional[str] = None
    GROQ_API_KEY: Optional[str] = None

    # LLM Model Identifier Specifications
    MISTRAL_MODEL: str = "mistral-large-latest"
    NVIDIA_MODEL: str = "z-ai/glm-5.2"
    GROQ_MODEL: str = "llama-3.3-70b-versatile"
    FAST_UTILITY_MODEL: str = "llama-3.1-8b-instant"

    # Vector Embedding Model
    EMBEDDING_MODEL_NAME: str = "paraphrase-multilingual-MiniLM-L12-v2"
    EMBEDDING_DIMENSION: int = 384

    # Pipeline Thresholds & Limits
    MAX_QA_RETRIES: int = 3
    RAG_MIN_SIMILARITY: float = 0.65
    TOP_K: int = 5
    COSINE_SIMILARITY_REJECT_THRESHOLD: float = 0.90
    TITLE_JACCARD_MAX_THRESHOLD: float = 0.70
    MIN_KEYWORD_DENSITY_PCT: float = 0.5
    MAX_KEYWORD_DENSITY_PCT: float = 1.5
    BRAND_CONFIDENCE_THRESHOLD: float = 0.35
    GENERATION_MAX_TOKENS: int = 8192
    PLANNING_MAX_TOKENS: int = 2048

    # Concurrency
    MAX_WORKER_THREADS: int = 4
    STAGGER_SECONDS: float = 2.0


# Singleton Settings Instance
settings = Settings()
