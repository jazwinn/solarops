"""Centralised, environment-driven configuration.

Every path is resolved relative to the project root (or overridden via env vars),
and every secret is read from the environment / `.env` -- nothing is hardcoded.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Paths -----------------------------------------------------------
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    artifacts_dir: Path = Field(default=PROJECT_ROOT / "artifacts")

    # --- ML / MLflow -----------------------------------------------------
    # MLflow >=3 rejects the bare file store, so the local default is a SQLite
    # backend with run artifacts kept under ./mlruns.
    mlflow_tracking_uri: str = Field(default=f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}")
    mlflow_artifact_location: str = Field(default=(PROJECT_ROOT / "mlruns").as_uri())
    mlflow_experiment_name: str = "solarops-fault-classifier"
    model_filename: str = "model.joblib"
    random_seed: int = 42

    # --- LLM (OpenAI-compatible: OpenAI / OpenRouter / Gemini) -----------
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    # None = detect from the model's first embedding at ingest time. Set it only
    # to request a reduced size from a model that supports it (OpenAI v3 models).
    embedding_dimension: int | None = None

    # --- Pinecone --------------------------------------------------------
    pinecone_api_key: SecretStr | None = None
    pinecone_index_name: str = "solarops-docs"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_namespace: str = "default"

    # --- Retrieval / ingestion --------------------------------------------
    retrieval_top_k: int = 4
    # Cosine floor. Calibrated on nemotron-3.5-embed-1b over the LONGi / Huawei corpus
    # (2026-10-03 spot check, 12 questions): correct sections scored 0.46-0.73,
    # off-topic queries <= 0.10. Re-calibrate when EMBEDDING_MODEL or the corpus changes.
    retrieval_min_score: float = 0.15
    embed_batch_size: int = 64
    upsert_batch_size: int = 100

    # --- Agent ------------------------------------------------------------
    llm_temperature: float = 0.0
    llm_timeout_s: float = 45.0
    llm_max_retries: int = 2
    # "json_schema" (strict) suits OpenAI models; "function_calling" is the
    # most portable choice for other OpenRouter providers.
    llm_structured_method: Literal["json_schema", "function_calling", "json_mode"] = "json_schema"
    rag_min_relevant_chunks: int = 2
    rag_max_retrieval_attempts: int = 2  # first search + one rewrite
    rag_max_candidates: int = 8  # chunks sent for relevance grading per attempt
    # "flag": annotate unsupported numeric thresholds; "strip": drop the statement.
    grounding_mode: Literal["flag", "strip"] = "flag"

    # --- Evaluation ------------------------------------------------------
    # LLM-as-judge for faithfulness. Defaults to LLM_MODEL; a different (ideally
    # stronger) model avoids a model grading its own output.
    eval_judge_model: str | None = None
    eval_concurrency: int = 2  # free embedding endpoints rate-limit aggressively

    # --- Runtime ---------------------------------------------------------
    log_level: str = "INFO"

    @field_validator("*", mode="before")
    @classmethod
    def _blank_env_is_unset(cls, value: Any, info: ValidationInfo) -> Any:
        """Treat `KEY=` (empty string) in .env as 'use the default'."""
        if isinstance(value, str) and value.strip() == "":
            field = cls.model_fields[info.field_name]  # type: ignore[index]
            return field.get_default(call_default_factory=True)
        return value

    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def docs_dir(self) -> Path:
        return self.raw_data_dir / "docs"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"

    @property
    def telemetry_csv(self) -> Path:
        return self.raw_data_dir / "pv_telemetry.csv"

    @property
    def model_path(self) -> Path:
        return self.artifacts_dir / self.model_filename

    @property
    def model_metadata_path(self) -> Path:
        return self.artifacts_dir / "model_metadata.json"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
