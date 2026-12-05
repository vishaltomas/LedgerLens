from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent


class Settings(BaseSettings):
    # extra="ignore": .env also holds values for other tools (e.g. POSTGRES_PASSWORD for
    # docker compose); without it, any .env line that isn't a field below is an error
    model_config = SettingsConfigDict(env_file=Path(ROOT, ".env"), extra="ignore")

    finance_bench_url: str
    finance_bench_dataset: str
    finance_bench_config: str
    finance_bench_split: str
    finance_bench_pdf_base_url: str
    request_row_length: int = 100

    embedding_model_name: str
    database_url: str

    # Retrieval: candidates fetched from each search before they are merged with RRF
    bm25_top_k: int = 20
    db_cosine_top_k: int = 20
    # chunks kept after RRF and sent to the LLM
    retrieval_top_k: int = 5

    # LLM served by Ollama (native API, so the context window can be set per request)
    llm_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:3b-instruct"
    llm_num_ctx: int = 8192  # Ollama's default window is smaller and silently cuts long prompts
    llm_max_tokens: int = 512
    llm_temperature: float = 0.0
    llm_timeout_s: int = 180


settings = Settings()
