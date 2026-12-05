import os

# setdefault keeps real values from .env/your shell, and gives CI placeholders
for key, value in {
    "FINANCE_BENCH_URL": "https://example.invalid",
    "FINANCE_BENCH_DATASET": "test",
    "FINANCE_BENCH_CONFIG": "default",
    "FINANCE_BENCH_SPLIT": "train",
    "FINANCE_BENCH_PDF_BASE_URL": "https://example.invalid",
    "EMBEDDING_MODEL_NAME": "BAAI/bge-base-en-v1.5",
    "DATABASE_URL": "postgresql://test@localhost:5432/test",
}.items():
    os.environ.setdefault(key, value)