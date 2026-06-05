"""Central configuration. All values come from environment / .env file."""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()

    EMBED_MODEL: str = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
    CHAT_MODEL: str = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash-lite")

    # Minimum seconds between generate_content calls. The AI Studio free tier
    # allows ~10 requests/minute per model, so ~6.5s keeps us safely under it.
    # Set to 0 if you have a paid tier with higher limits.
    GEN_MIN_INTERVAL: float = float(os.getenv("GEMINI_MIN_REQUEST_INTERVAL", "6.5"))
    # Minimum seconds between embed_content calls (~100/min free-tier limit).
    EMBED_MIN_INTERVAL: float = float(os.getenv("GEMINI_EMBED_MIN_INTERVAL", "0.7"))

    RETRIEVE_TOP_K: int = int(os.getenv("RETRIEVE_TOP_K", "20"))
    RERANK_TOP_K: int = int(os.getenv("RERANK_TOP_K", "5"))
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "900"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))

    # Storage
    DATA_DIR: Path = BASE_DIR / "data"
    UPLOAD_DIR: Path = DATA_DIR / "uploads"
    CHROMA_DIR: Path = DATA_DIR / "chroma"
    COLLECTION: str = "insurance_docs"

    EVAL_SET: Path = BASE_DIR / "eval" / "eval_set.json"

    # Observability — Postgres metrics store (see docker-compose.yml).
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", "postgresql://rag:ragpass@localhost:5432/rag_metrics"
    )

    # Approx USD price per 1M tokens, used to estimate cost-per-request. These
    # are the AI Studio paid-tier rates; on the free tier real cost is ~$0, so
    # treat these as an estimate (token counts are the precise signal).
    PRICE_PER_1M = {
        "input": float(os.getenv("PRICE_INPUT_PER_1M", "0.30")),
        "output": float(os.getenv("PRICE_OUTPUT_PER_1M", "2.50")),
        "embed": float(os.getenv("PRICE_EMBED_PER_1M", "0.15")),
    }

    @property
    def api_key_set(self) -> bool:
        return bool(self.GEMINI_API_KEY)

    def estimate_cost(self, input_tokens: int, output_tokens: int, embed_tokens: int) -> float:
        p = self.PRICE_PER_1M
        return round(
            input_tokens / 1e6 * p["input"]
            + output_tokens / 1e6 * p["output"]
            + embed_tokens / 1e6 * p["embed"],
            6,
        )


settings = Settings()
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
settings.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
