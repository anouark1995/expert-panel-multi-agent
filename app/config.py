"""Settings and every tunable knob, in one place.

Deliberately smaller than Chatbot_101's: one vector store (Qdrant), no backend
comparison. What this project adds instead is the orchestration layer, so the
new knobs are about agent depth rather than storage.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INDEX_DIR = DATA_DIR / "index"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""
    langfuse_base_url: str = ""

    # --- corpus -----------------------------------------------------------
    # Wikimedia asks every API client to identify itself. Put your own project
    # URL or contact here; a generic UA gets a 403.
    wiki_user_agent: str = "chatbot102-rag-learning/0.1 (https://github.com/chatbot102/docs-rag)"
    wiki_api: str = "https://en.wikipedia.org/w/api.php"
    # Politeness delay between article fetches, in seconds.
    wiki_delay: float = 0.15

    # --- chunking ---------------------------------------------------------
    chunk_max_tokens: int = 350
    chunk_overlap_tokens: int = 50

    # --- embeddings -------------------------------------------------------
    embed_dimensions: int = 1536
    embed_batch_size: int = 96

    # --- retrieval --------------------------------------------------------
    top_k: int = 5
    # Cosine floor below which a specialist treats its own corpus as silent.
    min_score: float = 0.28

    # --- agents -----------------------------------------------------------
    # The orchestrator delegates; it rarely needs many turns.
    orchestrator_max_steps: int = 5
    # A specialist searches, maybe rephrases, maybe reads an article, answers.
    specialist_max_steps: int = 4
    # Reasoning effort for every agent turn. This is the single biggest latency
    # lever in the project: a panel run makes 8-15 model calls, so seconds saved
    # per decision multiply. Measured on gpt-5-mini, one decision costs roughly
    # 6.1 s at default, 3.8 s at "low", 1.8 s at "minimal". "low" keeps tool
    # choice reliable; "minimal" starts making sloppier routing decisions.
    reasoning_effort: str = "low"

    # --- resilience -------------------------------------------------------
    # The OpenAI SDK defaults to a 600 s timeout with 2 retries. For an agent
    # making ~10 sequential calls that is catastrophic: one hung request stalls
    # the whole run, and from outside it is indistinguishable from an agent
    # thinking hard. Our first eval showed exactly this — median case 27.7 s,
    # worst case 1351 s. A request that has not answered in 90 s is not going
    # to; fail it and retry instead of waiting out the default.
    request_timeout_seconds: float = 90.0
    max_retries: int = 3

    @property
    def resolved_langfuse_host(self) -> str:
        return self.langfuse_host or self.langfuse_base_url or "https://cloud.langfuse.com"


@lru_cache
def get_settings() -> Settings:
    return Settings()
