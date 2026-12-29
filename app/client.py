"""Model pins, in one place.

- EMBED_MODEL     text -> vectors. Must be identical at ingest and query time.
- ORCHESTRATOR_MODEL  routes questions to experts and combines their answers.
- SPECIALIST_MODEL    searches one domain and writes the grounded answer.
- JUDGE_MODEL     grades outputs in eval/ only, never in the request path.

The orchestrator and the specialists deliberately run the same model here. The
difference in their behaviour comes entirely from their prompts and their tools,
which is the point worth internalising: an "agent" is not a special model, it is
a model plus a loop plus a tool registry.
"""

from functools import lru_cache

from openai import OpenAI

from app.config import get_settings

EMBED_MODEL = "text-embedding-3-small"
ORCHESTRATOR_MODEL = "gpt-5-mini"
SPECIALIST_MODEL = "gpt-5-mini"
JUDGE_MODEL = "gpt-4o-mini"


@lru_cache
def get_openai_client() -> OpenAI:
    settings = get_settings()
    return OpenAI(
        api_key=settings.openai_api_key or None,
        # Never inherit the SDK's 600 s default here — see the note in
        # app/config.py. Agents make many sequential calls, so one hung request
        # stalls the whole run, and the caller has no way to tell that apart
        # from an agent thinking hard.
        timeout=settings.request_timeout_seconds,
        max_retries=settings.max_retries,
    )
