"""Step 3: text -> vectors.

The one rule that breaks everything if broken: documents and queries must be
embedded by the SAME model at the SAME dimensions. An embedding is a position in
a space that one model invented during training; vectors from two models are not
comparable, and cosine similarity between them returns noise that looks exactly
like data.

Batching is why ingestion takes seconds rather than minutes: one request with 96
inputs costs one round trip.
"""

from langfuse import observe

from app.client import EMBED_MODEL, get_openai_client
from app.config import get_settings


def embed_texts(texts: list[str]) -> list[list[float]]:
    settings = get_settings()
    client = get_openai_client()
    vectors: list[list[float]] = []

    for start in range(0, len(texts), settings.embed_batch_size):
        batch = texts[start : start + settings.embed_batch_size]
        response = client.embeddings.create(
            model=EMBED_MODEL, input=batch, dimensions=settings.embed_dimensions
        )
        vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
    return vectors


@observe(name="embed_query", as_type="generation")
def embed_query(text: str) -> list[float]:
    """One question -> one vector. Traced because it sits on the request path and
    every specialist search pays for it."""
    settings = get_settings()
    response = get_openai_client().embeddings.create(
        model=EMBED_MODEL, input=[text], dimensions=settings.embed_dimensions
    )
    return response.data[0].embedding
