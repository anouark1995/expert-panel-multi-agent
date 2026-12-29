"""A plain per-domain catalog of every chunk.

The vector store answers "what is similar to this?". It is not built to answer
"what articles does the padel expert know about?" or "give me all of Cheetah in
order" — and the specialists need both, because an agent that can only search is
worse at browsing than one that can also list and read.
"""

import json
from functools import lru_cache

from app.config import INDEX_DIR
from app.schemas import Chunk

CATALOG = INDEX_DIR / "catalog.jsonl"


def write_catalog(chunks: list[Chunk]) -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    CATALOG.write_text("\n".join(c.model_dump_json() for c in chunks), encoding="utf-8")


@lru_cache
def load_catalog() -> list[Chunk]:
    if not CATALOG.exists():
        raise RuntimeError("No catalog. Build the index: python -m app.ingest.build_index")
    return [Chunk(**json.loads(line)) for line in CATALOG.read_text(encoding="utf-8").splitlines() if line]


@lru_cache
def articles_by_domain() -> dict[str, dict[str, list[Chunk]]]:
    """{domain: {article: chunks in document order}}."""
    grouped: dict[str, dict[str, list[Chunk]]] = {}
    for chunk in load_catalog():
        grouped.setdefault(chunk.domain, {}).setdefault(chunk.article, []).append(chunk)
    for articles in grouped.values():
        for chunks in articles.values():
            chunks.sort(key=lambda c: c.chunk_index)
    return grouped


def list_articles(domain: str) -> list[str]:
    return sorted(articles_by_domain().get(domain, {}))


def read_article(domain: str, article: str, max_tokens: int = 1800) -> str | None:
    """Full text of one article within one domain, truncated to a budget.

    Forgiving about spelling, because the agent is working from search results
    and will sometimes pass a partial title.
    """
    articles = articles_by_domain().get(domain, {})
    if article not in articles:
        matches = [a for a in articles if article.lower() in a.lower()]
        if len(matches) != 1:
            return None
        article = matches[0]

    parts: list[str] = []
    used = 0
    for chunk in articles[article]:
        if used + chunk.token_count > max_tokens:
            parts.append(f"\n[...truncated at {max_tokens} tokens...]")
            break
        parts.append(chunk.text)
        used += chunk.token_count
    return "\n\n".join(parts)


def resolve_article(domain: str, article: str) -> tuple[str, str] | None:
    """(canonical title, url) for an article, tolerating partial titles."""
    articles = articles_by_domain().get(domain, {})
    if article not in articles:
        matches = [a for a in articles if article.lower() in a.lower()]
        if len(matches) != 1:
            return None
        article = matches[0]
    url = articles[article][0].url.split("#")[0]
    return article, url


def stats() -> dict:
    out = {}
    for domain, articles in articles_by_domain().items():
        chunks = [c for cs in articles.values() for c in cs]
        out[domain] = {
            "articles": len(articles),
            "chunks": len(chunks),
            "tokens": sum(c.token_count for c in chunks),
        }
    return out
