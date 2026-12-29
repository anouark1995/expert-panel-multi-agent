"""The ingestion pipeline, end to end.

    fetch (Wikipedia API) -> chunk (by section) -> embed -> Qdrant + catalog

Run once before starting the app:

    python -m app.ingest.build_index
    python -m app.ingest.build_index --limit 3    # 3 articles per domain, dev loop

This is offline work, and that asymmetry is why RAG is affordable: reading and
embedding 60-odd articles happens once, so answering a question later costs one
embedding call per search plus the model calls.
"""

import argparse
import time

from dotenv import load_dotenv

load_dotenv()

from app.config import get_settings
from app.corpus import write_catalog
from app.domains import DOMAINS
from app.ingest.chunk import chunk_article
from app.ingest.embed import embed_texts
from app.ingest.fetch import fetch_corpus
from app.schemas import Chunk
from app.store import build_store


def main(limit: int | None) -> None:
    settings = get_settings()

    print("1. Fetching articles from Wikipedia...")
    records = fetch_corpus(limit_per_domain=limit)
    print(f"   {len(records)} articles\n")

    print("2. Chunking by section...")
    chunks: list[Chunk] = []
    for domain, record in records:
        chunks.extend(chunk_article(domain, record))
    if not chunks:
        raise RuntimeError("No chunks produced — check app/domains.py")

    per_domain: dict[str, int] = {}
    for chunk in chunks:
        per_domain[chunk.domain] = per_domain.get(chunk.domain, 0) + 1
    for domain in DOMAINS:
        print(f"   {DOMAINS[domain].emoji} {domain:10} {per_domain.get(domain, 0):>5} chunks")
    tokens = [c.token_count for c in chunks]
    print(f"   total {len(chunks)} chunks, {sum(tokens):,} tokens "
          f"(median {sorted(tokens)[len(tokens) // 2]}/chunk)\n")

    print(f"3. Embedding at {settings.embed_dimensions} dimensions...")
    started = time.perf_counter()
    vectors = embed_texts([c.text for c in chunks])
    print(f"   done in {time.perf_counter() - started:.1f}s\n")

    print("4. Writing to Qdrant + catalog...")
    store = build_store()
    store.reset(dim=settings.embed_dimensions)
    for start in range(0, len(chunks), 256):
        store.add(chunks[start : start + 256], vectors[start : start + 256])
    write_catalog(chunks)

    for domain in DOMAINS:
        print(f"   {domain:10} {store.count(domain):>5} indexed")
    print(f"   total      {store.count():>5}")
    store.close()

    print("\nDone. Start the app with:  python -m app.main")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the multi-domain knowledge index.")
    parser.add_argument("--limit", type=int, default=None, help="Articles per domain (dev loop).")
    args = parser.parse_args()
    main(args.limit)
