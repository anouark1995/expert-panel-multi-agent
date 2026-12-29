"""One Qdrant collection holding all three domains, separated by a payload filter.

This is the design decision worth understanding. Three knowledge bases could be
three collections; instead every chunk carries a `domain` field and each expert
searches with `must match domain == its own`. Why:

  - Qdrant applies payload filters DURING the HNSW graph walk, not afterwards.
    Post-filtering a top-5 can leave you with two results; pre-filtering returns
    five results that are all in the right domain. That is a real correctness
    difference, not an optimisation.
  - A cross-domain question ("is a cheetah faster than a footballer?") can be
    answered by running two filtered searches over the same index, with no
    second connection and no synchronisation between stores.
  - Adding a domain becomes a data change, not an infrastructure change.

Local mode (`path=`) needs no server. Pointing this at a real cluster is one
line: QdrantClient(url=...). Note the exclusive directory lock — the dev server
must be stopped before running the eval.
"""

import atexit
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from app.config import INDEX_DIR, get_settings
from app.schemas import Chunk, RetrievedChunk

COLLECTION = "knowledge"


class VectorStore:
    def __init__(self) -> None:
        self._path = INDEX_DIR / "qdrant"
        self._path.mkdir(parents=True, exist_ok=True)
        self._client: QdrantClient | None = None

    def client(self) -> QdrantClient:
        if self._client is None:
            self._client = QdrantClient(path=str(self._path))
        return self._client

    def reset(self, dim: int) -> None:
        client = self.client()
        if client.collection_exists(COLLECTION):
            client.delete_collection(COLLECTION)
        client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        # On a real Qdrant server an indexed payload field makes the filtered walk
        # cheap. Local mode ignores it and warns — filtering is still CORRECT here,
        # just unindexed, which is irrelevant at 1,635 points. We declare it anyway
        # so the same code is right when pointed at a server.
        try:
            client.create_payload_index(COLLECTION, "domain", field_schema=PayloadSchemaType.KEYWORD)
        except Exception:  # noqa: BLE001 - local mode may not support it at all
            pass

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        self.client().upsert(
            COLLECTION,
            points=[
                PointStruct(
                    id=int(chunk.id, 16) % (2**63),
                    vector=vectors[i],
                    payload=chunk.model_dump(),
                )
                for i, chunk in enumerate(chunks)
            ],
        )

    def search(
        self, query_vector: list[float], domain: str | None = None, top_k: int | None = None
    ) -> list[RetrievedChunk]:
        """Nearest chunks, optionally restricted to one domain."""
        top_k = top_k or get_settings().top_k
        query_filter = (
            Filter(must=[FieldCondition(key="domain", match=MatchValue(value=domain))])
            if domain
            else None
        )
        result = self.client().query_points(
            COLLECTION,
            query=query_vector,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        )
        return [
            RetrievedChunk(chunk=Chunk(**point.payload), score=float(point.score))
            for point in result.points
        ]

    def count(self, domain: str | None = None) -> int:
        client = self.client()
        if not client.collection_exists(COLLECTION):
            return 0
        query_filter = (
            Filter(must=[FieldCondition(key="domain", match=MatchValue(value=domain))])
            if domain
            else None
        )
        return client.count(COLLECTION, count_filter=query_filter).count

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


def build_store() -> VectorStore:
    """A fresh, unregistered store — for the index builder, which needs to reset."""
    return VectorStore()


@lru_cache
def get_store() -> VectorStore:
    """The process-wide store used by the request path.

    Cached because local mode takes an exclusive lock: a second client in the
    same process would fail. Closed at exit so Qdrant does not raise from its
    __del__ during interpreter teardown.
    """
    store = VectorStore()
    try:
        empty = store.count() == 0
    except RuntimeError as exc:
        # Local mode allows exactly one client per directory. Two processes —
        # typically the dev server and an eval run — produce a raw Qdrant error
        # that reads like corruption. Say what actually happened instead.
        if "already accessed" in str(exc):
            raise RuntimeError(
                "The Qdrant index is locked by another process.\n"
                "Local mode allows only one client at a time, so the dev server and an\n"
                "eval/benchmark run cannot share it. Stop the other one and retry:\n"
                "    pkill -f 'app.main'"
            ) from exc
        raise

    if empty:
        raise RuntimeError(
            "The index is empty. Build it first:\n    python -m app.ingest.build_index"
        )
    atexit.register(store.close)
    return store
