"""
vector_sink.py
---------------
Vector DB sink (Qdrant). Defines the explicit collection schema and provides
a batch-upsert function used by both the Ray processing layer and the
Prefect orchestration layer.

Three connection modes are supported via QDRANT_URL:
  - "http://localhost:6333" -> real Qdrant server (docker-compose, see below)
  - ":memory:"               -> ephemeral in-process instance; data vanishes
                                  when the Python process exits (only useful
                                  for single-process unit tests).
  - a filesystem path (default) -> Qdrant's embedded on-disk local mode.
                                  Persists across separate script runs
                                  (e.g. the orchestration run and a later,
                                  separate validation run) without requiring
                                  Docker -- the right default for this
                                  local prototype.
"""

import os
import uuid
from typing import List, Dict, Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

COLLECTION_NAME = "graphrag_chunks"
EMBEDDING_DIM = 384  # must match processing/embedding.py :: EMBEDDING_DIM

DEFAULT_LOCAL_PATH = os.path.join(os.path.dirname(__file__), "..", "data_lake", "qdrant_local")
QDRANT_URL = os.environ.get("QDRANT_URL", os.path.abspath(DEFAULT_LOCAL_PATH))


def get_client() -> QdrantClient:
    if QDRANT_URL == ":memory:":
        return QdrantClient(":memory:")
    if QDRANT_URL.startswith("http://") or QDRANT_URL.startswith("https://"):
        return QdrantClient(url=QDRANT_URL)
    # Treat anything else as a local filesystem path (embedded mode).
    os.makedirs(QDRANT_URL, exist_ok=True)
    return QdrantClient(path=QDRANT_URL)


def ensure_collection(client: QdrantClient):
    """Idempotently (re)creates the collection with an explicit schema:
    - vector: 384-dim, cosine distance (matches MiniLM-L6-v2 output space)
    - payload: doc_id, chunk_index, text, source_chunk_id (the same id used
      as the provenance link on every Neo4j edge -> the sync contract).
    """
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in existing:
        return
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=qmodels.VectorParams(
            size=EMBEDDING_DIM,
            distance=qmodels.Distance.COSINE,
        ),
    )
    # Payload indexes accelerate metadata filtering (e.g. by doc_id) at scale.
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="doc_id",
        field_schema=qmodels.PayloadSchemaType.KEYWORD,
    )


def chunk_id_to_point_id(chunk_id: str) -> str:
    """Qdrant point IDs must be UUID or unsigned int; we derive a stable
    UUID5 from the human-readable chunk_id so the same chunk always maps
    to the same point (idempotent re-processing)."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


def upsert_chunks(client: QdrantClient, records: List[Dict[str, Any]]):
    """
    records: list of dicts with keys:
        chunk_id (str), doc_id (str), chunk_index (int), text (str),
        embedding (List[float])
    """
    points = [
        qmodels.PointStruct(
            id=chunk_id_to_point_id(r["chunk_id"]),
            vector=r["embedding"],
            payload={
                "source_chunk_id": r["chunk_id"],  # <-- graph <-> vector link
                "doc_id": r["doc_id"],
                "chunk_index": r["chunk_index"],
                "text": r["text"],
            },
        )
        for r in records
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
    return len(points)


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "processing"))
    from embedding import EmbeddingModel  # local import for standalone test

    client = get_client()
    ensure_collection(client)
    model = EmbeddingModel()

    sample_texts = ["Project Alpha is led by Alice Chen.", "Kubernetes powers Project Alpha."]
    vecs = model.embed(sample_texts)
    records = [
        {"chunk_id": f"doc_test::chunk_{i}", "doc_id": "doc_test", "chunk_index": i,
         "text": t, "embedding": v}
        for i, (t, v) in enumerate(zip(sample_texts, vecs))
    ]
    n = upsert_chunks(client, records)
    print(f"Upserted {n} points.")
    count = client.count(collection_name=COLLECTION_NAME, exact=True)
    print("Collection count:", count)
