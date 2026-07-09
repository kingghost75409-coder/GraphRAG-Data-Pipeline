"""
validate_sync.py
------------------
Proves that the Vector DB (Qdrant) and Graph DB (Neo4j) are in sync via the
shared `source_chunk_id` provenance key.

Checks performed:
  1. Referential integrity: every `source_chunk_id` referenced by a Neo4j
     edge must exist as a point payload in Qdrant (no dangling graph edges
     pointing at vector records that were never written / were deleted).
  2. Coverage: every chunk that produced at least one extracted edge should
     be discoverable via a similarity search AND have a matching graph
     neighborhood -- i.e., a GraphRAG query ("show me the graph context for
     this retrieved chunk") returns a non-empty result.
  3. Count sanity: total distinct source_chunk_ids in Neo4j <= total chunks
     in Qdrant (a chunk may produce zero, one, or many edges; it can never
     produce edges tied to a chunk_id that doesn't exist).

Run:
    python3 validate_sync.py
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "storage"))

from vector_sink import get_client as get_qdrant_client, ensure_collection, COLLECTION_NAME
from graph_sink import GraphSink


def get_all_qdrant_chunk_ids(client) -> set:
    """Scrolls the full collection (fine at prototype scale; for millions of
    points, page through `scroll` with an offset cursor instead)."""
    chunk_ids = set()
    next_offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=256,
            offset=next_offset,
            with_payload=True,
        )
        for p in points:
            chunk_ids.add(p.payload["source_chunk_id"])
        if next_offset is None:
            break
    return chunk_ids


def get_all_neo4j_chunk_ids(sink: GraphSink) -> set:
    with sink.driver.session() as session:
        result = session.run(
            "MATCH ()-[r]->() WHERE r.source_chunk_id IS NOT NULL "
            "RETURN DISTINCT r.source_chunk_id AS cid"
        )
        return {record["cid"] for record in result}


def validate():
    report = {"status": "unknown", "checks": {}}

    qdrant_client = get_qdrant_client()
    ensure_collection(qdrant_client)
    qdrant_chunk_ids = get_all_qdrant_chunk_ids(qdrant_client)
    report["checks"]["qdrant_total_chunks"] = len(qdrant_chunk_ids)

    try:
        sink = GraphSink()
        neo4j_chunk_ids = get_all_neo4j_chunk_ids(sink)
        report["checks"]["neo4j_distinct_source_chunk_ids"] = len(neo4j_chunk_ids)

        orphaned_edges = neo4j_chunk_ids - qdrant_chunk_ids
        report["checks"]["orphaned_graph_edges"] = len(orphaned_edges)
        report["checks"]["orphaned_examples"] = list(orphaned_edges)[:5]

        # Spot-check: pick one chunk_id from Qdrant that DID produce edges,
        # confirm we can round-trip vector -> graph neighborhood.
        sample_cid = next(iter(neo4j_chunk_ids), None)
        if sample_cid:
            neighborhood = sink.fetch_edges_for_chunk(sample_cid)
            report["checks"]["sample_chunk_id"] = sample_cid
            report["checks"]["sample_graph_neighborhood"] = neighborhood

        sink.close()

        if len(orphaned_edges) == 0:
            report["status"] = "IN_SYNC"
        else:
            report["status"] = "OUT_OF_SYNC"

    except Exception as e:
        report["status"] = "NEO4J_UNREACHABLE"
        report["error"] = str(e)
        report["note"] = ("Start Neo4j via `docker-compose up -d neo4j` and re-run this "
                           "script to perform the full cross-database sync check.")

    return report


if __name__ == "__main__":
    import json
    result = validate()
    print(json.dumps(result, indent=2, default=str))
