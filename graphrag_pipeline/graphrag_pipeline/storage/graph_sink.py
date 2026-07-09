"""
graph_sink.py
--------------
Graph DB sink (Neo4j) using the official `neo4j` Python driver.

Requires a running Neo4j instance (see docker-compose.yml in the project
root). Every node carries a stable business key (its GraphRAG node id, e.g.
"PROJECT::Project Alpha") used for MERGE-based idempotent upserts. Every
edge carries `source_chunk_id`, the exact same id used as the Qdrant point's
`source_chunk_id` payload field -- this is the explicit cross-database link
the validation layer checks.
"""

import os
from typing import List
from neo4j import GraphDatabase, basic_auth

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "graphrag_password")

# One Cypher template per node label keeps labels first-class (rather than
# a generic ":Entity" catch-all), which makes downstream Cypher/GraphRAG
# traversal queries far more readable and indexable.
NODE_MERGE_CYPHER = """
UNWIND $nodes AS n
MERGE (x:`{label}` {{id: n.id}})
SET x.name = n.name
"""

EDGE_MERGE_CYPHER = """
UNWIND $edges AS e
MATCH (a {{id: e.source_id}})
MATCH (b {{id: e.target_id}})
MERGE (a)-[r:`{relation}` {{source_chunk_id: e.source_chunk_id}}]->(b)
"""


class GraphSink:
    def __init__(self, uri=NEO4J_URI, user=NEO4J_USER, password=NEO4J_PASSWORD):
        self.driver = GraphDatabase.driver(uri, auth=basic_auth(user, password))

    def close(self):
        self.driver.close()

    def ensure_constraints(self):
        """Uniqueness constraint on (label, id) doubles as an index, and
        guarantees MERGE never creates duplicate entities under concurrent
        writers (e.g. multiple Ray workers writing simultaneously)."""
        labels = ["Project", "Person", "Technology", "Department"]
        with self.driver.session() as session:
            for label in labels:
                session.run(
                    f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:`{label}`) REQUIRE n.id IS UNIQUE"
                )

    def write_nodes(self, nodes: List[dict]):
        """nodes: [{id, name, label}, ...] — grouped by label so each MERGE
        targets the correct node label (Cypher labels can't be parameterized)."""
        by_label = {}
        for n in nodes:
            by_label.setdefault(n["label"], []).append(n)

        written = 0
        with self.driver.session() as session:
            for label, group in by_label.items():
                query = NODE_MERGE_CYPHER.format(label=label)
                session.run(query, nodes=group)
                written += len(group)
        return written

    def write_edges(self, edges: List[dict]):
        """edges: [{source_id, target_id, relation, source_chunk_id}, ...]"""
        by_relation = {}
        for e in edges:
            by_relation.setdefault(e["relation"], []).append(e)

        written = 0
        with self.driver.session() as session:
            for relation, group in by_relation.items():
                query = EDGE_MERGE_CYPHER.format(relation=relation)
                session.run(query, edges=group)
                written += len(group)
        return written

    def count_nodes_edges(self):
        with self.driver.session() as session:
            n = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            r = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        return n, r

    def fetch_edges_for_chunk(self, source_chunk_id: str):
        """Used by the validation layer to prove Graph <-> Vector sync:
        given a chunk_id from Qdrant, pull back every edge Neo4j stored
        with that provenance tag."""
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (a)-[r {source_chunk_id: $cid}]->(b)
                RETURN a.id AS source, type(r) AS relation, b.id AS target
                """,
                cid=source_chunk_id,
            )
            return [dict(record) for record in result]


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "processing"))
    from entity_extraction import extract
    from dataclasses import asdict

    sample = ("Project Alpha is led by Alice Chen and uses technology Kubernetes. "
              "Project Alpha is funded by Department of Finance.")
    result = extract(sample, source_chunk_id="doc_test::chunk_0")

    sink = GraphSink()
    sink.ensure_constraints()
    n_written = sink.write_nodes([asdict(n) for n in result.nodes])
    e_written = sink.write_edges([asdict(e) for e in result.edges])
    print(f"Wrote {n_written} nodes, {e_written} edges.")
    print(sink.count_nodes_edges())
    sink.close()
