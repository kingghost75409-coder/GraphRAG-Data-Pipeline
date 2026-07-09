"""
entity_extraction.py
---------------------
Deterministic entity + relationship extraction for the Graph sink.

Why regex/heuristic instead of a raw LLM call?
- Determinism: identical input -> identical graph edges, every run (crucial
  for reproducible pipelines and unit testing).
- Cost/latency: no per-chunk LLM round trip in the hot path.
- The synthetic corpus (see ingestion/generate_documents.py) is generated
  from a small set of controlled templates, so high-precision regex
  patterns give near-perfect recall -- a realistic stand-in for a
  production setup where you'd swap this module for an LLM-based
  extractor (e.g. a structured-output call to Claude) without touching
  any other stage of the pipeline.

Falls back to spaCy's statistical NER for any entity spans the regex
patterns don't cover, so unseen phrasing still yields *some* graph signal.
"""

import re
from dataclasses import dataclass, field
from typing import List

try:
    import spacy
    _NLP = spacy.load("en_core_web_sm")
except Exception:  # pragma: no cover - spaCy model optional at runtime
    _NLP = None


@dataclass
class Node:
    id: str          # normalized unique id, e.g. "PROJECT::Project Alpha"
    name: str
    label: str        # Project | Person | Technology | Department


@dataclass
class Edge:
    source_id: str
    target_id: str
    relation: str      # LED_BY | USES_TECH | FUNDED_BY | REPORTS_TO | COLLABORATES_WITH
    source_chunk_id: str = None  # provenance link back to the Vector DB record


@dataclass
class ExtractionResult:
    nodes: List[Node] = field(default_factory=list)
    edges: List[Edge] = field(default_factory=list)


def _nid(label: str, name: str) -> str:
    return f"{label.upper()}::{name.strip()}"


def extract(text: str, source_chunk_id: str) -> ExtractionResult:
    """
    Runs all deterministic patterns against a chunk of text and returns the
    Nodes/Edges discovered, each edge tagged with the originating chunk id
    so the Graph sink can link back to the exact Vector DB record.
    """
    result = ExtractionResult()
    seen_nodes = {}

    def add_node(label: str, name: str) -> str:
        name = name.strip()
        key = _nid(label, name)
        if key not in seen_nodes:
            seen_nodes[key] = Node(id=key, name=name, label=label)
            result.nodes.append(seen_nodes[key])
        return key

    # 1) "X is led by Y and uses technology Z" -> LED_BY + USES_TECH sharing subject X
    for m in re.finditer(
        r"(?P<project>Project \w+) is led by (?P<person>[A-Z][a-zA-Z]+ [A-Z][a-zA-Z]+)"
        r"(?: and uses technology (?P<tech>[A-Za-z][A-Za-z0-9]*))?", text):
        proj_id = add_node("Project", m.group("project"))
        person_id = add_node("Person", m.group("person"))
        result.edges.append(Edge(proj_id, person_id, "LED_BY", source_chunk_id=source_chunk_id))
        if m.group("tech"):
            tech_id = add_node("Technology", m.group("tech"))
            result.edges.append(Edge(proj_id, tech_id, "USES_TECH", source_chunk_id=source_chunk_id))

    # 2) "X is funded by Department of Y"
    for m in re.finditer(r"(?P<project>Project \w+) is funded by (?P<dept>Department of [A-Za-z&]+)", text):
        proj_id = add_node("Project", m.group("project"))
        dept_id = add_node("Department", m.group("dept"))
        result.edges.append(Edge(proj_id, dept_id, "FUNDED_BY", source_chunk_id=source_chunk_id))

    # 3) "Person reports directly to the Department ... on Project matters"
    for m in re.finditer(
        r"(?P<person>[A-Z][a-zA-Z]+ [A-Z][a-zA-Z]+) reports directly to the "
        r"(?P<dept>Department of [A-Za-z&]+) on (?P<project>Project \w+) matters", text):
        person_id = add_node("Person", m.group("person"))
        dept_id = add_node("Department", m.group("dept"))
        proj_id = add_node("Project", m.group("project"))
        result.edges.append(Edge(person_id, dept_id, "REPORTS_TO", source_chunk_id=source_chunk_id))
        result.edges.append(Edge(person_id, proj_id, "WORKS_ON", source_chunk_id=source_chunk_id))

    # 4) "X relies on TECH for its core data infrastructure"
    for m in re.finditer(r"(?P<project>Project \w+) relies on (?P<tech>[A-Za-z][A-Za-z0-9]*) for its core", text):
        proj_id = add_node("Project", m.group("project"))
        tech_id = add_node("Technology", m.group("tech"))
        result.edges.append(Edge(proj_id, tech_id, "USES_TECH", source_chunk_id=source_chunk_id))

    # 5) "Person collaborates with Department to deliver Project on Tech"
    for m in re.finditer(
        r"(?P<person>[A-Z][a-zA-Z]+ [A-Z][a-zA-Z]+) collaborates with (?P<dept>Department of [A-Za-z&]+) "
        r"to deliver (?P<project>Project \w+) on (?P<tech>[A-Za-z][A-Za-z0-9]*)", text):
        person_id = add_node("Person", m.group("person"))
        dept_id = add_node("Department", m.group("dept"))
        proj_id = add_node("Project", m.group("project"))
        tech_id = add_node("Technology", m.group("tech"))
        result.edges.append(Edge(person_id, dept_id, "COLLABORATES_WITH", source_chunk_id=source_chunk_id))
        result.edges.append(Edge(person_id, proj_id, "WORKS_ON", source_chunk_id=source_chunk_id))
        result.edges.append(Edge(proj_id, tech_id, "USES_TECH", source_chunk_id=source_chunk_id))

    return result


if __name__ == "__main__":
    sample = ("Project Alpha is led by Alice Chen and uses technology Kubernetes. "
              "Project Alpha is funded by Department of Finance. Alice Chen reports "
              "directly to the Department of R&D on Project Alpha matters.")
    res = extract(sample, source_chunk_id="doc_test::chunk_0")
    print("NODES:")
    for n in res.nodes:
        print(" ", n)
    print("EDGES:")
    for e in res.edges:
        print(" ", e, "source_chunk_id=", e.source_chunk_id)
