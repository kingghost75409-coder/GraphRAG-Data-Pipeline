"""
graphrag_query.py
-------------------
This is the payoff of the whole pipeline: a hybrid retrieval query that
answers a natural-language question by combining BOTH databases, exactly
like:

    "What project is Sarah Jenkins leading, and who is her manager?"

    1. VECTOR SEARCH (Qdrant): embed the question, find the most
       semantically similar chunk(s). Each hit carries a
       `source_chunk_id` in its payload.
    2. GRAPH TRAVERSAL (Neo4j): use that exact source_chunk_id to jump
       straight to the structural neighborhood Neo4j stored for that
       chunk (the entities and relationships extracted from it), and
       walk outward one extra hop to pick up related facts (e.g. a
       person's manager) that may live in a DIFFERENT chunk than the
       one that matched semantically.
    3. SYNTHESIS: merge the retrieved text + graph facts into a single
       answer. (This prototype does template-based synthesis; in
       production you'd hand this same combined context to an LLM
       call -- e.g. Claude -- as the final generation step. Nothing
       else in the pipeline changes if you swap this in.)

Run:
    python3 graphrag_query.py "Who leads Project Alpha?"
"""

import os
import re
import sys
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "processing"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "storage"))

from embedding import EmbeddingModel
from vector_sink import get_client as get_qdrant_client, COLLECTION_NAME
from graph_sink import GraphSink


def vector_search(query: str, top_k: int = 3):
    """Step 1: semantic search over Qdrant. Returns hits with payload
    (text, source_chunk_id, doc_id) plus similarity score."""
    model = EmbeddingModel()
    query_vec = model.embed_one(query)

    client = get_qdrant_client()
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vec,
        limit=top_k,
        with_payload=True,
    )
    hits = response.points
    return [
        {
            "score": h.score,
            "source_chunk_id": h.payload["source_chunk_id"],
            "doc_id": h.payload["doc_id"],
            "text": h.payload["text"],
        }
        for h in hits
    ]


def graph_expand(sink: GraphSink, source_chunk_id: str, hops: int = 1):
    """
    Step 2: graph traversal. First pulls the direct neighborhood Neo4j
    stored for this exact chunk (via source_chunk_id), then expands one
    more hop outward from those entities to surface related facts that
    may have come from OTHER chunks entirely (e.g. a person's manager,
    mentioned in a different meeting note) -- this is the part a vector
    search alone can never do.
    """
    direct = sink.fetch_edges_for_chunk(source_chunk_id)

    entity_ids = set()
    for e in direct:
        entity_ids.add(e["source"])
        entity_ids.add(e["target"])

    expanded = []
    if entity_ids and hops > 0:
        with sink.driver.session() as session:
            result = session.run(
                """
                UNWIND $ids AS eid
                MATCH (a {id: eid})-[r]-(b)
                WHERE NOT b.id IN $ids
                RETURN a.id AS source, type(r) AS relation, b.id AS target
                LIMIT 25
                """,
                ids=list(entity_ids),
            )
            expanded = [dict(record) for record in result]

    return direct, expanded


def extract_direct_answer(question: str, top_text: str, graph_facts: list):
    question_lower = question.lower()

    def render_entity(entity_id: str) -> str:
        return entity_id.split("::", 1)[1] if "::" in entity_id else entity_id

    def normalize(text: str) -> str:
        return text.lower().strip()

    def normalize_entity(entity_id_or_name: str) -> str:
        if "::" in entity_id_or_name:
            return normalize(entity_id_or_name.split("::", 1)[1])
        return normalize(entity_id_or_name)

    def join_list(items: list[str]) -> str:
        unique_items = list(dict.fromkeys(items))
        if not unique_items:
            return ""
        if len(unique_items) == 1:
            return unique_items[0]
        if len(unique_items) == 2:
            return " and ".join(unique_items)
        return ", ".join(unique_items[:-1]) + " and " + unique_items[-1]

    def find_facts(relation: str | None = None, source: str | None = None, target: str | None = None):
        results = []
        for f in graph_facts:
            if relation is not None and f["relation"] != relation:
                continue
            if source is not None and normalize_entity(f["source"]) != normalize_entity(source):
                continue
            if target is not None and normalize_entity(f["target"]) != normalize_entity(target):
                continue
            results.append(f)
        return results

    def find_fact(relation: str | None = None, source: str | None = None, target: str | None = None):
        facts = find_facts(relation=relation, source=source, target=target)
        return facts[0] if facts else None

    def answer_from_text(patterns):
        for pattern, template in patterns:
            m = re.search(pattern, top_text, re.IGNORECASE)
            if m:
                groups = {k: m.group(k) for k in m.groupdict()}
                return template.format(**groups)
        return None

    project_match = re.search(r"\b(Project [A-Z][A-Za-z0-9]*)\b", question, re.IGNORECASE)
    person_match = re.search(r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b", question)
    project_name = project_match.group(1) if project_match else None
    person_name = person_match.group(1) if person_match else None

    if "technology" in question_lower or "tech" in question_lower:
        if project_name:
            tech_facts = find_facts("USES_TECH", source=project_name)
            if tech_facts:
                targets = [render_entity(f["target"]) for f in tech_facts]
                return f"{render_entity(tech_facts[0]['source'])} uses {join_list(targets)}."

        tech_facts = find_facts("USES_TECH")
        if tech_facts:
            same_source = [f for f in tech_facts if normalize(f["source"]) == normalize(tech_facts[0]["source"])]
            if same_source:
                targets = [render_entity(f["target"]) for f in same_source]
                return f"{render_entity(same_source[0]['source'])} uses {join_list(targets)}."

        answer = answer_from_text([
            (r"(?P<project>Project [A-Z][A-Za-z0-9]*) is led by [A-Z][a-zA-Z]+ [A-Z][a-zA-Z]+ and uses technology (?P<tech>[A-Za-z][A-Za-z0-9]*)", "{project} uses {tech}."),
            (r"(?P<project>Project [A-Z][A-Za-z0-9]*) relies on (?P<tech>[A-Za-z][A-Za-z0-9]*) for its core", "{project} uses {tech}."),
            (r"to deliver (?P<project>Project [A-Z][A-Za-z0-9]*) on (?P<tech>[A-Za-z][A-Za-z0-9]*)", "{project} uses {tech}."),
        ])
        if answer:
            return answer

    if "lead" in question_lower or "led" in question_lower or "who leads" in question_lower:
        if project_name:
            f = find_fact("LED_BY", source=project_name)
            if f:
                return f"{render_entity(f['source'])} is led by {render_entity(f['target'])}."

        answer = answer_from_text([
            (r"(?P<project>Project [A-Z][A-Za-z0-9]*) is led by (?P<person>[A-Z][a-zA-Z]+ [A-Z][a-zA-Z]+)", "{project} is led by {person}."),
        ])
        if answer:
            return answer

        f = find_fact("LED_BY")
        if f:
            return f"{render_entity(f['source'])} is led by {render_entity(f['target'])}."

    if "funded" in question_lower or "funding" in question_lower:
        if project_name:
            f = find_fact("FUNDED_BY", source=project_name)
            if f:
                return f"{render_entity(f['source'])} is funded by {render_entity(f['target'])}."

        answer = answer_from_text([
            (r"(?P<project>Project [A-Z][A-Za-z0-9]*) is funded by (?P<dept>Department of [A-Za-z&]+)", "{project} is funded by {dept}."),
        ])
        if answer:
            return answer

        f = find_fact("FUNDED_BY")
        if f:
            return f"{render_entity(f['source'])} is funded by {render_entity(f['target'])}."

    if "reports" in question_lower or "manager" in question_lower:
        if person_name:
            f = find_fact("REPORTS_TO", source=person_name)
            if f:
                return f"{render_entity(f['source'])} reports directly to {render_entity(f['target'])}."

        answer = answer_from_text([
            (r"(?P<person>[A-Z][a-zA-Z]+ [A-Z][a-zA-Z]+) reports directly to the (?P<dept>Department of [A-Za-z&]+) on (?P<project>Project [A-Z][A-Za-z0-9]*) matters", "{person} reports directly to {dept} on {project} matters."),
        ])
        if answer:
            return answer

        f = find_fact("REPORTS_TO")
        if f:
            return f"{render_entity(f['source'])} reports directly to {render_entity(f['target'])}."

    if "collaborate" in question_lower or "work" in question_lower:
        if person_name:
            f = find_fact("COLLABORATES_WITH", source=person_name)
            if f:
                return f"{render_entity(f['source'])} collaborates with {render_entity(f['target'])}."

        answer = answer_from_text([
            (r"(?P<person>[A-Z][a-zA-Z]+ [A-Z][a-zA-Z]+) collaborates with (?P<dept>Department of [A-Za-z&]+) to deliver (?P<project>Project [A-Z][A-Za-z0-9]*) on (?P<tech>[A-Za-z][A-Za-z0-9]*)", "{person} collaborates with {dept} to deliver {project} using {tech}."),
        ])
        if answer:
            return answer

        f = find_fact("COLLABORATES_WITH")
        if f:
            return f"{render_entity(f['source'])} collaborates with {render_entity(f['target'])}."

    # Fallback to any graph fact that mentions the project or person.
    if project_name or person_name:
        for f in graph_facts:
            if project_name and normalize(f["source"]).startswith(normalize(project_name)):
                return f"{render_entity(f['source'])} {f['relation'].replace('_', ' ').lower()} {render_entity(f['target'])}."
            if project_name and normalize(f["target"]).startswith(normalize(project_name)):
                return f"{render_entity(f['source'])} {f['relation'].replace('_', ' ').lower()} {render_entity(f['target'])}."
            if person_name and normalize(f["source"]).startswith(normalize(person_name)):
                return f"{render_entity(f['source'])} {f['relation'].replace('_', ' ').lower()} {render_entity(f['target'])}."

    # Fallback to top chunk text if it contains answer-like phrasing.
    answer = answer_from_text([
        (r"(?P<project>Project [A-Z][A-Za-z0-9]*) is led by (?P<person>[A-Z][a-zA-Z]+ [A-Z][a-zA-Z]+)", "{project} is led by {person}."),
        (r"(?P<project>Project [A-Z][A-Za-z0-9]*) is led by [A-Z][a-zA-Z]+ [A-Z][a-zA-Z]+ and uses technology (?P<tech>[A-Za-z][A-Za-z0-9]*)", "{project} uses {tech}."),
        (r"(?P<project>Project [A-Z][A-Za-z0-9]*) relies on (?P<tech>[A-Za-z][A-Za-z0-9]*) for its core", "{project} uses {tech}."),
        (r"(?P<project>Project [A-Z][A-Za-z0-9]*) is funded by (?P<dept>Department of [A-Za-z&]+)", "{project} is funded by {dept}."),
    ])
    if answer:
        return answer

    return None


def synthesize_answer(question: str, vector_hits: list, graph_facts: list):
    def render_entity(entity_id: str) -> str:
        return entity_id.split("::", 1)[1] if "::" in entity_id else entity_id

    def format_fact(f: dict) -> str:
        templates = {
            "LED_BY": "{source} is led by {target}.",
            "USES_TECH": "{source} uses {target}.",
            "FUNDED_BY": "{source} is funded by {target}.",
            "REPORTS_TO": "{source} reports directly to {target}.",
            "COLLABORATES_WITH": "{source} collaborates with {target}.",
        }
        template = templates.get(f["relation"], "{source} {relation} {target}.")
        return template.format(
            source=render_entity(f["source"]),
            target=render_entity(f["target"]),
            relation=f["relation"].replace("_", " ").lower(),
        )

    def prioritize_relations(question_lower: str) -> list[str]:
        if "technology" in question_lower or "tech" in question_lower:
            return ["USES_TECH"]
        if "lead" in question_lower or "led" in question_lower or "who leads" in question_lower:
            return ["LED_BY"]
        if "funded" in question_lower or "funding" in question_lower:
            return ["FUNDED_BY"]
        if "reports" in question_lower or "manager" in question_lower:
            return ["REPORTS_TO"]
        if "collaborate" in question_lower or "work" in question_lower:
            return ["COLLABORATES_WITH"]
        return []

    direct = extract_direct_answer(question, vector_hits[0]["text"], graph_facts)
    if direct:
        return direct

    question_lower = question.lower()
    if graph_facts:
        ordering = prioritize_relations(question_lower)
        ordered_facts = []
        if ordering:
            for rel in ordering:
                ordered_facts.extend([f for f in graph_facts if f["relation"] == rel])
        ordered_facts.extend([f for f in graph_facts if f not in ordered_facts])

        if len(ordered_facts) == 1:
            return format_fact(ordered_facts[0])
        if len(ordered_facts) > 1:
            return " ".join(format_fact(f) for f in ordered_facts[:2])

    if vector_hits:
        top_text = vector_hits[0]["text"].replace("\n", " ")
        snippet = top_text[:220].strip()
        return (
            "I found relevant text but could not infer an exact answer from the graph. "
            f"Top retrieved text: \"{snippet}{'...' if len(snippet) == 220 else ''}\""
        )

    return "I could not find a good answer for that question. Please try rephrasing it."


def graphrag_query(question: str, top_k: int = 3):
    vector_hits = vector_search(question, top_k=top_k)
    if not vector_hits:
        return "No matching chunks found in Qdrant. Has the pipeline been run yet?"

    top_chunk_id = vector_hits[0]["source_chunk_id"]

    try:
        sink = GraphSink()
        direct, expanded = graph_expand(sink, top_chunk_id, hops=1)
        sink.close()
        graph_facts = direct + expanded
    except Exception as e:
        graph_facts = []
        print(f"[graphrag_query] Neo4j unreachable ({e}); returning vector-only context.")

    return synthesize_answer(question, vector_hits, graph_facts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", type=str, nargs="?",
                         default="Who leads Project Alpha and what technology does it use?")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    print(graphrag_query(args.question, top_k=args.top_k))
