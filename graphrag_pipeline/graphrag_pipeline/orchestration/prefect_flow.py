"""
prefect_flow.py
-----------------
Orchestrates the full GraphRAG pipeline as a Prefect flow:

    generate_documents (optional) -> ray_process -> vector_sink -> graph_sink -> validate

Each stage is a Prefect @task with retries/logging; the @flow wires
dependencies and aggregates metrics (rows written, timings, error counts)
into a single run summary, mirroring how you'd operate this in production
(Prefect Cloud/Server would give you the same DAG with a UI, schedules,
and alerting on top).

Run:
    python3 prefect_flow.py --num-docs 60 --num-workers 4
"""

import argparse
import os
import sys
import time

from prefect import flow, task, get_run_logger

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "processing"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "storage"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "ingestion"))


@task(retries=2, retry_delay_seconds=5, log_prints=True)
def task_generate_documents(num_docs: int, raw_dir: str):
    from generate_documents import main as gen_main
    t0 = time.time()
    gen_main(num_docs, raw_dir)
    return {"stage": "ingestion", "num_docs": num_docs, "duration_sec": round(time.time() - t0, 3)}


@task(retries=1, retry_delay_seconds=10, log_prints=True)
def task_ray_process(raw_dir: str, num_workers: int, chunk_size: int, chunk_overlap: int):
    from distributed_pipeline_ray import run_pipeline
    vector_records, nodes, edges, metrics = run_pipeline(raw_dir, num_workers, chunk_size, chunk_overlap)
    return vector_records, nodes, edges, metrics


@task(retries=2, retry_delay_seconds=5, log_prints=True)
def task_vector_sink(vector_records: list):
    from vector_sink import get_client, ensure_collection, upsert_chunks
    t0 = time.time()
    client = get_client()
    ensure_collection(client)
    n_written = upsert_chunks(client, vector_records)
    return {"stage": "vector_sink", "rows_written": n_written, "duration_sec": round(time.time() - t0, 3)}


@task(retries=2, retry_delay_seconds=5, log_prints=True)
def task_graph_sink(nodes: list, edges: list):
    """
    NOTE: requires a live Neo4j instance (see docker-compose.yml). This task
    is written against the real driver contract in storage/graph_sink.py.
    If Neo4j is unreachable, Prefect will retry per the @task policy above
    and finally raise -- surfacing a clear failure in the flow run rather
    than silently dropping graph writes.
    """
    from graph_sink import GraphSink
    t0 = time.time()
    sink = GraphSink()
    try:
        sink.ensure_constraints()
        n_nodes = sink.write_nodes(nodes)
        n_edges = sink.write_edges(edges)
    finally:
        sink.close()
    return {"stage": "graph_sink", "nodes_written": n_nodes, "edges_written": n_edges,
            "duration_sec": round(time.time() - t0, 3)}


@flow(name="graphrag-ingestion-pipeline", log_prints=True)
def graphrag_flow(num_docs: int = 60, num_workers: int = 4,
                   chunk_size: int = 300, chunk_overlap: int = 50,
                   regenerate_docs: bool = True):
    logger = get_run_logger()
    raw_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data_lake", "raw"))

    run_metrics = {}

    if regenerate_docs:
        run_metrics["ingestion"] = task_generate_documents(num_docs, raw_dir)

    vector_records, nodes, edges, process_metrics = task_ray_process(
        raw_dir, num_workers, chunk_size, chunk_overlap
    )
    run_metrics["processing"] = process_metrics

    vector_metrics = task_vector_sink(vector_records)
    run_metrics["vector_sink"] = vector_metrics

    try:
        graph_metrics = task_graph_sink(nodes, edges)
        run_metrics["graph_sink"] = graph_metrics
    except Exception as e:
        # Exception handling requirement: don't let a Neo4j outage take down
        # the whole flow silently -- log clearly and surface in the summary,
        # while the vector sink results (already committed) remain valid.
        logger.error(f"Graph sink failed: {e}. Vector sink data is still committed; "
                      f"re-run task_graph_sink once Neo4j is reachable.")
        run_metrics["graph_sink"] = {"stage": "graph_sink", "error": str(e)}

    logger.info(f"Run summary: {run_metrics}")
    return run_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-docs", type=int, default=60)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=300)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    args = parser.parse_args()

    summary = graphrag_flow(
        num_docs=args.num_docs,
        num_workers=args.num_workers,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print("FINAL SUMMARY:", summary)
