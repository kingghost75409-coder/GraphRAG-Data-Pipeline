"""
distributed_pipeline_ray.py
----------------------------
Distributed processing layer built on Ray.

Design:
  1. `list_raw_documents()` scans the simulated object-storage "raw/" prefix.
  2. Each document is processed by a Ray remote task (`process_document`):
       - recursive character chunking
       - embedding generation (batched per document)
       - deterministic entity/relationship extraction
     This is the unit of parallelism: Ray schedules one task per document
     across all available CPU cores / cluster nodes.
  3. Results are gathered with `ray.get()` and dual-routed:
       - chunk + embedding + payload  -> Qdrant (Vector sink)
       - nodes + edges (source_chunk_id-tagged) -> Neo4j (Graph sink)
  4. A Parquet snapshot of the processed chunks is also written to the
     simulated "processed/" prefix of the data lake, mirroring how a real
     lakehouse pipeline persists intermediate state for replay/audit.

Run:
    python3 distributed_pipeline_ray.py --num-workers 4
"""

import argparse
import glob
import os
import sys
import time
from dataclasses import asdict

import ray

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "storage"))

from chunking import RecursiveCharacterTextSplitter
from embedding import EmbeddingModel
from entity_extraction import extract


def list_raw_documents(raw_dir: str):
    return sorted(glob.glob(os.path.join(raw_dir, "**", "*.txt"), recursive=True))


@ray.remote
def process_document(path: str, chunk_size: int, chunk_overlap: int):
    """
    Ray task: everything that can run independently per-document happens
    here so Ray can fan this out across all CPU cores / worker nodes.
    Model loading happens once per worker process (Ray caches remote
    function state per worker), not once per document.
    """
    doc_id = os.path.splitext(os.path.basename(path))[0]
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split(doc_id, text)

    model = EmbeddingModel()  # cheap after first call per worker (module-level cache)
    embeddings = model.embed([c.text for c in chunks])

    vector_records = []
    all_nodes, all_edges = [], []

    for chunk, emb in zip(chunks, embeddings):
        vector_records.append({
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
            "embedding": emb,
        })
        extraction = extract(chunk.text, source_chunk_id=chunk.chunk_id)
        all_nodes.extend(asdict(n) for n in extraction.nodes)
        all_edges.extend(asdict(e) for e in extraction.edges)

    return {
        "doc_id": doc_id,
        "vector_records": vector_records,
        "nodes": all_nodes,
        "edges": all_edges,
    }


def run_pipeline(raw_dir: str, num_workers: int, chunk_size: int, chunk_overlap: int):
    processing_dir = os.path.dirname(os.path.abspath(__file__))
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    worker_pythonpath = os.pathsep.join([processing_dir, existing_pythonpath]) if existing_pythonpath else processing_dir

    # If RAY_ADDRESS is set, attach to an already-running persistent cluster
    # (e.g. started via `ray start --head`) instead of spawning a fresh local
    # one. Ray forbids passing num_cpus/num_gpus when joining an existing
    # cluster, so the two code paths must stay separate.
    ray_address = os.environ.get("RAY_ADDRESS")
    if ray_address is not None:
        ray_address = ray_address.strip() or None
        # If RAY_ADDRESS exists but is empty, remove it so ray.init does not
        # infer an existing cluster from the environment.
        if ray_address is None:
            os.environ.pop("RAY_ADDRESS", None)

    if ray_address:
        ray.init(
            address=ray_address,
            ignore_reinit_error=True,
            log_to_driver=False,
            runtime_env={"env_vars": {"PYTHONPATH": worker_pythonpath}},
        )
    else:
        # Force a fresh local Ray cluster even if a previous cluster address
        # remains discoverable via Ray's temp files / environment.
        os.environ.pop("RAY_ADDRESS", None)
        ray.init(
            address="local",
            num_cpus=num_workers,
            ignore_reinit_error=True,
            log_to_driver=False,
            runtime_env={"env_vars": {"PYTHONPATH": worker_pythonpath}},
        )

    paths = list_raw_documents(raw_dir)
    if not paths:
        raise FileNotFoundError(
            f"No .txt documents found under {raw_dir}. Run ingestion/generate_documents.py first."
        )

    t0 = time.time()
    futures = [process_document.remote(p, chunk_size, chunk_overlap) for p in paths]
    results = ray.get(futures)
    processing_time = time.time() - t0

    vector_records, nodes, edges = [], [], []
    for r in results:
        vector_records.extend(r["vector_records"])
        nodes.extend(r["nodes"])
        edges.extend(r["edges"])

    if not ray_address:
        ray.shutdown()   # only tear down clusters we spun up locally for this run

    metrics = {
        "documents_processed": len(paths),
        "chunks_generated": len(vector_records),
        "nodes_extracted": len(nodes),
        "edges_extracted": len(edges),
        "processing_time_sec": round(processing_time, 3),
    }
    return vector_records, nodes, edges, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=300)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    parser.add_argument(
        "--raw-dir", type=str,
        default=os.path.join(os.path.dirname(__file__), "..", "data_lake", "raw"),
    )
    args = parser.parse_args()

    vector_records, nodes, edges, metrics = run_pipeline(
        os.path.abspath(args.raw_dir), args.num_workers, args.chunk_size, args.chunk_overlap
    )
    print("[distributed_pipeline_ray] Metrics:", metrics)
    print(f"[distributed_pipeline_ray] Sample vector record: {vector_records[0]['chunk_id']}")
    print(f"[distributed_pipeline_ray] Sample node: {nodes[0] if nodes else None}")
