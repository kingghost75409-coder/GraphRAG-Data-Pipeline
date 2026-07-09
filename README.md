# GraphRAG Data Pipeline

A production-style, multi-modal GenAI data pipeline that ingests unstructured text,
processes it in a distributed fashion (Ray), and dual-routes the results into a
**Vector DB (Qdrant)** and a **Graph DB (Neo4j)** simultaneously — linked by a shared
`source_chunk_id`. A hybrid query script then combines both databases to answer
questions that neither could answer alone.

```
[ Raw Text Docs ]
        │
        ▼
[ Ingestion Layer ]  data_lake/raw/  (simulated S3 / MinIO landing zone)
        │
        ▼
[ Distributed Processing (Ray) ]
        │
        ├──► chunking (recursive char splitter)
        ├──► embedding (sentence-transformers/all-MiniLM-L6-v2, 384-dim)
        └──► entity/relationship extraction (deterministic regex + spaCy)
        │
        ├──────────────► Qdrant (vector chunks + embeddings)
        └──────────────► Neo4j (nodes + edges, tagged source_chunk_id)
                                   │
                                   ▼
                        [ Validation: sync check ]
                                   │
                                   ▼
                     [ GraphRAG Hybrid Query ]
              Qdrant search → Neo4j graph hop → combined answer
```

Orchestrated end-to-end with **Prefect** (retries, logging, per-stage metrics,
graceful failure isolation).

---

## Project structure

```
graphrag_pipeline/
├── ingestion/
│   └── generate_documents.py       # synthetic corporate docs → data_lake/raw/
├── processing/
│   ├── chunking.py                 # RecursiveCharacterTextSplitter
│   ├── embedding.py                 # MiniLM embeddings (offline fallback included)
│   ├── entity_extraction.py         # regex + spaCy entity/relationship extraction
│   └── distributed_pipeline_ray.py  # Ray-parallelized processing across documents
├── storage/
│   ├── vector_sink.py               # Qdrant collection schema + batch upsert
│   └── graph_sink.py                # Neo4j driver: MERGE nodes/edges, sync queries
├── orchestration/
│   └── prefect_flow.py              # @task/@flow wiring, retries, metrics, error isolation
├── query/
│   └── graphrag_query.py            # hybrid retrieval: Qdrant search + Neo4j graph hop
├── validation/
│   └── validate_sync.py             # proves Qdrant ↔ Neo4j referential integrity
├── data_lake/
│   ├── raw/                         # simulated S3 landing zone (date-partitioned)
│   └── qdrant_local/                # embedded on-disk Qdrant storage (no server needed)
├── docker-compose.yml                # Qdrant + Neo4j containers
└── requirements.txt
```

---

## Prerequisites

- Python 3.10–3.12
- Docker Desktop (for Qdrant + Neo4j containers)
- Internet access on first run (to download `en_core_web_sm` and the MiniLM embedding model)
- ~2 GB free disk space

---

## Setup

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows PowerShell — if you hit an execution-policy error, run once:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

.venv\Scripts\Activate.ps1        # Windows
# source .venv/bin/activate       # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 3. Start Qdrant + Neo4j
docker-compose up -d
docker ps      # confirm graphrag-qdrant and graphrag-neo4j are Up
```

Neo4j Browser: `http://localhost:7474` (user `neo4j`, password `graphrag_password`)
Qdrant dashboard: `http://localhost:6333/dashboard`

---

## Running the pipeline

### Clean slate (recommended before each fresh run)

```powershell
Remove-Item -Recurse -Force data_lake\raw -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force data_lake\qdrant_local -ErrorAction SilentlyContinue
```

Also clear Neo4j in the browser query bar:
```cypher
MATCH (n) DETACH DELETE n
```

### 1. Generate sample source documents

```powershell
python ingestion\generate_documents.py --num-docs 15
```

**Sample generated document** (`data_lake\raw\<date>\doc_0001.txt`):
```
Meeting Note #0001 — Project Alpha Sync
Alice Chen collaborates with Department of R&D to deliver Project Alpha on Kubernetes.
Project Alpha is funded by Department of Finance. Project Alpha is led by Alice Chen
and uses technology Kubernetes.
```

### 2. Run the full orchestrated flow

```powershell
python orchestration\prefect_flow.py --num-docs 15 --num-workers 2
```

**Expected output** (tail of the run):
```
FINAL SUMMARY: {
 'ingestion': {'num_docs': 15, 'duration_sec': 0.01},
 'processing': {'documents_processed': 15, 'chunks_generated': 36,
                'nodes_extracted': 137, 'edges_extracted': 131, 'processing_time_sec': 4.8},
 'vector_sink': {'rows_written': 36, 'duration_sec': 0.2},
 'graph_sink': {'nodes_written': 137, 'edges_written': 131, 'duration_sec': 1.8}
}
```
No `error` key under `graph_sink` means Neo4j wrote successfully.

### 3. Validate cross-database sync

```powershell
python validation\validate_sync.py
```

**Expected:**
```json
{
  "status": "IN_SYNC",
  "checks": {
    "qdrant_total_chunks": 36,
    "neo4j_distinct_source_chunk_ids": 30,
    "orphaned_graph_edges": 0
  }
}
```

### 4. Inspect the graph visually

`http://localhost:7474` →
```cypher
MATCH (n)-[r]->(m) RETURN n, r, m LIMIT 50
```
You should see colored `Project` / `Person` / `Technology` / `Department` nodes
connected by `LED_BY`, `USES_TECH`, `FUNDED_BY`, `REPORTS_TO`, `WORKS_ON`,
`COLLABORATES_WITH` edges.

### 5. Run GraphRAG hybrid queries

```powershell
python query\graphrag_query.py "Who leads Project Alpha?"
python query\graphrag_query.py "What technology does Project Alpha use?"
python query\graphrag_query.py "Which department funds Project Nightingale?"
python query\graphrag_query.py "Who does Alice Chen report to?"
```

**Expected output shape:**
```
Q: Who leads Project Alpha?

Retrieved context (Qdrant vector search):
  - [doc_0001::chunk_0] (score=0.81) "Project Alpha is led by Alice Chen and uses technology Kubernetes..."

Graph facts (Neo4j traversal from the top matching chunk):
  - (PROJECT::Project Alpha) -[LED_BY]-> (PERSON::Alice Chen)
  - (PROJECT::Project Alpha) -[USES_TECH]-> (TECHNOLOGY::Kubernetes)
  - (PERSON::Alice Chen) -[REPORTS_TO]-> (DEPARTMENT::Department of R&D)
```
The last line is the point of GraphRAG: it can surface a fact (e.g. a manager)
that lives in a *different* chunk than the one the vector search matched —
something vector search alone cannot do.

---

## Full copy-paste run

```powershell
Remove-Item -Recurse -Force data_lake\raw -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force data_lake\qdrant_local -ErrorAction SilentlyContinue
docker-compose up -d
python ingestion\generate_documents.py --num-docs 15
python orchestration\prefect_flow.py --num-docs 15 --num-workers 2
python validation\validate_sync.py
python query\graphrag_query.py "Who leads Project Alpha?"
```

---

## Optional: persistent Ray cluster + live dashboard

By default, each run spins up and tears down its own local Ray cluster. To keep
the dashboard running across multiple pipeline runs instead:

```powershell
# Terminal 1 — leave running
ray start --head --dashboard-host 0.0.0.0 --dashboard-port 8265

# Terminal 2
$env:RAY_ADDRESS = "127.0.0.1:6379"
python orchestration\prefect_flow.py --num-docs 15 --num-workers 2
```

Open `http://127.0.0.1:8265` → **Jobs** tab to watch task fan-out live.
When done: `ray stop` (in Terminal 1, or run it in Terminal 2).

---

## Individual component tests

Each module can be run standalone for quick debugging:

```powershell
python processing\chunking.py            # test text splitter on a sample string
python processing\entity_extraction.py   # test regex extraction on a sample sentence
python processing\embedding.py           # test embedding model load + inference
python processing\distributed_pipeline_ray.py --num-workers 2   # full Ray run, no DB writes
```

---

## Configuration

| Env var | Default | Purpose |
|---|---|---|
| `QDRANT_URL` | `data_lake/qdrant_local` (embedded on-disk) | Set to `http://localhost:6333` to use the Docker Qdrant server instead |
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j connection string |
| `NEO4J_USER` / `NEO4J_PASSWORD` | `neo4j` / `graphrag_password` | Must match `docker-compose.yml` |
| `RAY_ADDRESS` | unset | Set to `127.0.0.1:6379` to attach to a persistent `ray start --head` cluster |

---

## Swapping in production components

- **Real embeddings**: `processing/embedding.py` already tries
  `sentence-transformers/all-MiniLM-L6-v2` first and only falls back to a
  deterministic offline vectorizer if the model can't be downloaded — no
  code changes needed once you have internet/Hugging Face access.
- **LLM-based entity extraction**: swap the body of `processing/entity_extraction.py`'s
  `extract()` function for a structured-output LLM call; keep the same
  `Node`/`Edge` dataclass shapes and nothing downstream needs to change.
- **LLM-based answer synthesis**: `query/graphrag_query.py`'s `synthesize_answer()`
  currently does template-based synthesis — replace its body with an LLM call that
  receives `vector_hits` + `graph_facts` as context.
- **Managed Qdrant/Neo4j**: point `QDRANT_URL` / `NEO4J_URI` at hosted instances;
  no other code changes required.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: chunking` from Ray workers | Run scripts from the project root, not from inside a subfolder |
| `graph_sink` shows `error` in the flow summary | Neo4j isn't up yet — `docker-compose ps`, wait ~15s after `up -d` |
| Neo4j Browser shows nodes but "0 relationships" | Your query only returned nodes — use `MATCH (n)-[r]->(m) RETURN n,r,m LIMIT 50` instead of `MATCH (n) RETURN n LIMIT 50` |
| `validate_sync.py` shows `NEO4J_UNREACHABLE` | Same as above — start Neo4j and re-run |
| `Collection graphrag_chunks not found` | The Ray/processing stage failed before reaching the vector sink — check the stage above it in the flow summary for the real error |
| `ValueError: num_cpus and num_gpus must not be provided` | You set `RAY_ADDRESS` while also passing `num_cpus` — this project already handles this automatically; make sure you're on the latest version of `distributed_pipeline_ray.py` |
| PowerShell `Activate.ps1` blocked | `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` |
