"""
generate_documents.py
----------------------
Simulates an S3 / MinIO "landing zone" using a local directory layout, and
programmatically generates unstructured corporate documents describing
Projects, People, Technologies, and Departments with explicit relationships.

Local Object Storage layout (mirrors an S3 bucket):

    data_lake/
        raw/                <- "s3://corp-bucket/raw/"   (landing zone, immutable)
            2026-07-09/
                doc_0001.txt
                doc_0002.txt
                ...
        processed/          <- "s3://corp-bucket/processed/" (written by the
                                 distributed processing layer as Parquet)

Run:
    python3 generate_documents.py --num-docs 50
"""

import argparse
import os
import random
from datetime import date

random.seed(42)

PROJECTS = ["Project Alpha", "Project Orion", "Project Nightingale", "Project Zephyr", "Project Atlas"]
PEOPLE = ["Alice Chen", "Bharat Nair", "Carla Gomez", "David Okafor", "Elena Petrova"]
TECHS = ["Kubernetes", "Apache Kafka", "PostgreSQL", "PyTorch", "Snowflake", "Terraform"]
DEPARTMENTS = ["Department of Finance", "Department of R&D", "Department of Marketing", "Department of Operations"]
STATUSES = ["on track", "at risk", "delayed", "completed ahead of schedule"]

# Sentence templates encode DETERMINISTIC relationship patterns on purpose:
# this lets the downstream extractor use reliable regex/heuristic parsing
# instead of relying purely on a black-box LLM (as required in the brief).
TEMPLATES = [
    "{project} is led by {person} and uses technology {tech}.",
    "{project} is funded by {dept}.",
    "{person} reports directly to the {dept} on {project} matters.",
    "{project} relies on {tech} for its core data infrastructure.",
    "The current status of {project} is {status}.",
    "{person} collaborates with {dept} to deliver {project} on {tech}.",
]


def generate_document(doc_id: int) -> str:
    """Builds one synthetic multi-sentence unstructured document."""
    project = random.choice(PROJECTS)
    lines = []
    # Every document centers on one project but references multiple entities,
    # simulating realistic messy corporate notes / meeting minutes.
    for _ in range(random.randint(4, 7)):
        template = random.choice(TEMPLATES)
        lines.append(template.format(
            project=project,
            person=random.choice(PEOPLE),
            tech=random.choice(TECHS),
            dept=random.choice(DEPARTMENTS),
            status=random.choice(STATUSES),
        ))
    header = f"Meeting Note #{doc_id:04d} — {project} Sync\n"
    return header + " ".join(lines)


def main(num_docs: int, out_dir: str):
    day_partition = date.today().isoformat()
    target_dir = os.path.join(out_dir, day_partition)
    os.makedirs(target_dir, exist_ok=True)

    for i in range(1, num_docs + 1):
        text = generate_document(i)
        path = os.path.join(target_dir, f"doc_{i:04d}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    print(f"[ingestion] Wrote {num_docs} documents to simulated bucket path: {target_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-docs", type=int, default=50)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "..", "data_lake", "raw"),
    )
    args = parser.parse_args()
    main(args.num_docs, os.path.abspath(args.out_dir))
