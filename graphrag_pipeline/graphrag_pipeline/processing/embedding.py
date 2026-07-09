"""
embedding.py
------------
Wraps 'sentence-transformers/all-MiniLM-L6-v2' (384-dim, open-source,
CPU-friendly) as the production embedding model.

IMPORTANT — environment note:
On a normal workstation/CI runner with internet access, `EmbeddingModel`
will transparently download and use the real MiniLM model the first time
it runs (weights are cached locally afterwards, so subsequent Ray workers
reuse the cache). In network-restricted sandboxes (no access to
huggingface.co), it automatically falls back to a deterministic, dependency
-free hashing-based vectorizer of the same dimensionality (384) so the
*rest of the pipeline* (chunking -> embedding -> dual sink -> validation)
can still be exercised end-to-end. Swap `USE_REAL_MODEL` logic away entirely
in a real deployment by just removing the try/except.
"""

import hashlib
import math
from typing import List

EMBEDDING_DIM = 384
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_real_model = None
_load_attempted = False


def _try_load_real_model():
    """Attempts to load the real sentence-transformers model exactly once."""
    global _real_model, _load_attempted
    if _load_attempted:
        return _real_model
    _load_attempted = True
    try:
        from sentence_transformers import SentenceTransformer
        _real_model = SentenceTransformer(MODEL_NAME)
        print(f"[embedding] Loaded real model: {MODEL_NAME}")
    except Exception as e:
        print(f"[embedding] Real model unavailable ({type(e).__name__}: {e}). "
              f"Falling back to deterministic offline embedding for this run.")
        _real_model = None
    return _real_model


def _hashing_embed(text: str, dim: int = EMBEDDING_DIM) -> List[float]:
    """
    Deterministic, dependency-free fallback embedding.

    Implements a signed hashing trick over word tokens (similar in spirit to
    scikit-learn's HashingVectorizer): each token votes +1/-1 into a bucket
    determined by an md5 hash, buckets are then L2-normalized. This is NOT a
    semantic embedding model — it exists purely so the pipeline can be
    validated offline. Replace with `_try_load_real_model()` output in any
    environment with model-hub access.
    """
    vec = [0.0] * dim
    tokens = text.lower().split()
    for tok in tokens:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if (h // dim) % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class EmbeddingModel:
    """Unified interface used by the distributed processing layer."""

    def __init__(self):
        self.model = _try_load_real_model()

    def embed(self, texts: List[str]) -> List[List[float]]:
        if self.model is not None:
            return self.model.encode(texts, normalize_embeddings=True).tolist()
        return [_hashing_embed(t) for t in texts]

    def embed_one(self, text: str) -> List[float]:
        return self.embed([text])[0]


if __name__ == "__main__":
    m = EmbeddingModel()
    vecs = m.embed(["Project Alpha is led by Alice Chen.", "Kubernetes powers Project Alpha."])
    print("dim:", len(vecs[0]), "num_vectors:", len(vecs))
