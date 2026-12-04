"""
Stage A — hybrid retrieval over the bundled BIAN v14 Service Domain index.

Replicates the original Qdrant setup without a database:
  dense  : BGE-M3 dense vectors, cosine similarity, top `prefetch` hits
  sparse : BGE-M3 lexical weights, dot product, top `prefetch` hits
  fusion : Reciprocal Rank Fusion, score = Σ 1 / (rrf_k + rank), rank 0-based,
           rrf_k = 2 (Qdrant's default), prefetch = 2 * k (as in the original pipeline)
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from importlib import resources

import numpy as np

RRF_K = 2   # overridden by data/index_meta.json when present


@lru_cache(maxsize=1)
def load_meta() -> dict:
    """Settings copied from the source Qdrant collection by tools/export_index.py."""
    p = resources.files("bian_mapper") / "data" / "index_meta.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


@lru_cache(maxsize=1)
def load_index() -> tuple[list[dict], np.ndarray, list[dict]]:
    """Return (records, dense matrix [N, D] L2-normalised, sparse list[{token_id: weight}])."""
    data = resources.files("bian_mapper") / "data"
    records = json.loads((data / "sd_records.json").read_text(encoding="utf-8"))
    with resources.as_file(data / "sd_dense.npy") as p:
        dense = np.load(p).astype(np.float32)
    dense /= np.linalg.norm(dense, axis=1, keepdims=True) + 1e-12
    sparse_raw = json.loads((data / "sd_sparse.json").read_text(encoding="utf-8"))
    sparse = [{int(i): float(v) for i, v in zip(s["indices"], s["values"])} for s in sparse_raw]
    if not (len(records) == dense.shape[0] == len(sparse)):
        raise RuntimeError("Bundled index is inconsistent (records / dense / sparse lengths differ).")
    return records, dense, sparse


@lru_cache(maxsize=1)
def idf_table() -> dict[int, float]:
    """Qdrant's IDF modifier: ln((N - n + 0.5) / (n + 0.5) + 1), n = docs containing the token."""
    _, _, sparse = load_index()
    n_docs = len(sparse)
    df: dict[int, int] = {}
    for d in sparse:
        for t in d:
            df[t] = df.get(t, 0) + 1
    return {t: float(np.log((n_docs - n + 0.5) / (n + 0.5) + 1.0)) for t, n in df.items()}


class Embedder:
    """Thin wrapper over BGE-M3 (FlagEmbedding). Loaded lazily on first use."""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str | None = None):
        self.model_name = model_name
        self.device = device or os.environ.get("BIAN_EMBED_DEVICE")
        self._model = None

    def _load(self):
        if self._model is None:
            from FlagEmbedding import BGEM3FlagModel
            device = self.device
            if device is None:
                try:
                    import torch
                    device = "cuda:0" if torch.cuda.is_available() else "cpu"
                except ImportError:
                    device = "cpu"
            self._model = BGEM3FlagModel(self.model_name, use_fp16=device.startswith("cuda"),
                                         devices=device)
        return self._model

    def encode(self, text: str) -> tuple[np.ndarray, dict[int, float]]:
        out = self._load().encode([text], batch_size=1, max_length=512,
                                  return_dense=True, return_sparse=True, return_colbert_vecs=False)
        dense = np.asarray(out["dense_vecs"][0], dtype=np.float32)
        dense /= np.linalg.norm(dense) + 1e-12
        sparse = {int(k): float(v) for k, v in out["lexical_weights"][0].items()}
        return dense, sparse


_default_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _default_embedder
    if _default_embedder is None:
        _default_embedder = Embedder()
    return _default_embedder


def _top(scores: np.ndarray, n: int, eligible: np.ndarray | None = None) -> list[int]:
    idx = np.arange(len(scores)) if eligible is None else np.flatnonzero(eligible)
    if len(idx) == 0:
        return []
    order = idx[np.argsort(-scores[idx], kind="stable")]
    return order[:n].tolist()


def rank_components(query: str, k: int = 20, embedder: Embedder | None = None):
    """Dense ranking, sparse ranking and fused top-k (indices into the index), for diagnostics."""
    records, dense_m, sparse_docs = load_index()
    meta = load_meta()
    rrf_k = meta.get("rrf_k", RRF_K)
    q_dense, q_sparse = (embedder or get_embedder()).encode(query)
    prefetch = k * meta.get("prefetch_factor", 2)

    dense_scores = dense_m @ q_dense
    dense_rank = _top(dense_scores, prefetch)

    if meta.get("sparse_modifier") == "idf":
        idf = idf_table()
        q_sparse = {t: w * idf.get(t, 0.0) for t, w in q_sparse.items()}
    sparse_scores = np.array([sum(w * d.get(t, 0.0) for t, w in q_sparse.items()) for d in sparse_docs],
                             dtype=np.float32)
    sparse_rank = _top(sparse_scores, prefetch, eligible=sparse_scores > 0)

    fused: dict[int, float] = {}
    for ranking in (dense_rank, sparse_rank):
        for r, i in enumerate(ranking):
            fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + r)
    mode = os.environ.get("BIAN_TIE_BREAK") or meta.get("tie_break", "insertion")
    if mode in ("id_asc", "id_desc") and "_id" in records[0]:
        sign = 1 if mode == "id_asc" else -1
        def tb(i):
            pid = records[i]["_id"]
            return (0, sign * pid) if isinstance(pid, (int, float)) else (1, pid if sign > 0 else "".join(chr(0x10FFFF - ord(c)) for c in str(pid)))
        best = sorted(fused, key=lambda i: (-fused[i], tb(i)))[:k]
    else:
        best = sorted(fused, key=lambda i: -fused[i])[:k]
    return dense_rank, sparse_rank, best


def retrieve_candidates(query: str, k: int = 20, embedder: Embedder | None = None) -> list[dict]:
    """Top-k Service Domain records for a requirement, best first."""
    records = load_index()[0]
    return [records[i] for i in rank_components(query, k, embedder)[2]]
