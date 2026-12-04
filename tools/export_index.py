"""
export_index.py — run ONCE on the machine that has your Qdrant collection.

Pulls every BIAN Service Domain point (payload + dense + sparse vectors) out of
Qdrant and writes the three files the package ships with:

  src/bian_mapper/data/sd_records.json   payloads (name, description, operations, ...)
  src/bian_mapper/data/sd_dense.npy      dense vectors, float16
  src/bian_mapper/data/sd_sparse.json    sparse (lexical) vectors

Usage
-----
  pip install qdrant-client numpy
  python tools/export_index.py --host localhost --port 6333 \
      --collection <your collection> --api-key "$QDRANT_API_KEY"
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient

KEEP = ["name", "business_area", "business_domain", "functional_pattern", "asset_type",
        "description", "operation_summaries", "cr_operation_types", "source_yaml"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=6333)
    ap.add_argument("--collection", required=True)
    ap.add_argument("--api-key", default=os.environ.get("QDRANT_API_KEY"))
    ap.add_argument("--https", action="store_true")
    ap.add_argument("--dense-name", default="dense")
    ap.add_argument("--sparse-name", default="sparse")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "src/bian_mapper/data"))
    ap.add_argument("--sparse-modifier", choices=["auto", "idf", "none"], default="auto",
                    help="override the sparse modifier if it can't be read from Qdrant")
    ap.add_argument("--tie-break", choices=["id_asc", "id_desc", "insertion"], default="id_asc",
                    help="how equal RRF scores are ordered (set from tools/parity_check.py --tie-break results)")
    ap.add_argument("--rrf-k", type=int, default=2, help="RRF constant your Qdrant used (default 2)")
    ap.add_argument("--keep-all-payload", action="store_true",
                    help="ship the full payload instead of the fields the pipeline uses")
    args = ap.parse_args()

    client = QdrantClient(host=args.host, port=args.port, api_key=args.api_key, https=args.https)
    points, offset = [], None
    while True:
        batch, offset = client.scroll(args.collection, limit=256, offset=offset,
                                      with_payload=True, with_vectors=True)
        points.extend(batch)
        if offset is None:
            break
    points.sort(key=lambda p: p.payload.get("name", ""))

    distance, modifier = None, None
    try:
        params = client.get_collection(args.collection).config.params
        vecs = params.vectors
        dense_cfg = vecs.get(args.dense_name) if isinstance(vecs, dict) else vecs
        distance = getattr(getattr(dense_cfg, "distance", None), "value", getattr(dense_cfg, "distance", None))
        sv = params.sparse_vectors or {}
        sparse_cfg = sv.get(args.sparse_name) if isinstance(sv, dict) else None
        m = getattr(sparse_cfg, "modifier", None)
        modifier = getattr(m, "value", m)
    except Exception as ex:  # noqa: BLE001
        print(f"  ⚠ could not read collection config ({type(ex).__name__}: {ex})")
    if args.sparse_modifier != "auto":
        modifier = None if args.sparse_modifier == "none" else args.sparse_modifier
    meta = {"collection": args.collection,
            "dense_distance": str(distance).lower() if distance else "unknown",
            "sparse_modifier": str(modifier).lower() if modifier and str(modifier).lower() != "none" else None,
            "rrf_k": args.rrf_k, "prefetch_factor": 2, "tie_break": args.tie_break}
    print(f"Collection config: dense distance={meta['dense_distance']}, sparse modifier={meta['sparse_modifier']}")
    if meta["dense_distance"] not in ("cosine", "dot", "unknown"):
        print("  ⚠ dense distance is not cosine/dot — the package assumes cosine on normalised vectors")
    print(f"Fetched {len(points)} points from '{args.collection}'")

    records, dense, sparse = [], [], []
    for p in points:
        vec = p.vector
        d = vec[args.dense_name]
        s = vec[args.sparse_name]
        payload = p.payload if args.keep_all_payload else {k: p.payload[k] for k in KEEP if k in p.payload}
        payload = dict(payload, _id=p.id)          # Qdrant point id, used to break RRF ties like Qdrant
        records.append(payload)
        dense.append(d)
        sparse.append({"indices": list(map(int, s.indices)), "values": [round(float(v), 6) for v in s.values]})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sd_records.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    np.save(out / "sd_dense.npy", np.asarray(dense, dtype=np.float32))
    (out / "sd_sparse.json").write_text(json.dumps(sparse), encoding="utf-8")
    (out / "index_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    names = [r.get("name") for r in records]
    dupes = {n for n in names if names.count(n) > 1}
    print(f"Wrote {len(records)} records, dense {np.asarray(dense).shape}, sparse {len(sparse)} -> {out}")
    if dupes:
        print(f"  ⚠ duplicate names: {sorted(dupes)[:10]}")
    for f in ("sd_records.json", "sd_dense.npy", "sd_sparse.json"):
        print(f"  {f:18s} {(out / f).stat().st_size / 1e6:6.2f} MB")


if __name__ == "__main__":
    main()
