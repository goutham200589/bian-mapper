"""
diagnose_parity.py — find WHERE packaged retrieval differs from Qdrant: dense side, sparse side, or fusion.

  python tools/diagnose_parity.py --pipeline-dir ~/bian-mapping-engine/bian-slm/retrieval \
      --requirements ~/bian-mapping-engine/bian-slm/data/splits_v3/val.jsonl --n 30
"""

import argparse
import json
import sys
from pathlib import Path


def overlap(a, b, n=10):
    return len(set(a[:n]) & set(b[:n])) / max(1, min(n, len(a), len(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline-dir", required=True)
    ap.add_argument("--requirements", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--k", type=int, default=20)
    args = ap.parse_args()

    sys.path.insert(0, args.pipeline_dir)
    import pipeline as orig
    from config import COLLECTION
    from bian_mapper import retrieval as pkg

    class Shared(pkg.Embedder):
        def _load(self):
            return orig.get_embed_model()
    emb = Shared()
    q = orig.get_qdrant()
    cfg = q.get_collection(COLLECTION).config.params
    print("Qdrant collection config:")
    print("  vectors        :", cfg.vectors)
    print("  sparse_vectors :", cfg.sparse_vectors)
    print("  package meta   :", pkg.load_meta() or "(no index_meta.json — re-run export_index.py)")

    records = pkg.load_index()[0]
    name = lambda i: records[i]["name"]
    reqs = [json.loads(l)["requirement"] for l in Path(args.requirements).read_text().splitlines() if l.strip()][: args.n]
    tot = {"dense_top1": 0, "sparse_top1": 0, "dense_ovl": 0.0, "sparse_ovl": 0.0, "fused_order": 0}
    for text in reqs:
        dense, sparse = orig.embed_query(text)
        qd = [p.payload["name"] for p in q.query_points(COLLECTION, query=dense, using="dense",
                                                        limit=args.k * 2, with_payload=True).points]
        qs = [p.payload["name"] for p in q.query_points(COLLECTION, query=sparse, using="sparse",
                                                        limit=args.k * 2, with_payload=True).points]
        qf = [c["name"] for c in orig.retrieve_candidates(text, k=args.k)]
        pd, ps, pf = pkg.rank_components(text, args.k, emb)
        pd, ps, pf = [name(i) for i in pd], [name(i) for i in ps], [name(i) for i in pf]
        tot["dense_top1"] += qd[:1] == pd[:1]
        tot["sparse_top1"] += qs[:1] == ps[:1]
        tot["dense_ovl"] += overlap(qd, pd)
        tot["sparse_ovl"] += overlap(qs, ps)
        tot["fused_order"] += qf == pf
    n = len(reqs)
    print(f"\n{n} requirements")
    print(f"  dense : top-1 same {tot['dense_top1']}/{n}, top-10 overlap {tot['dense_ovl'] / n:.1%}")
    print(f"  sparse: top-1 same {tot['sparse_top1']}/{n}, top-10 overlap {tot['sparse_ovl'] / n:.1%}")
    print(f"  fused : identical order {tot['fused_order']}/{n}")
    print("\nDense ~100% but sparse low → sparse scoring (modifier) differs."
          "\nBoth ~100% but fused order low → RRF constant differs (try --rrf-k 60 in export_index.py)."
          "\nDense low → distance metric or vector name differs.")


if __name__ == "__main__":
    main()
