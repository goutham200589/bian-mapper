"""
parity_check.py — confirm the packaged retrieval matches the original Qdrant retrieval.

Run on the machine that has BOTH the original project (retrieval/pipeline.py + Qdrant)
and the package installed (pip install -e .).

  python tools/parity_check.py --pipeline-dir ~/bian-mapping-engine/bian-slm/retrieval \
      --requirements ~/bian-mapping-engine/bian-slm/data/splits_v3/val.jsonl --n 50

Pass criteria: identical top-20 sets on ≥ 95% of requirements and the same
top-1 on ≥ 98%. Small rank swaps deep in the list come from float16 storage / ties.
"""

import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline-dir", required=True, help="folder containing the original pipeline.py")
    ap.add_argument("--requirements", required=True, help=".jsonl with a 'requirement' field")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--quiet", action="store_true", help="don't print per-requirement diffs")
    ap.add_argument("--tie-break", choices=["id_asc", "id_desc", "insertion"],
                    help="override the index's tie-break to compare modes")
    args = ap.parse_args()
    if args.tie_break:
        import os
        os.environ["BIAN_TIE_BREAK"] = args.tie_break

    sys.path.insert(0, args.pipeline_dir)
    import pipeline as orig                      # original Qdrant pipeline
    from bian_mapper import retrieval as pkg     # packaged retrieval

    # share one BGE-M3 instance so only the index/fusion differs
    class Shared(pkg.Embedder):
        def _load(self):
            return orig.get_embed_model()
    emb = Shared()

    reqs = [json.loads(l)["requirement"] for l in Path(args.requirements).read_text().splitlines() if l.strip()]
    reqs = reqs[: args.n]
    same_set = same_top1 = same_order = 0
    for i, q in enumerate(reqs, 1):
        a = [c["name"] for c in orig.retrieve_candidates(q, k=args.k)]
        b = [c["name"] for c in pkg.retrieve_candidates(q, k=args.k, embedder=emb)]
        same_set += set(a) == set(b)
        same_top1 += a[:1] == b[:1]
        same_order += a == b
        if set(a) != set(b) and not args.quiet:
            print(f"[diff] {q[:70]}\n   only qdrant: {sorted(set(a) - set(b))}\n   only pkg:    {sorted(set(b) - set(a))}")
    n = len(reqs)
    import os
    print(f"\n{n} requirements   (tie-break: {os.environ.get('BIAN_TIE_BREAK') or pkg.load_meta().get('tie_break', 'insertion')})")
    print(f"  identical top-{args.k} set : {same_set}/{n}  ({same_set / n:.1%})")
    print(f"  identical order         : {same_order}/{n}  ({same_order / n:.1%})")
    print(f"  identical top-1         : {same_top1}/{n}  ({same_top1 / n:.1%})")
    ok = same_set / n >= 0.95 and same_top1 / n >= 0.98
    print("\nPASS" if ok else "\nFAIL — check RRF_K / prefetch / distance metric before publishing")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
