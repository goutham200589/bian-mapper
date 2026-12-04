"""
eval_with_package.py — run the project's eval/score.py, but with the PACKAGE's retrieval
instead of Qdrant. This is the release gate: what users get end to end.

  cd ~/bian-mapping-engine
  python ~/bian-mapper/tools/eval_with_package.py --gold eval/gold_set.json \
      --model bian-qwen3-4b-v2 --output eval/results/pkg_gold.json
  python eval/score.py --compare eval/results/ft2_gold.json eval/results/pkg_gold.json
"""

import runpy
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import retrieval.pipeline as P            # noqa: E402  (the project's pipeline, as score.py imports it)
from bian_mapper import retrieval as pkg  # noqa: E402


class Shared(pkg.Embedder):
    def _load(self):
        return P.get_embed_model()


_emb = Shared()
P.retrieve_candidates = lambda query, k=20: pkg.retrieve_candidates(query, k=k, embedder=_emb)

sys.argv = [str(ROOT / "eval" / "score.py")] + sys.argv[1:]
runpy.run_path(str(ROOT / "eval" / "score.py"), run_name="__main__")
