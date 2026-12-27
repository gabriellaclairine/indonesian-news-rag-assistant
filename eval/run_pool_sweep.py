"""How many fused candidates need reranking? Sweeps the rerank pool size (accuracy vs latency)."""
import dataclasses, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from newsrag.config import Settings  # noqa: E402
from newsrag.netfix import use_system_certs  # noqa: E402
from newsrag.retrieval import Retriever, article_ranking  # noqa: E402

use_system_certs()
qs = [json.loads(l) for l in open(ROOT / "eval" / "questions.jsonl", encoding="utf-8")]
base = Retriever(Settings())
res = {}
for pool in [6, 10, 15, 20]:
    base.s = dataclasses.replace(base.s, k_rerank=pool)
    ranks, ts, ans, una = [], [], [], []
    for q in qs:
        t = time.perf_counter(); hits = base.search(q["question"], mode="hybrid_rerank", k=5); ts.append(time.perf_counter() - t)
        if q["answerable"]:
            rk = article_ranking(hits); g = q["gold"][0]
            ranks.append(rk.index(g) + 1 if g in rk else None); ans.append(hits[0].rerank_score)
        else:
            una.append(hits[0].rerank_score)
    n = len(ranks)
    res[pool] = {"hit@1": sum(1 for r in ranks if r == 1) / n, "hit@5": sum(1 for r in ranks if r) / n, "min_ans": min(ans), "max_unans": max(una), "s_per_q": sum(ts) / len(ts)}
    print(pool, {k: round(v, 2) for k, v in res[pool].items()}, flush=True)
(ROOT / "eval" / "results_pool_sweep.json").write_text(json.dumps(res, indent=2))
