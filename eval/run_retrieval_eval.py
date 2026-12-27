"""Retrieval evaluation at article level.

python eval/run_retrieval_eval.py [--modes bm25,dense,hybrid,hybrid_rerank] [--tag minilm]

For each answerable question the gold article should appear near the top of the ranking (chunks collapsed to articles).
For every question (answerable or not) the best reranker score is stored, to calibrate the abstain threshold.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from newsrag.config import Settings  # noqa: E402
from newsrag.netfix import use_system_certs  # noqa: E402
from newsrag.retrieval import Retriever, article_ranking  # noqa: E402


def load_questions():
    return [json.loads(line) for line in open(ROOT / "eval" / "questions.jsonl", encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="bm25,dense,hybrid,hybrid_rerank")
    ap.add_argument("--tag", default="minilm")
    a = ap.parse_args()
    use_system_certs()
    r = Retriever(Settings())
    qs = load_questions()
    out = {"tag": a.tag, "embed_model": r.s.embed_model, "n_answerable": sum(q["answerable"] for q in qs), "modes": {}, "scores": []}
    for mode in a.modes.split(","):
        rows = []
        t_all = []
        for q in qs:
            t = time.perf_counter()
            hits = r.search(q["question"], mode=mode, k=10)
            t_all.append(time.perf_counter() - t)
            ranking = article_ranking(hits)
            if q["answerable"]:
                gold = q["gold"][0]
                rank = ranking.index(gold) + 1 if gold in ranking else None
                rows.append({"id": q["id"], "kind": q["kind"], "rank": rank})
            if mode == "hybrid_rerank":
                out["scores"].append({"id": q["id"], "answerable": q["answerable"], "top": hits[0].rerank_score if hits else None})

        def agg(sub):
            n = len(sub)
            hit = lambda k: sum(1 for x in sub if x["rank"] and x["rank"] <= k) / n
            mrr = sum(1 / x["rank"] for x in sub if x["rank"]) / n
            return {"n": n, "hit@1": hit(1), "hit@3": hit(3), "hit@5": hit(5), "mrr": mrr}

        out["modes"][mode] = {
            "all": agg(rows),
            "specific": agg([x for x in rows if x["kind"] == "specific"]),
            "semantic": agg([x for x in rows if x["kind"] == "semantic"]),
            "ms_per_query": 1000 * sum(t_all) / len(t_all),
            "misses": [x["id"] for x in rows if not x["rank"] or x["rank"] > 5],
        }
        m = out["modes"][mode]["all"]
        print(f'{mode:14s} hit@1 {m["hit@1"]:.2f}  hit@3 {m["hit@3"]:.2f}  hit@5 {m["hit@5"]:.2f}  MRR {m["mrr"]:.3f}  {out["modes"][mode]["ms_per_query"]:.0f} ms/query', flush=True)
    (ROOT / "eval" / f"results_{a.tag}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
