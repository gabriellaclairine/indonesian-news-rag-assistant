"""End-to-end check of the deployed configuration (no LLM): does each question get the right outcome?

answerable question -> not abstained and gold article among the cited sources
unanswerable        -> abstained
"""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from newsrag.netfix import use_system_certs  # noqa: E402
from newsrag.service import Service  # noqa: E402

use_system_certs()
svc = Service(llm=None)
qs = [json.loads(l) for l in open(ROOT / "eval" / "questions.jsonl", encoding="utf-8")]
rows = []
for q in qs:
    t = time.perf_counter()
    r = svc.ask(q["question"])
    dt = time.perf_counter() - t
    cited = {s["article_id"] for s in r["sources"]}
    if q["answerable"]:
        ok = r["mode"] != "abstain" and bool(cited & set(q["gold"]))
    else:
        ok = r["mode"] == "abstain"
    rows.append({"id": q["id"], "answerable": q["answerable"], "ok": ok, "mode": r["mode"], "s": dt, "path": [t["node"] for t in r["trace"]]})
a = [r for r in rows if r["answerable"]]; u = [r for r in rows if not r["answerable"]]
summary = {
    "answerable_correct": f'{sum(r["ok"] for r in a)}/{len(a)}',
    "unanswerable_abstained": f'{sum(r["ok"] for r in u)}/{len(u)}',
    "mean_s": round(sum(r["s"] for r in rows) / len(rows), 2),
    "failures": [r["id"] for r in rows if not r["ok"]],
}
print(summary)
(ROOT / "eval" / "results_end_to_end.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
