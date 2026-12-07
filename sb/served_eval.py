"""Answers from the self-served model (Ollama), scored with the same stage-by-stage judge as sb/rag_eval.py.

Exactly what the app does: graph search, top 15 notes, the app's prompt, the served model. Run in two steps so the
slow local generation and the paid judging are separate:
  LLM_URL=http://localhost:11434 python -m sb.served_eval gen gemma4:e2b        -> results/served/gemma4_e2b.jsonl
  LLM_URL=http://localhost:11434 python -m sb.served_eval gen qwen3:4b think
  python -m sb.served_eval judge gemma4:e2b [judge model, default Haiku 5.5]  -> results/served/gemma4_e2b_judged.json
Questions: 60 two-note + 60 interview from the test split (same sampling as sb/rag_eval.py).
"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import app
from sb.rag_eval import load, judge

N = 60
os.makedirs("results/served", exist_ok=True)
step, model = sys.argv[1], sys.argv[2]
path = f"results/served/{model.replace(':', '_')}"
items = [it for it in load("test") if it["kind"] == "two-note"][:N] + [it for it in load("test") if it["kind"] == "interview"][:N]

if step == "gen":  # one question at a time: the local model serves one request at a time anyway
    app.LLM_MODEL, app.LLM_THINK = model, "think" in sys.argv[3:]
    done = {json.loads(l)["question"] for l in open(path + ".jsonl")} if os.path.exists(path + ".jsonl") else set()
    with open(path + ".jsonl", "a") as f:
        for it in items:
            if it["question"] in done:
                continue
            t0 = time.time()
            sources = app.brain.search(it["question"], k=app.CONTEXT_NOTES)
            t1 = time.time()
            answer = app.generate(it["question"], sources)
            t2 = time.time()
            checks = app.check(answer, sources)
            f.write(json.dumps(dict(kind=it["kind"], question=it["question"], reference=it["reference"],
                                    need=it["need"], notes=[s["note"] for s in sources], answer=answer,
                                    retrieval_s=t1 - t0, generation_s=t2 - t1,
                                    sentences=len(checks), flagged=sum(c["flag"] is not None for c in checks),
                                    sources=[dict(title=s["title"], text=s["text"][:app.CONTEXT_CHARS]) for s in sources])) + "\n")
            f.flush()
            print(f"{it['kind']:9} {t2 - t1:5.1f}s  {answer[:80]!r}", flush=True)

elif step == "judge":
    jm = sys.argv[3] if len(sys.argv) > 3 else "claude-haiku-5-5"
    rows = [json.loads(l) for l in open(path + ".jsonl")]
    with ThreadPoolExecutor(8) as ex:
        verdicts = list(ex.map(lambda r: judge(r["question"], r["reference"], r["sources"], r["answer"], model=jm), rows))
    for r, v in zip(rows, verdicts):
        r.update(v.model_dump(), hit=all(n in r["notes"] for n in r["need"]), refusal=app.is_refusal(r["answer"]),
                 faith=1.0 if v.claims == 0 else 1 - min(v.unsupported, v.claims) / v.claims)

    def stats(rs):
        m = lambda f: round(100 * float(np.mean([f(r) for r in rs])), 1)
        return dict(n=len(rs), hit=m(lambda r: r["hit"]), context_recall=m(lambda r: r["context_recall"] == 2),
                    faithfulness=m(lambda r: r["faith"]), relevance=m(lambda r: r["relevance"] == 2),
                    correctness=m(lambda r: r["correctness"] == 2), correct_or_partial=m(lambda r: r["correctness"] >= 1),
                    citations=m(lambda r: r["citations_ok"]), refusal=m(lambda r: r["refusal"]),
                    flagged_sentences=m(lambda r: r["flagged"] / max(r["sentences"], 1)),
                    gen_p50_s=round(float(np.median([r["generation_s"] for r in rs])), 1),
                    gen_p95_s=round(float(np.percentile([r["generation_s"] for r in rs], 95)), 1))
    out = {k: stats([r for r in rows if r["kind"] == k]) for k in ("two-note", "interview")} | {"all": stats(rows)}
    for k, s in out.items():
        print(f"{model} {k:9} " + "  ".join(f"{a} {b}" for a, b in s.items()))
    json.dump(dict(model=model, judge=jm, summary=out, rows=rows), open(path + "_judged.json", "w"), indent=1)
