"""Which model should write the answers? Same questions, same 8-note graph context, only the model changes.

Questions: 100 interview questions (test split) + 50 two-note questions (data/multihop.jsonl), each with
a reference answer. Every answer is graded 0/1/2 by one fixed grader (Claude Opus 5.5), which never
sees which model wrote it. Also recorded: latency and cost per answer.

Usage: python -m sb.compare_models   -> results/compare_models.json
"""
import json, random, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import requests
import app
from sb.evaluate import split, boot
from sb.judge import grade

GRADER = "claude-opus-5-5"
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}  # $ per M tokens
MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "gemma4:e2b"]
OLLAMA = "http://localhost:11434/v1"
brain = app.brain

qa = [q for q in map(json.loads, open("data/qa.jsonl")) if split(q["note"]) == "test" and q["answer"]]
mh = [q for q in map(json.loads, open("data/multihop.jsonl")) if not q["leaked"]]
items = [dict(kind="interview", question=q["question"], reference=q["answer"]) for q in random.Random(2).sample(qa, 100)]
items += [dict(kind="two-note", question=q["question"], reference=q["answer"]) for q in random.Random(2).sample(mh, 50)]
for it in items:  # the context the app would send
    it["prompt"] = app.make_prompt(it["question"], brain.search(it["question"], k=app.CONTEXT_NOTES))


def answer(model, prompt):
    t = time.time()
    if model in PRICE:
        r = app.claude.messages.create(model=model, max_tokens=16000, output_config={"effort": "low"},
                                       messages=[{"role": "user", "content": prompt}])
        text = "".join(b.text for b in r.content if b.type == "text") if r.stop_reason != "refusal" else ""
        p_in, p_out = PRICE[model]
        cost = (r.usage.input_tokens * p_in + r.usage.output_tokens * p_out) / 1e6
    else:  # local model on Ollama: no API cost
        r = requests.post(f"{OLLAMA}/chat/completions", timeout=300,
                          json={"model": model, "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        text, cost = r.json()["choices"][0]["message"]["content"], 0.0
    return dict(text=text, seconds=time.time() - t, cost=cost)


rows = {m: [] for m in MODELS}
for m in MODELS:
    workers = 8 if m in PRICE else 1  # the local model runs one request at a time
    with ThreadPoolExecutor(workers) as ex:
        outs = list(ex.map(lambda it: answer(m, it["prompt"]), items))
    with ThreadPoolExecutor(8) as ex:
        scores = list(ex.map(lambda p: grade(p[0]["question"], p[0]["reference"], p[1]["text"], model=GRADER), zip(items, outs)))
    for it, o, s in zip(items, outs, scores):
        rows[m].append(dict(kind=it["kind"], question=it["question"], answer=o["text"], score=s,
                            seconds=o["seconds"], cost=o["cost"]))
    print(m, "done", flush=True)


def stats(rs):
    s = [r["score"] for r in rs]
    return dict(n=len(rs), score=float(np.mean(s)), correct=float(np.mean([x == 2 for x in s])),
                wrong=float(np.mean([x == 0 for x in s])), p50_s=float(np.median([r["seconds"] for r in rs])),
                p95_s=float(np.percentile([r["seconds"] for r in rs], 95)), cost_per_answer=float(np.mean([r["cost"] for r in rs])))


table = {m: dict(all=stats(rs), interview=stats([r for r in rs if r["kind"] == "interview"]),
                 two_note=stats([r for r in rs if r["kind"] == "two-note"])) for m, rs in rows.items()}
base = [r["score"] for r in rows["claude-haiku-5-5"]]
for m in MODELS[1:]:  # paired difference vs. Haiku, the model the app uses
    table[m]["vs_haiku"] = boot(base, [r["score"] for r in rows[m]])
for m, t in table.items():
    a = t["all"]
    print(f"{m:18} score {a['score']:.2f}  correct {a['correct']:.0%}  wrong {a['wrong']:.0%}  "
          f"interview {t['interview']['score']:.2f}  two-note {t['two_note']['score']:.2f}  "
          f"p50 {a['p50_s']:.1f}s p95 {a['p95_s']:.1f}s  ${a['cost_per_answer']:.4f}/answer  {t.get('vs_haiku', '')}")
json.dump(dict(grader=GRADER, table=table, rows=rows), open("results/compare_models.json", "w"), indent=1)
