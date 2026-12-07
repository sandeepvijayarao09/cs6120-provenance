"""Graph vs. no graph, answers written and graded by a chosen model (default Claude Opus 5.5).

Same question, same model, same prompt; only the 8 notes in the context differ (flat search vs. graph
search). The grader sees the question, the reference answer and one answer, never which system wrote it.

Questions: 150 two-note questions (data/multihop.jsonl) + 100 interview questions (test split).
Usage: python -m sb.answer_graph_ab [model]   -> results/answer_graph_ab_<model>.json
"""
import json, random, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import app
from sb.evaluate import split, boot
from sb.judge import grade

MODEL = sys.argv[1] if len(sys.argv) > 1 else "claude-opus-5-5"
K = 8
brain = app.brain

qa = [q for q in map(json.loads, open("data/qa.jsonl")) if split(q["note"]) == "test" and q["answer"]]
mh = [q for q in map(json.loads, open("data/multihop.jsonl")) if not q["leaked"]]
items = [dict(kind="two-note", question=q["question"], reference=q["answer"]) for q in random.Random(4).sample(mh, 150)]
items += [dict(kind="interview", question=q["question"], reference=q["answer"]) for q in random.Random(4).sample(qa, 100)]


def contexts(it):  # retrieval, one question at a time
    qv = brain.embed(it["question"])
    fn, fb = brain.flat(it["question"], qv=qv)[:2]
    gn, gb = brain.graph(it["question"], qv=qv)
    pick = lambda notes, b: [dict(note=n, title=brain.notes[n]["title"], text=brain.sections[b[n]]["text"]) for n in notes[:K]]
    return pick(fn, fb), pick(gn, gb)


def answer(question, sources):
    r = app.claude.messages.create(model=MODEL, max_tokens=16000, output_config={"effort": "low"},
                                   messages=[{"role": "user", "content": app.make_prompt(question, sources)}])
    return "".join(b.text for b in r.content if b.type == "text") if r.stop_reason != "refusal" else ""


def run(pair):
    it, (f, g) = pair
    same = {s["note"] for s in f} == {s["note"] for s in g}
    fa = answer(it["question"], f)
    ga = fa if same else answer(it["question"], g)
    fs = grade(it["question"], it["reference"], fa, model=MODEL)
    gs = fs if same else grade(it["question"], it["reference"], ga, model=MODEL)
    return dict(kind=it["kind"], question=it["question"], same=same, flat=fs, graph=gs, flat_answer=fa,
                graph_answer=ga, graph_only=[s["title"] for s in g if s["note"] not in {x["note"] for x in f}])


ctxs = [contexts(it) for it in items]
with ThreadPoolExecutor(8) as ex:
    rows = list(ex.map(run, zip(items, ctxs)))


def summary(rs):
    f, g = [r["flat"] for r in rs], [r["graph"] for r in rs]
    return dict(n=len(rs), flat=float(np.mean(f)), graph=float(np.mean(g)), diff=boot(f, g),
                flat_correct=float(np.mean([x == 2 for x in f])), graph_correct=float(np.mean([x == 2 for x in g])),
                graph_better=sum(b > a for a, b in zip(f, g)), flat_better=sum(a > b for a, b in zip(f, g)),
                tie=sum(a == b for a, b in zip(f, g)), same_context=sum(r["same"] for r in rs))


out = {k: summary([r for r in rows if r["kind"] == k]) for k in ("two-note", "interview")}
out["all"] = summary(rows)
for k, v in out.items():
    print(f"{k:10} n={v['n']}  flat {v['flat']:.3f}  graph {v['graph']:.3f}  diff {v['diff'][0]:+.3f} "
          f"[{v['diff'][1]:+.3f}, {v['diff'][2]:+.3f}]  correct {v['flat_correct']:.0%} -> {v['graph_correct']:.0%}  "
          f"graph better {v['graph_better']} / flat better {v['flat_better']} / tie {v['tie']}")
json.dump(dict(model=MODEL, k=K, summary=out, rows=rows), open(f"results/answer_graph_ab_{MODEL}.json", "w"), indent=1)
