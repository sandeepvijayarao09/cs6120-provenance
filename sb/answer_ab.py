"""Does the graph step give better answers, not just a different ranking?

Every test question comes with the answer I wrote in the note (held out of the index), so both
contexts can be checked against it:

1. Evidence (all test questions, no LLM): how close the 5 sections sent to the model get to the
   written answer (max cosine), flat search vs. graph search.
2. Answers (a sample, Claude Haiku 5.5): answer from each context, then a grader that sees only the
   question, the written answer and one candidate scores it 0 (wrong), 1 (partial) or 2 (correct).
   The grader never knows which system wrote the answer.

Usage: python -m sb.answer_ab [n_sample]   -> results/answer_ab.json
"""
import json, random, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import app
from sb.judge import grade
from sb.evaluate import split, boot

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
brain = app.brain
qa = [q for q in map(json.loads, open("data/qa.jsonl")) if split(q["note"]) == "test" and q["answer"]]


def contexts(q, qv):
    flat_notes, best = brain.flat(q, qv=qv)[:2]
    graph_notes, gbest = brain.graph(q, qv=qv)
    pick = lambda notes, b: [dict(note=n, title=brain.notes[n]["title"], text=brain.sections[b[n]]["text"], sid=b[n])
                             for n in notes[:5]]
    return pick(flat_notes, best), pick(graph_notes, gbest)


# ---------- 1. evidence, all test questions ----------
ans_vecs = brain.model.encode([q["answer"] for q in qa], normalize_embeddings=True, batch_size=64)
rows = []
for q, av in zip(qa, ans_vecs):
    qv = brain.embed(q["question"])
    f, g = contexts(q["question"], qv)
    ev = lambda ctx: float(max(brain.emb[brain.pos[c["sid"]]] @ av for c in ctx))
    rows.append(dict(q=q, flat=f, graph=g, ev_flat=ev(f), ev_graph=ev(g),
                     note_flat=q["note"] in {c["note"] for c in f}, note_graph=q["note"] in {c["note"] for c in g},
                     same={c["note"] for c in f} == {c["note"] for c in g}))
ef, eg = [r["ev_flat"] for r in rows], [r["ev_graph"] for r in rows]
d, lo, hi = boot(ef, eg)
evidence = dict(n=len(rows), flat=float(np.mean(ef)), graph=float(np.mean(eg)), diff=[d, lo, hi],
                graph_closer=float(np.mean([b > a + 1e-6 for a, b in zip(ef, eg)])),
                flat_closer=float(np.mean([a > b + 1e-6 for a, b in zip(ef, eg)])),
                same_context=float(np.mean([r["same"] for r in rows])),
                answer_note_in_context=dict(flat=float(np.mean([r["note_flat"] for r in rows])),
                                            graph=float(np.mean([r["note_graph"] for r in rows]))))
print("evidence", json.dumps(evidence, indent=1))


# ---------- 2. answers, a sample ----------
sample = random.Random(0).sample(rows, N)


def run(r):
    q = r["q"]
    fa = app.generate(q["question"], r["flat"])
    ga = fa if r["same"] else app.generate(q["question"], r["graph"])  # same 5 notes: same answer
    fs = grade(q["question"], q["answer"], fa)
    gs = fs if r["same"] else grade(q["question"], q["answer"], ga)
    return dict(question=q["question"], note=q["note"], same=r["same"], flat_answer=fa, graph_answer=ga,
                flat_score=fs, graph_score=gs, flat_notes=[c["title"] for c in r["flat"]],
                graph_notes=[c["title"] for c in r["graph"]])


with ThreadPoolExecutor(8) as ex:
    out = list(ex.map(run, sample))


def summary(rs):
    fs, gs = [r["flat_score"] for r in rs], [r["graph_score"] for r in rs]
    d, lo, hi = boot(fs, gs)
    return dict(n=len(rs), flat_mean=float(np.mean(fs)), graph_mean=float(np.mean(gs)), diff=[d, lo, hi],
                flat_correct=float(np.mean([s == 2 for s in fs])), graph_correct=float(np.mean([s == 2 for s in gs])),
                graph_better=sum(b > a for a, b in zip(fs, gs)), flat_better=sum(a > b for a, b in zip(fs, gs)),
                tie=sum(a == b for a, b in zip(fs, gs)))


answers = dict(all=summary(out), differing_context=summary([r for r in out if not r["same"]]))
print("answers", json.dumps(answers, indent=1))
json.dump(dict(evidence=evidence, answers=answers, rows=out), open("results/answer_ab.json", "w"), indent=1)
