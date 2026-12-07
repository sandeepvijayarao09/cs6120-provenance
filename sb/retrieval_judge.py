"""Retrieval judged by Claude Opus 5.5: does the context contain what the answer needs?

For each question, the 8 notes flat search would send and the 8 notes graph search would send are shown
(separately, never side by side) to Opus with the reference answer. Opus scores the context:
  2 = every key point of the reference answer is in the sources
  1 = some key points are
  0 = none are
This checks retrieval only: no answer is written, so the model's own knowledge can't fill gaps.

Questions: all two-note questions (data/multihop.jsonl) + 100 interview questions (test split).
Usage: python -m sb.retrieval_judge   -> results/retrieval_judge.json
"""
import json, random
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from pydantic import BaseModel
import app
from sb.evaluate import split, boot

JUDGE, K = "claude-opus-5-5", 8
brain = app.brain

qa = [q for q in map(json.loads, open("data/qa.jsonl")) if split(q["note"]) == "test" and q["answer"]]
mh = [q for q in map(json.loads, open("data/multihop.jsonl")) if not q["leaked"]]
items = [dict(kind="two-note", question=q["question"], reference=q["answer"]) for q in mh]
items += [dict(kind="interview", question=q["question"], reference=q["answer"]) for q in random.Random(3).sample(qa, 100)]


class Verdict(BaseModel):
    score: int        # 0, 1 or 2
    needed: list[int]  # source numbers that hold the key points
    reason: str


def judge(question, reference, sources):
    ctx = "\n\n".join(f"[{i + 1}] {s['title']}: {s['text'][:app.CONTEXT_CHARS]}" for i, s in enumerate(sources))
    r = app.claude.messages.parse(
        model=JUDGE, max_tokens=4000, output_config={"effort": "low"}, output_format=Verdict,
        messages=[{"role": "user", "content":
                   "You are checking a search system. Below are the sources it retrieved for a question, and "
                   "a reference answer. Judge only whether the sources contain the information needed to write "
                   "the reference answer. Ignore what you know yourself.\n"
                   "score 2: every key point of the reference answer is stated in the sources.\n"
                   "score 1: some key points are in the sources, others are missing.\n"
                   "score 0: none of the key points are in the sources.\n"
                   "List the source numbers that hold key points, and give a one-sentence reason.\n\n"
                   f"Question: {question}\n\nReference answer: {reference}\n\nSources:\n{ctx}"}])
    return r.parsed_output


def contexts(it):  # retrieval runs here, one question at a time
    qv = brain.embed(it["question"])
    fn, fb = brain.flat(it["question"], qv=qv)[:2]
    gn, gb = brain.graph(it["question"], qv=qv)
    pick = lambda notes, b: [dict(note=n, title=brain.notes[n]["title"], text=brain.sections[b[n]]["text"]) for n in notes[:K]]
    return pick(fn, fb), pick(gn, gb)


def run(pair):  # only the judge calls run in parallel
    it, (f, g) = pair
    fn = [s["note"] for s in f]
    same = {s["note"] for s in f} == {s["note"] for s in g}
    vf = judge(it["question"], it["reference"], f)
    vg = vf if same else judge(it["question"], it["reference"], g)
    return dict(kind=it["kind"], question=it["question"], same=same, flat=vf.score, graph=vg.score,
                flat_reason=vf.reason, graph_reason=vg.reason, flat_notes=[s["title"] for s in f],
                graph_notes=[s["title"] for s in g], graph_only=[s["title"] for s in g if s["note"] not in set(fn)])


ctxs = [contexts(it) for it in items]
with ThreadPoolExecutor(8) as ex:
    rows = list(ex.map(run, zip(items, ctxs)))


def summary(rs):
    f, g = [r["flat"] for r in rs], [r["graph"] for r in rs]
    return dict(n=len(rs), flat=float(np.mean(f)), graph=float(np.mean(g)), diff=boot(f, g),
                flat_full=float(np.mean([x == 2 for x in f])), graph_full=float(np.mean([x == 2 for x in g])),
                flat_none=float(np.mean([x == 0 for x in f])), graph_none=float(np.mean([x == 0 for x in g])),
                graph_better=sum(b > a for a, b in zip(f, g)), flat_better=sum(a > b for a, b in zip(f, g)),
                tie=sum(a == b for a, b in zip(f, g)), same_context=sum(r["same"] for r in rs))


out = {kind: summary([r for r in rows if r["kind"] == kind]) for kind in ("two-note", "interview")}
out["all"] = summary(rows)
for k, v in out.items():
    print(f"{k:10} n={v['n']}  flat {v['flat']:.3f}  graph {v['graph']:.3f}  diff {v['diff'][0]:+.3f} "
          f"[{v['diff'][1]:+.3f}, {v['diff'][2]:+.3f}]  fully covered {v['flat_full']:.0%} -> {v['graph_full']:.0%}  "
          f"graph better {v['graph_better']} / flat better {v['flat_better']} / tie {v['tie']}")
json.dump(dict(judge=JUDGE, k=K, summary=out, rows=rows), open("results/retrieval_judge.json", "w"), indent=1)
