"""Tune retrieval on the dev split only: hit@k = the note(s) holding the answer are in the top k.

interview: the note the question came from.  two-note: both note A and its hidden prerequisite B.
No LLM is used, so this costs nothing to run.
Usage: python -m sb.tune_fusion        dev grid      -> results/tune_fusion.txt
       python -m sb.tune_fusion test   final check   -> results/retrieval_test.txt
"""
import itertools, json, sys
import numpy as np
from sb.retrieve import Brain
from sb.evaluate import split

brain = Brain(reranker=None)
PART = sys.argv[1] if len(sys.argv) > 1 else "dev"
qa = [q for q in map(json.loads, open("data/qa.jsonl")) if split(q["note"]) == PART and q["answer"]]
mh = [q for q in map(json.loads, open("data/multihop_dev.jsonl" if PART == "dev" else "data/multihop.jsonl"))
      if not q["leaked"]]
items = [("interview", q["question"], [q["note"]]) for q in qa] + [("two-note", q["question"], [q["a"], q["b"]]) for q in mh]
vecs = [brain.embed(q) for _, q, _ in items]


def hits(rank_fn):
    out = {}
    rankings = [rank_fn(q, qv) for (_, q, _), qv in zip(items, vecs)]
    for kind in ("interview", "two-note"):
        for k in (5, 8, 12, 15):
            out[f"{kind}@{k}"] = 100 * np.mean([all(n in r[:k] for n in need)
                                                for (kd, _, need), r in zip(items, rankings) if kd == kind])
    return out


lines = [f"{PART}: {sum(k == 'interview' for k, _, _ in items)} interview, {sum(k == 'two-note' for k, _, _ in items)} two-note"]
OLD = dict(depth=100, dense_weight=1, top_sections=1)
runs = {"flat, old (depth 100, equal weights, best section)":
            lambda q, qv: brain.flat(q, qv=qv, **OLD)[0],
        "flat, new (depth 200, vector 0.5, top-3 sum)": lambda q, qv: brain.flat(q, qv=qv)[0]}
if PART == "test":  # only the before/after systems, never tuned here
    runs["graph, old (old flat + seeds 5, alpha 0.5)"] = \
        lambda q, qv: brain.graph(q, k=30, seeds=5, alpha=0.5, flat_kw=OLD, qv=qv)[0]
    runs["graph, new (new flat + seeds 8, alpha 0.3)"] = lambda q, qv: brain.graph(q, k=30, qv=qv)[0]
else:
    for seeds, alpha, w in itertools.product((3, 5, 8), (0.3, 0.5, 0.7), (0.25, 0.5, 1.0)):
        runs[f"graph seeds={seeds} alpha={alpha} walk_weight={w}"] = \
            lambda q, qv, s=seeds, a=alpha, w=w: brain.graph(q, k=30, seeds=s, alpha=a, walk_weight=w, qv=qv)[0]
for name, fn in runs.items():
    h = hits(fn)
    lines.append(f"{name:52} " + "  ".join(f"{k} {v:.1f}" for k, v in h.items()))
    print(lines[-1], flush=True)
open("results/tune_fusion.txt" if PART == "dev" else "results/retrieval_test.txt", "w").write("\n".join(lines) + "\n")
