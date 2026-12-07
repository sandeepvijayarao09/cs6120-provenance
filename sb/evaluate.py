"""Retrieval eval on the 4,162 interview questions (held out of the index).

The relevant document for a question is the note it came from.
Split by note: 20% dev (tuning), 80% test (reported once).
Usage: python -m sb.evaluate dev|test [--rerank]
"""
import hashlib, json, math, random, sys, time
import numpy as np
from sb.retrieve import Brain


# The split was drawn once by md5 of each note's id and is saved in split.json, so the released
# vaults land in the same dev/test split as the reported results.
SPLIT = json.load(open(__file__.replace("evaluate.py", "split.json")))


def split(note):
    return SPLIT.get(note) or ("dev" if int(hashlib.md5(note.encode()).hexdigest(), 16) % 5 == 0 else "test")


PREREQS = {}
for e in map(json.loads, open("data/edges.jsonl")):
    if e["type"] == "prereq":
        PREREQS.setdefault(e["dst"], set()).add(e["src"])


def metrics(note, ranked):
    """Answer-note metrics, plus context recall: share of {note + its prerequisites} in the top 10."""
    top = ranked[:10]
    rank = top.index(note) + 1 if note in top else None
    rel = {note} | PREREQS.get(note, set())
    return dict(r10=float(rank is not None), mrr=1 / rank if rank else 0.0,
                ndcg=1 / math.log2(rank + 1) if rank else 0.0, ctx=len(rel & set(top)) / len(rel))


def boot(a, b, n=2000, seed=0):
    """Paired bootstrap 95% CI for mean(b - a)."""
    d, rng = np.array(b) - np.array(a), np.random.default_rng(seed)
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run(part, use_rerank, systems, limit=None):
    qa = [q for q in map(json.loads, open("data/qa.jsonl")) if split(q["note"]) == part]
    if limit:
        qa = random.Random(0).sample(qa, limit)
    brain = Brain(reranker="BAAI/bge-reranker-base" if use_rerank else None)
    res = {s: [] for s in systems}
    lat = {s: [] for s in systems}
    for q in qa:
        qv = brain.embed(q["question"])
        for s, fn in systems.items():
            t = time.time()
            notes = fn(brain, q["question"], qv)
            lat[s].append(time.time() - t)
            res[s].append(metrics(q["note"], notes))
    print(f"{part}: {len(qa)} questions")
    base = next(iter(systems))
    for s in systems:
        m = {k: np.mean([r[k] for r in res[s]]) for k in ("r10", "mrr", "ndcg", "ctx")}
        line = (f"{s:14} R@10 {m['r10']:.3f}  MRR {m['mrr']:.3f}  nDCG@10 {m['ndcg']:.3f}  ctx@10 {m['ctx']:.3f}"
                f"  p50 {1000*np.median(lat[s]):.0f}ms p95 {1000*np.percentile(lat[s],95):.0f}ms")
        if s != base:
            for k in ("ndcg", "ctx"):
                d, lo, hi = boot([r[k] for r in res[base]], [r[k] for r in res[s]])
                line += f"  Δ{k} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        print(line)
    return res


OLD = dict(depth=100, dense_weight=1, top_sections=1)  # fusion before the dev tuning in sb/tune_fusion.py
SYSTEMS = {
    "flat-old": lambda b, q, qv: b.flat(q, qv=qv, **OLD)[0],
    "graph-old": lambda b, q, qv: b.graph(q, qv=qv, seeds=5, alpha=0.5, flat_kw=OLD)[0],
    "flat": lambda b, q, qv: b.flat(q, qv=qv)[0],
    "graph": lambda b, q, qv: b.graph(q, qv=qv)[0],                  # walk on the local neighbourhood (1 hop)
    "graph-global": lambda b, q, qv: b.graph(q, qv=qv, hops=0)[0],   # walk on the whole graph
}
RERANK = {
    "flat+rerank": lambda b, q, qv: b.rerank(q, *b.flat(q, qv=qv)[:2]),
    "graph+rerank": lambda b, q, qv: b.rerank(q, *b.graph(q, qv=qv)),
}

if __name__ == "__main__":
    part, rr = sys.argv[1], "--rerank" in sys.argv
    run(part, rr, {**SYSTEMS, **(RERANK if rr else {})}, limit=400 if rr else None)
