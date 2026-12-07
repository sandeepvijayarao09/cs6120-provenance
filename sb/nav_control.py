"""Fair control for graph_value.py navigation: a flat list as long as the graph view (list + linked notes).
Usage: python -m sb.nav_control   -> results/nav_control.txt"""
import json, numpy as np, sys

from sb.retrieve import Brain
from sb.evaluate import split, boot
b = Brain(reranker=None)
qa = [q for q in map(json.loads, open("data/qa.jsonl")) if split(q["note"]) == "test" and q["answer"]]
NV = {n: b.emb[[b.pos[s] for s in b.by_note[n]]].max(0) for n in b.notes if b.by_note[n]}
for k, top, shown in ((8, 3, 12), (8, 3, 4), (8, 1, 5), (5, 3, 4)):
    g_hit, f_same, size = [], [], []
    for q in qa:
        qv = b.embed(q["question"])

        fl = b.flat(q["question"], k=200, qv=qv)[0]
        g = b.graph(q["question"], k=30, qv=qv)[0]
        reach = set(g[:k])
        for n in g[:top]:
            nb = [m for m in b.G[n] if m in NV]
            reach |= set(sorted(nb, key=lambda m: -float(NV[m] @ qv))[:shown])
        g_hit.append(float(q["note"] in reach)); size.append(len(reach))
        f_same.append(float(q["note"] in fl[:len(reach)]))  # flat list with as many notes as the graph view shows
    d, lo, hi = boot(f_same, g_hit)
    print(f"k={k} top={top} shown={shown}: graph view {np.mean(g_hit):.1%} (avg {np.mean(size):.1f} notes)  flat list of same length {np.mean(f_same):.1%}  diff {d:+.3f} [{lo:+.3f},{hi:+.3f}]", flush=True)
