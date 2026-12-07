"""Where does the graph help? Flat search vs. graph search on the test split, no LLM needed.

1. Background per note sent: share of {answer note + its prerequisites} in the top k (ctx@k), and for
   two-note questions whether the hidden prerequisite B is in the top k. If the graph reaches the same
   coverage with fewer notes, the prompt is shorter: cheaper and faster to answer.
2. Navigation: is the answer note in the list, or one click away? Flat search gives a list only. The graph
   view also shows each result's linked notes, so a note missed by the list can still be one click away.
   one click = among the 12 neighbours shown for one of the top 3 results, ranked by closeness to the question.
3. Which questions the graph ranks better or worse, with examples.

Usage: python -m sb.graph_value   -> results/graph_value.json, results/graph_value.txt
"""
import json, random
import numpy as np
from sb.retrieve import Brain
from sb.evaluate import split, PREREQS, boot

brain = Brain(reranker=None)
KS = (3, 5, 8, 10, 12, 15)
qa = [q for q in map(json.loads, open("data/qa.jsonl")) if split(q["note"]) == "test" and q["answer"]]
mh = [q for q in map(json.loads, open("data/multihop.jsonl")) if not q["leaked"]]
NV = {n: brain.emb[[brain.pos[s] for s in brain.by_note[n]]].max(0) for n in brain.notes if brain.by_note[n]}


def one_click(ranked, qv, k, top=3, shown=12):
    """Notes the user can reach: the top k list, plus the `shown` linked notes of each of the top 3,
    the links ranked by how close the linked note is to the question."""
    reach = set(ranked[:k])
    for n in ranked[:top]:
        nb = [m for m in brain.G[n] if m in NV]
        reach |= set(sorted(nb, key=lambda m: -float(NV[m] @ qv))[:shown])
    return reach


lines, out = [], {}
# ---------- interview questions ----------
rows = []
for q in qa:
    qv = brain.embed(q["question"])
    f, g = brain.flat(q["question"], k=30, qv=qv)[0], brain.graph(q["question"], k=30, qv=qv)[0]
    rel = {q["note"]} | PREREQS.get(q["note"], set())
    rank = lambda r: r.index(q["note"]) + 1 if q["note"] in r else 99
    row = dict(question=q["question"], note=q["note"], flat_rank=rank(f), graph_rank=rank(g), n_prereq=len(rel) - 1)
    for k in KS:
        row[f"ctx_flat@{k}"] = len(rel & set(f[:k])) / len(rel)
        row[f"ctx_graph@{k}"] = len(rel & set(g[:k])) / len(rel)
        row[f"bg_flat@{k}"] = len((rel - {q["note"]}) & set(f[:k]))  # prerequisite notes in the context
        row[f"bg_graph@{k}"] = len((rel - {q["note"]}) & set(g[:k]))
    for k in (5, 8):
        row[f"list_flat@{k}"] = q["note"] in f[:k]
        row[f"click_graph@{k}"] = q["note"] in one_click(g, qv, k)
    rows.append(row)

lines.append(f"test: {len(rows)} interview questions, {len(mh)} two-note questions\n")
lines.append("1. Background in the context (answer note + its prerequisites), flat vs graph")
for k in KS:
    a, b = [r[f"ctx_flat@{k}"] for r in rows], [r[f"ctx_graph@{k}"] for r in rows]
    d, lo, hi = boot(a, b)
    pa, pb = np.mean([r[f"bg_flat@{k}"] for r in rows]), np.mean([r[f"bg_graph@{k}"] for r in rows])
    lines.append(f"  k={k:2}  ctx flat {np.mean(a):.3f}  graph {np.mean(b):.3f}  diff {d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                 f"   prerequisite notes sent: flat {pa:.2f}  graph {pb:.2f}")
    out[f"ctx@{k}"] = dict(flat=float(np.mean(a)), graph=float(np.mean(b)), diff=[d, lo, hi],
                           prereqs_flat=float(pa), prereqs_graph=float(pb))
flat_ctx = {k: out[f"ctx@{k}"]["flat"] for k in KS}

# notes needed: smallest j where graph ctx@j >= flat ctx@k, using the k grid only
need = {}
for k in KS:
    js = [j for j in KS if out[f"ctx@{j}"]["graph"] >= flat_ctx[k]]
    need[k] = js[0] if js else None
lines.append("   notes the graph needs to match flat's background coverage: " +
             ", ".join(f"flat@{k} -> graph@{need[k]}" for k in KS))
out["notes_needed"] = need

# ---------- two-note questions: hidden prerequisite ----------
mrows = []
for q in mh:
    qv = brain.embed(q["question"])
    f, g = brain.flat(q["question"], k=30, qv=qv)[0], brain.graph(q["question"], k=30, qv=qv)[0]
    mrows.append({f"{s}@{k}": q["b"] in r[:k] for k in KS for s, r in (("flat", f), ("graph", g))} |
                 {f"both_{s}@{k}": q["a"] in r[:k] and q["b"] in r[:k] for k in KS for s, r in (("flat", f), ("graph", g))})
lines.append("\n   two-note questions: hidden prerequisite B in the context (and A and B both)")
for k in KS:
    a, b = [float(r[f"flat@{k}"]) for r in mrows], [float(r[f"graph@{k}"]) for r in mrows]
    d, lo, hi = boot(a, b)
    lines.append(f"  k={k:2}  B: flat {np.mean(a):.1%}  graph {np.mean(b):.1%}  diff {d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                 f"   both: flat {np.mean([r[f'both_flat@{k}'] for r in mrows]):.1%}  graph {np.mean([r[f'both_graph@{k}'] for r in mrows]):.1%}")
    out[f"two_note_B@{k}"] = dict(flat=float(np.mean(a)), graph=float(np.mean(b)), diff=[d, lo, hi])

# ---------- navigation ----------
lines.append("\n2. Navigation: answer note in the list (flat) vs in the list or one click away (graph view)")
for k in (5, 8):
    a, b = [float(r[f"list_flat@{k}"]) for r in rows], [float(r[f"click_graph@{k}"]) for r in rows]
    d, lo, hi = boot(a, b)
    lines.append(f"  k={k}  flat list {np.mean(a):.1%}   graph list + one click {np.mean(b):.1%}   diff {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    out[f"navigation@{k}"] = dict(flat=float(np.mean(a)), graph=float(np.mean(b)), diff=[d, lo, hi])
missed = [r for r in rows if not r["list_flat@8"]]
lines.append(f"  of the {len(missed)} questions flat search misses at 8, the graph view reaches "
             f"{np.mean([r['click_graph@8'] for r in missed]):.1%} in one click")

# ---------- which questions ----------
better = [r for r in rows if r["graph_rank"] < r["flat_rank"]]
worse = [r for r in rows if r["graph_rank"] > r["flat_rank"]]
lines.append(f"\n3. Answer-note rank: graph better on {len(better)}, worse on {len(worse)}, same on {len(rows) - len(better) - len(worse)}")
for name, grp in (("has prerequisites", [r for r in rows if r["n_prereq"] > 0]), ("no prerequisites", [r for r in rows if r["n_prereq"] == 0])):
    lines.append(f"  {name:18} n={len(grp):4}  ctx@8 flat {np.mean([r['ctx_flat@8'] for r in grp]):.3f}  "
                 f"graph {np.mean([r['ctx_graph@8'] for r in grp]):.3f}")
lines.append("  examples where the graph ranks the answer note higher:")
for r in random.Random(0).sample(better, min(8, len(better))):
    lines.append(f"    flat #{r['flat_rank']} -> graph #{r['graph_rank']}  {r['question'][:80]}  [{r['note'].split('/')[1]}]")

print("\n".join(lines))
open("results/graph_value.txt", "w").write("\n".join(lines) + "\n")
json.dump(dict(summary=out, rows=rows), open("results/graph_value.json", "w"), indent=1)
