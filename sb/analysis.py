"""Data analysis and per-question results for the report. Writes report/figs/*.png and report/stats.json.

Usage: python -m sb.analysis   (needs matplotlib; reruns flat and graph on the test split)
"""
import collections, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.stats import spearmanr
from sb.evaluate import PREREQS, SYSTEMS, run, split

OUT = "report/figs"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 200, "axes.spines.top": False, "axes.spines.right": False})
INK, ACC = "#333333", "#8a6d1f"

notes = {n["id"]: n for n in map(json.loads, open("data/notes.jsonl"))}
secs = [json.loads(l) for l in open("data/sections.jsonl")]
edges = [json.loads(l) for l in open("data/edges.jsonl")]
qa_all = [json.loads(l) for l in open("data/qa.jsonl")]
stats = {}

# ---- corpus ----
words = collections.defaultdict(list)
for s in secs:
    words[notes[s["note"]]["vault"]].append(len(s["text"].split()))
fig, ax = plt.subplots(figsize=(3.4, 2.2))
bins = np.logspace(0.5, 3.7, 40)
for (v, w), c in zip(sorted(words.items()), (INK, ACC)):
    ax.hist(w, bins=bins, histtype="step", color=c, label=f"{v} ({len(w):,})")
ax.set_xscale("log"); ax.set_xlabel("words per section"); ax.set_ylabel("sections"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/section_lengths.png"); plt.close(fig)
allw = np.concatenate([np.array(w) for w in words.values()])
stats["sections"] = dict(n=int(len(allw)), words=int(allw.sum()), median=float(np.median(allw)), p90=float(np.percentile(allw, 90)))

G = nx.Graph()
G.add_nodes_from(notes)
for e in edges:
    if e["type"] in ("link", "prereq") and e["src"] in notes and e["dst"] in notes:
        G.add_edge(e["src"], e["dst"])
deg = np.array([G.degree(n) for n in G])
fig, ax = plt.subplots(figsize=(3.4, 2.2))
cnt = collections.Counter(deg[deg > 0])
ax.loglog(sorted(cnt), [cnt[k] for k in sorted(cnt)], ".", color=INK, ms=3)
ax.set_xlabel("note degree (links + prereqs)"); ax.set_ylabel("notes")
fig.tight_layout(); fig.savefig(f"{OUT}/degree.png"); plt.close(fig)
stats["graph"] = dict(nodes=G.number_of_nodes(), edges=G.number_of_edges(), median_degree=float(np.median(deg)),
                      max_degree=int(deg.max()), components=nx.number_connected_components(G),
                      edge_types=dict(collections.Counter(e["type"] for e in edges)),
                      kinds=dict(collections.Counter(n["kind"] for n in notes.values())))

# ---- per-question results on test ----
qa = [q for q in qa_all if split(q["note"]) == "test"]
res = run("test", False, SYSTEMS)
feat = dict(degree=[G.degree(q["note"]) for q in qa],
            n_prereqs=[len(PREREQS.get(q["note"], ())) for q in qa],
            level=[notes[q["note"]].get("level") or 0 for q in qa],
            question_words=[len(q["question"].split()) for q in qa])
per_note = collections.Counter(s["note"] for s in secs)
feat["n_sections"] = [per_note[q["note"]] for q in qa]
flat_ndcg = np.array([r["ndcg"] for r in res["flat"]])
ctx_gain = np.array([g["ctx"] - f["ctx"] for f, g in zip(res["flat"], res["graph"])])
ndcg_gain = np.array([g["ndcg"] - f["ndcg"] for f, g in zip(res["flat"], res["graph"])])
corr = {}
for k, v in feat.items():
    corr[k] = {}
    for name, y in (("flat_ndcg", flat_ndcg), ("ctx_gain", ctx_gain), ("ndcg_gain", ndcg_gain)):
        rho, p = spearmanr(v, y)
        corr[k][name] = dict(rho=round(float(rho), 3), p=float(f"{p:.2g}"))
stats["spearman"] = corr

# ctx gain by number of prerequisites
pr = np.array(feat["n_prereqs"])
buckets = [(0, 0), (1, 3), (4, 6), (7, 99)]
labels, means, ns = [], [], []
for lo, hi in buckets:
    m = (pr >= lo) & (pr <= hi)
    labels.append(f"{lo}" if lo == hi else f"{lo}-{hi}" if hi < 99 else f"{lo}+")
    means.append(ctx_gain[m].mean() if m.any() else 0); ns.append(int(m.sum()))
fig, ax = plt.subplots(figsize=(3.4, 2.2))
ax.bar(labels, means, color=ACC)
for i, n in enumerate(ns):
    ax.text(i, means[i], f"n={n}", ha="center", va="bottom", fontsize=7)
ax.set_xlabel("prerequisites of the answer note"); ax.set_ylabel("ctx@10 gain (graph - flat)")
fig.tight_layout(); fig.savefig(f"{OUT}/ctx_gain_by_prereqs.png"); plt.close(fig)
stats["ctx_gain_by_prereqs"] = dict(zip(labels, [dict(mean=round(float(m), 3), n=n) for m, n in zip(means, ns)]))

# rank of the answer note: where flat finds it
ranks = []
for q, r in zip(qa, res["flat"]):
    ranks.append(round(1 / r["mrr"]) if r["mrr"] else 11)
fig, ax = plt.subplots(figsize=(3.4, 2.2))
c = collections.Counter(ranks)
ax.bar([str(k) if k <= 10 else "none" for k in range(1, 12)], [c[k] for k in range(1, 12)], color=INK); ax.tick_params(axis="x", labelsize=7)
ax.set_xlabel("rank of the answer note in the top 10 (flat)"); ax.set_ylabel("questions")
fig.tight_layout(); fig.savefig(f"{OUT}/answer_rank.png"); plt.close(fig)
stats["answer_rank"] = {str(k): c[k] for k in range(1, 12)}
stats["test_questions"] = len(qa)
json.dump(stats, open("report/stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
