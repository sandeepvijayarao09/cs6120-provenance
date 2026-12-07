"""Report figure: the graph behind one question, drawn from the same data the UI shows.

Usage: python -m sb.figure_graph "What is graph neural network oversmoothing?"  -> report/figs/graph_view.pdf
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from sb.retrieve import Brain

ACC, MUTED, EDGE = "#8a6d1f", "#6b6b6b", "#cfccc4"
q = sys.argv[1]
brain = Brain(reranker=None)
trace = {}
notes = brain.search(q, k=8, trace=trace)
g = brain.view(trace, [n["note"] for n in notes])

D = nx.DiGraph()
for n in g["nodes"]:
    D.add_node(n["id"], **n)
for e in g["edges"]:
    D.add_edge(e["source"], e["target"], type=e["type"])
L = D.to_undirected()
nx.set_edge_attributes(L, 1.0, "w")
L.add_edges_from(((n, "_anchor") for n in D), w=0.15)  # hidden anchor keeps unlinked nodes near the cluster
pos = nx.spring_layout(L, seed=7, k=0.8, iterations=500, weight="w")
ids = list(D)
for _ in range(200):  # push apart nodes that landed on top of each other, so labels stay readable
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            d = pos[a] - pos[b]
            dist = float((d ** 2).sum() ** 0.5) or 1e-6
            if dist < 0.2:
                pos[a] = pos[a] + d / dist * (0.2 - dist) / 2
                pos[b] = pos[b] - d / dist * (0.2 - dist) / 2

fig, ax = plt.subplots(figsize=(7.4, 4.2))
for t, style in (("link", dict(edge_color=EDGE, width=0.8, arrows=False)),
                 ("prereq", dict(edge_color=MUTED, width=1.1, arrows=True, arrowsize=8))):
    nx.draw_networkx_edges(D, pos, edgelist=[(u, v) for u, v, d in D.edges(data=True) if d["type"] == t], ax=ax,
                           node_size=120, **style)
for role, kind, fc, ec, size in (("walk", None, "white", ACC, 60), ("match", None, MUTED, MUTED, 60),
                                 ("answer", None, ACC, ACC, 140)):
    ns = [n for n, d in D.nodes(data=True) if d["role"] == role and (kind is None or d["kind"] == kind)]
    nx.draw_networkx_nodes(D, pos, nodelist=ns, node_color=fc, edgecolors=ec, linewidths=1.5, node_size=size, ax=ax)
for n, d in D.nodes(data=True):
    t = d["title"] if len(d["title"]) <= 30 else d["title"][:29] + "…"
    ax.annotate(t, pos[n], xytext=(5, 3), textcoords="offset points", fontsize=6.5,
                fontweight="bold" if d["role"] == "answer" else "normal")
handles = [plt.Line2D([], [], marker="o", ls="", mfc=ACC, mec=ACC, label="sent to the model"),
           plt.Line2D([], [], marker="o", ls="", mfc=MUTED, mec=MUTED, label="search match"),
           plt.Line2D([], [], marker="o", ls="", mfc="white", mec=ACC, label="reached by the graph walk"),
           plt.Line2D([], [], color=MUTED, label="prerequisite"), plt.Line2D([], [], color=EDGE, label="link")]
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=6.5, frameon=False)
ax.axis("off")
fig.tight_layout()
fig.savefig("report/figs/graph_view.pdf")
print(len(g["nodes"]), "nodes", len(g["edges"]), "edges")
