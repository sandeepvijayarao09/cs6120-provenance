"""Retrieval over the notes graph. Everything comes from the local vaults; nothing from outside.

flat(q)  : BM25 + dense over sections, fused with RRF, rolled up to notes.
graph(q) : flat seeds -> personalized PageRank over the seeds' local neighbourhood -> fused with flat.
rerank   : optional cross-encoder over the best section of each candidate note.
"""
import json, math, re, time
from collections import defaultdict
import bm25s, networkx as nx, numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from sb.index import EMBEDDER, QUERY_PREFIX, device

RRF_K = 60


def strip_links(text):
    """No internet links in what the model reads or the user sees: [text](url) keeps its text, bare URLs go."""
    text = re.sub(r"\[([^\]]*)\]\(https?://[^)]*\)", r"\1", text)
    return re.sub(r"<?https?://[^\s)>\]]+>?", "", text)


def rrf(*rankings, weights=None):
    """Reciprocal rank fusion of ranked id lists (optionally weighted)."""
    score = defaultdict(float)
    for ranking, w in zip(rankings, weights or [1] * len(rankings)):
        for r, x in enumerate(ranking):
            score[x] += w / (RRF_K + r + 1)
    return sorted(score, key=score.get, reverse=True), score


class Brain:
    def __init__(self, data="data", reranker="BAAI/bge-reranker-base"):
        self.sections = {s["id"]: dict(s, text=strip_links(s["text"])) for s in map(json.loads, open(f"{data}/sections.jsonl"))}
        self.notes = {n["id"]: n for n in map(json.loads, open(f"{data}/notes.jsonl"))}
        self.sec_ids = json.load(open(f"{data}/notes.ids.json"))
        self.pos = {sid: i for i, sid in enumerate(self.sec_ids)}
        self.bm25 = bm25s.BM25.load(f"{data}/notes.bm25")
        self.emb = np.load(f"{data}/notes.emb.npy").astype(np.float32)
        self.model = SentenceTransformer(EMBEDDER, device=device())
        self.reranker = CrossEncoder(reranker, device=device()) if reranker else None
        self.by_note = defaultdict(list)
        for sid in self.sec_ids:
            self.by_note[self.sections[sid]["note"]].append(sid)
        self.G = self._graph([json.loads(l) for l in open(f"{data}/edges.jsonl")])

    def _graph(self, edges):
        """Undirected note graph. Edge weight 1/sqrt(deg u * deg v) so hub notes don't soak up the walk.
        Also keeps, for the UI, which pairs are prerequisites (and in which direction)."""
        G = nx.Graph()
        G.add_nodes_from(self.notes)
        self.prereq = set()
        for e in edges:
            if e["src"] in self.notes and e["dst"] in self.notes:
                G.add_edge(e["src"], e["dst"])
                if e["type"] == "prereq":
                    self.prereq.add((e["src"], e["dst"]))
        for u, v in G.edges:
            G[u][v]["weight"] = 1 / math.sqrt(G.degree(u) * G.degree(v))
        return G

    # ---------- section level ----------
    def embed(self, q):
        return self.model.encode([QUERY_PREFIX + q], normalize_embeddings=True)[0]

    # Picked on dev (sb/tune_fusion.py): search 200 sections deep, keyword hits count twice as much as vector
    # hits, and a note scores the sum of its 3 best sections, so a note that matches in several places wins.
    # Interview hit@8 81 -> 89, two-note (both notes) hit@8 67 -> 78. The old setting is depth=100,
    # dense_weight=1, top_sections=1.
    def hybrid_sections(self, q, k=200, qv=None, trace=None, dense_weight=0.5):
        t0 = time.perf_counter()
        docs, bm = self.bm25.retrieve(bm25s.tokenize([q], stopwords="en", show_progress=False), k=k, show_progress=False)
        lexical = [self.sec_ids[i] for i in docs[0]]
        t1 = time.perf_counter()
        qv = self.embed(q) if qv is None else qv
        sims = self.emb @ qv
        top = np.argsort(-sims)[:k]
        dense = [self.sec_ids[i] for i in top]
        if trace is not None:  # for the UI: what each search found on its own
            trace.update(keyword=self.top_notes(lexical, bm[0]), vector=self.top_notes(dense, sims[top]),
                         ms_keyword=1000 * (t1 - t0), ms_vector=1000 * (time.perf_counter() - t1))
        return rrf(lexical, dense, weights=[1, dense_weight])

    def top_notes(self, sids, scores, n=8):
        """Roll a ranked section list up to its first n notes, keeping each note's best score."""
        out, seen = [], set()
        for sid, sc in zip(sids, scores):
            note = self.sections[sid]["note"]
            if note not in seen:
                seen.add(note); out.append((note, float(sc)))
            if len(out) == n:
                break
        return out

    # ---------- note level ----------
    def flat(self, q, k=10, qv=None, trace=None, depth=200, dense_weight=0.5, top_sections=3):
        """Notes ranked by the summed fused score of their best `top_sections` sections.
        Returns (notes, best section per note, note score)."""
        order, score = self.hybrid_sections(q, k=depth, qv=qv, trace=trace, dense_weight=dense_weight)
        best, parts = {}, defaultdict(list)
        for sid in order:  # order is best first, so the first section seen is the note's best
            n = self.sections[sid]["note"]
            best.setdefault(n, sid)
            if len(parts[n]) < top_sections:
                parts[n].append(score[sid])
        nscore = {n: sum(v) for n, v in parts.items()}
        notes = sorted(nscore, key=nscore.get, reverse=True)
        return notes[:max(k, 30)], best, nscore

    def local(self, seeds, hops):
        """The seed notes plus every note within `hops` links of them: the only part of the graph the walk sees."""
        near = set(seeds)
        for _ in range(hops):
            near |= {m for n in near for m in self.G[n]}
        return self.G.subgraph(near)

    def graph(self, q, k=10, seeds=8, alpha=0.3, hops=1, walk_weight=1.0, qv=None, trace=None, flat_kw=None):
        """seeds/alpha/walk_weight picked on dev (sb/tune_fusion.py); the old setting was seeds=5, alpha=0.5."""
        notes, best, score = self.flat(q, qv=qv, trace=trace, **(flat_kw or {}))
        pers = {n: score[n] for n in notes[:seeds]}
        t0 = time.perf_counter()
        G = self.local(pers, hops) if hops else self.G  # hops=0: walk the whole graph
        ppr = nx.pagerank(G, alpha=alpha, personalization=pers, weight="weight")
        walk = sorted(ppr, key=ppr.get, reverse=True)[:50]
        if trace is not None:  # for the UI: where the walk started and where it went
            trace.update(fused=[(n, score[n]) for n in notes[:8]], seeds=notes[:seeds], walk=walk,
                         ppr={n: ppr[n] for n in walk}, local=(G.number_of_nodes(), G.number_of_edges()),
                         ms_walk=1000 * (time.perf_counter() - t0))
        fused, _ = rrf(notes, walk, weights=[1, walk_weight])
        qv = self.embed(q) if qv is None else qv
        for n in fused:  # notes reached only through the graph: pick their best-matching section
            if n not in best and self.by_note[n]:
                idx = [self.pos[s] for s in self.by_note[n]]
                best[n] = self.by_note[n][int(np.argmax(self.emb[idx] @ qv))]
        return [n for n in fused if n in best][:max(k, 30)], best

    def rerank(self, q, notes, best, k=10, top=20, with_scores=False):
        cand = notes[:top]
        scores = self.reranker.predict([(q, self.sections[best[n]]["text"][:2000]) for n in cand])
        order = np.argsort(-scores)[:k]
        ranked = [cand[i] for i in order]
        return (ranked, [float(scores[i]) for i in order]) if with_scores else ranked

    def search(self, q, k=5, mode="graph", rerank=False, trace=None):
        """Top notes. score is the reranker logit if reranking, else the cosine of the note's best section."""
        t0 = time.perf_counter()
        qv = self.embed(q)
        if trace is not None:
            trace["ms_embed"] = 1000 * (time.perf_counter() - t0)
        notes, best = self.graph(q, qv=qv, trace=trace) if mode == "graph" else self.flat(q, qv=qv)[:2]
        if rerank and self.reranker:
            notes, scores = self.rerank(q, notes, best, k, with_scores=True)
        else:
            scores = [float(self.emb[self.pos[best[n]]] @ qv) for n in notes[:k]]
        return [dict(note=n, title=self.notes[n]["title"], section=self.sections[best[n]]["heading"],
                     text=self.sections[best[n]]["text"], score=sc) for n, sc in zip(notes[:k], scores)]

    def subgraph(self, notes):
        """Edges among the given notes, for the UI. Prerequisite edges point from prerequisite to note."""
        out = []
        for u, v in self.G.subgraph(notes).edges:
            if (v, u) in self.prereq:
                u, v = v, u
            out.append(dict(source=u, target=v, type="prereq" if (u, v) in self.prereq else "link"))
        return out

    def node(self, n, role):
        note = self.notes[n]
        return dict(id=n, title=note["title"], vault=note["vault"], kind=note["kind"], role=role)

    def view(self, trace, used, extra=12):
        """The graph behind one answer: the notes sent to the model, the search matches that seeded
        the walk, and the notes the walk reached, plus every link among them. Only connected notes are
        drawn: a match or walk note with no link to the rest is left out."""
        roles = {n: "answer" for n in used}
        for n in trace.get("seeds", []) + [n for n, _ in trace.get("keyword", [])[:5] + trace.get("vector", [])[:5]]:
            roles.setdefault(n, "match")
        for n in trace.get("walk", []):
            if sum(r == "walk" for r in roles.values()) >= extra:
                break
            if self.notes[n]["kind"] == "topic":  # hub notes link to everything; leave them out of the picture
                roles.setdefault(n, "walk")
        edges = self.subgraph(list(roles))
        linked = {e["source"] for e in edges} | {e["target"] for e in edges}
        nodes = [dict(self.node(n, r), rank=trace.get("ppr", {}).get(n, 0)) for n, r in roles.items()
                 if r == "answer" or n in linked]
        return dict(nodes=nodes, edges=edges)

    def flow(self, trace, used):
        """The search, step by step, for the UI. Each step lists the notes it produced, best first."""
        item = lambda n, s=None: dict(id=n, title=self.notes[n]["title"], vault=self.notes[n]["vault"],
                                      score=None if s is None else round(s, 4))
        walk = [n for n in trace["walk"] if n not in trace["seeds"]][:12]
        size, links = trace["local"]
        return [
            dict(id="keyword", name="Keyword search", ms=trace["ms_keyword"],
                 what="BM25 over 10,584 note sections: exact words count.", items=[item(*x) for x in trace["keyword"]]),
            dict(id="vector", name="Vector search", ms=trace["ms_embed"] + trace["ms_vector"],
                 what="The question becomes a 768-number vector; sections are ranked by cosine similarity.",
                 items=[item(*x) for x in trace["vector"]]),
            dict(id="fuse", name="Fusion", ms=None,
                 what="Weighted reciprocal rank fusion (keywords 1, vectors 0.5); a note scores the sum of its 3 best sections.",
                 items=[item(*x) for x in trace["fused"]]),
            dict(id="seeds", name="Seeds", ms=None, what=f"The top {len(trace['seeds'])} notes become the starting points of the walk.",
                 items=[item(n) for n in trace["seeds"]]),
            dict(id="local", name="Local graph", ms=None,
                 what=f"Only the seeds and the notes linked to them: {size} notes, {links} links. Nothing further away.",
                 items=[item(n) for n in trace["seeds"]]),
            dict(id="walk", name="PageRank walk", ms=trace["ms_walk"],
                 what="A random walk that keeps jumping back to the seeds. Notes it visits often score high.",
                 items=[item(n, trace["ppr"][n]) for n in walk]),
            dict(id="final", name="Sent to the model", ms=None,
                 what=f"Search ranking and walk ranking fused; the top {len(used)} notes go to the model.",
                 items=[item(n) for n in used]),
        ]

    def neighbours(self, n, k=12):
        """A note, its opening text, and its k closest neighbours (by edge weight, so hubs come last)."""
        nb = sorted(self.G[n], key=lambda m: -self.G[n][m]["weight"])[:k]
        first = self.by_note[n][0] if self.by_note[n] else None
        return dict(note=dict(self.node(n, "focus"), level=self.notes[n].get("level"),
                              text=self.sections[first]["text"][:1200] if first else ""),
                    nodes=[self.node(n, "focus")] + [self.node(m, "near") for m in nb],
                    edges=self.subgraph([n] + nb))

    def prereq_path(self, title, depth=2):
        """Learning path: prerequisite notes grouped by level, farthest first, ending at the topic."""
        target = next((n for n in self.notes if self.notes[n]["title"].lower() == title.lower()), None)
        if not target:
            return []
        edges = [json.loads(l) for l in open("data/edges.jsonl")]
        P = nx.DiGraph((e["src"], e["dst"]) for e in edges if e["type"] == "prereq")
        if target not in P:
            return [[target]]
        # prereq links have a few cycles, so group by distance instead of a topological sort
        dist = nx.single_source_shortest_path_length(P.reverse(copy=False), target, cutoff=depth)
        levels = [sorted((n for n in dist if dist[n] == d and n in self.notes), key=lambda n: self.notes[n]["title"])
                  for d in range(depth, -1, -1)]
        return [lvl for lvl in levels if lvl]
