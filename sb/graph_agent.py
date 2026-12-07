"""Offline agent loop over the data files: finds links the notes are missing and proposes them.

Not part of the app or the demo. It never edits the vaults; data/edges.jsonl changes only with --apply,
after a backup. Each run handles the notes that are new or changed since the last run, so it can run
after every vault update (for example from cron) and only do the new work.

Per note:
  1. observe   the note's text and the links it already has
  2. retrieve  the K closest notes (bge note vectors) it isn't linked to in either direction
  3. decide    the served model (Ollama) reads both notes: prerequisite, leads to, related, or none
  4. verify    the model must quote the phrase that shows the link, and the quote has to really be in one
               of the two notes. Also drops duplicates, hub notes, and prerequisites that would close a cycle
  5. record    data/proposed_edges.jsonl, plus data/graph_agent_state.json (a hash per note handled)

Usage:
  LLM_URL=http://localhost:11434 python -m sb.graph_agent [--limit N] [--k 3] [--model gemma4:12b]
  python -m sb.graph_agent --apply    # add the proposals to data/edges.jsonl (old file kept as edges.before-agent.jsonl)
"""
import argparse, hashlib, json, os, re, shutil
import networkx as nx
import numpy as np
import requests
from sb.retrieve import Brain, strip_links

DATA = "data"
PROPOSALS, STATE = f"{DATA}/proposed_edges.jsonl", f"{DATA}/graph_agent_state.json"
SCHEMA = {"type": "object", "properties": {
    "relation": {"type": "string", "enum": ["a_needs_b", "b_needs_a", "related", "none"]},
    "evidence": {"type": "string"}, "reason": {"type": "string"}}, "required": ["relation", "evidence", "reason"]}


def note_text(brain, n, chars=1500):
    return "\n".join(f"## {brain.sections[s]['heading']}\n{brain.sections[s]['text']}" for s in brain.by_note[n])[:chars]


def note_hash(brain, n):
    return hashlib.md5(note_text(brain, n, 10**9).encode()).hexdigest()


def decide(url, model, brain, a, b):
    prompt = ("Two notes from a study vault on machine learning. Decide how they should be linked.\n"
              "a_needs_b: you must understand B before A makes sense (B is a prerequisite of A).\n"
              "b_needs_a: you must understand A before B makes sense.\n"
              "related: one note discusses the other's topic, so a see-also link would help a reader.\n"
              "none: anything else. Two notes in the same broad field are NOT related. Most pairs are none.\n"
              "evidence: unless none, copy word for word a short phrase (4 to 15 words) from one note that\n"
              "names the other note's topic. If neither note mentions the other's topic, answer none.\n"
              "reason: one sentence.\n\n"
              f"Note A: {brain.notes[a]['title']}\n{note_text(brain, a)}\n\n"
              f"Note B: {brain.notes[b]['title']}\n{note_text(brain, b)}")
    r = requests.post(f"{url}/api/chat", timeout=300, json={
        "model": model, "stream": False, "think": False, "format": SCHEMA, "keep_alive": -1,
        "options": {"temperature": 0, "num_ctx": 8192},
        "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    return json.loads(r.json()["message"]["content"])


def norm(t):  # compare plain words: no wikilink brackets, emphasis marks, case or extra spaces
    return " ".join(re.sub(r"[*_`]", "", strip_links(t)).lower().split())


def names(brain, n):
    """The note's title and aliases, plus the title without a bracketed part: 'Kernel Methods (SVMs)' -> 'kernel methods'."""
    title = brain.notes[n]["title"]
    return {norm(x) for x in [title, title.split("(")[0], *brain.notes[n].get("aliases", [])] if len(x.strip()) > 2}


def grounded(evidence, brain, a, b):
    """The quote must be word for word in one note AND name the other note's topic (title or alias).
    So every proposal is a real place where one note talks about the other without linking it."""
    q = norm(evidence.strip(" \"'."))
    if len(q.split()) < 2:
        return False
    return any(q in norm(note_text(brain, x, 10**9)) and any(name in q for name in names(brain, y))
               for x, y in ((a, b), (b, a)))


def run(args):
    brain = Brain(DATA, reranker=None)
    edges = [json.loads(l) for l in open(f"{DATA}/edges.jsonl")]
    proposed = [json.loads(l) for l in open(PROPOSALS)] if os.path.exists(PROPOSALS) else []
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    linked = {frozenset((e["src"], e["dst"])) for e in edges + proposed}
    order = nx.DiGraph((e["src"], e["dst"]) for e in edges + proposed if e["type"] == "prereq")
    # one vector per note: mean of its section vectors
    ids = [n for n in brain.notes if brain.by_note[n]]
    V = np.stack([brain.emb[[brain.pos[s] for s in brain.by_note[n]]].mean(0) for n in ids])
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    row = {n: i for i, n in enumerate(ids)}
    degree = {n: brain.G.degree(n) if n in brain.G else 0 for n in ids}
    hub = np.percentile(list(degree.values()), 95)  # notes like scikit-learn already link to everything

    todo = [n for n in ids if brain.notes[n]["kind"] == "topic" and state.get(n) != note_hash(brain, n)]
    print(f"{len(todo)} notes new or changed since the last run; handling {min(len(todo), args.limit)}")
    added = dropped = 0
    with open(PROPOSALS, "a") as out:
        for a in todo[:args.limit]:
            sims = V @ V[row[a]]
            cands = [ids[j] for j in np.argsort(-sims) if ids[j] != a and brain.notes[ids[j]]["kind"] == "topic"
                     and degree[ids[j]] <= hub and frozenset((a, ids[j])) not in linked][:args.k]
            for b in cands:
                v = decide(args.url, args.model, brain, a, b)
                rel = v["relation"]
                if rel == "none":
                    continue
                if not grounded(v["evidence"], brain, a, b):
                    print(f"  drop, no quote naming the other note: {brain.notes[b]['title']}: {v['evidence'][:70]!r}")
                    dropped += 1
                    continue
                if rel == "related":
                    e = dict(src=a, dst=b, type="link")
                else:  # prereq edges point from the prerequisite to the note that builds on it
                    src, dst = (b, a) if rel == "a_needs_b" else (a, b)
                    if order.has_node(dst) and order.has_node(src) and nx.has_path(order, dst, src):
                        print(f"  skip, would close a prerequisite cycle: {src} -> {dst}")
                        continue
                    e = dict(src=src, dst=dst, type="prereq")
                    order.add_edge(src, dst)
                e |= dict(evidence=v["evidence"], reason=v["reason"], similarity=round(float(sims[row[b]]), 3), by=args.model)
                linked.add(frozenset((a, b)))
                out.write(json.dumps(e) + "\n"); out.flush()
                added += 1
                print(f"  + {e['type']:6} {brain.notes[e['src']]['title']} -> {brain.notes[e['dst']]['title']}: {e['reason']}")
            state[a] = note_hash(brain, a)
            json.dump(state, open(STATE, "w"))
    print(f"proposed {added} links, dropped {dropped} without a real quote naming the other note -> {PROPOSALS}")


def apply():
    proposed = [json.loads(l) for l in open(PROPOSALS)]
    shutil.copy(f"{DATA}/edges.jsonl", f"{DATA}/edges.before-agent.jsonl")
    with open(f"{DATA}/edges.jsonl", "a") as f:
        for e in proposed:
            f.write(json.dumps(dict(src=e["src"], dst=e["dst"], type=e["type"])) + "\n")
    os.rename(PROPOSALS, PROPOSALS + ".applied")
    print(f"added {len(proposed)} edges to {DATA}/edges.jsonl (backup: edges.before-agent.jsonl)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=10**9)
    p.add_argument("--k", type=int, default=3, help="candidate notes checked per note")
    p.add_argument("--model", default=os.environ.get("LLM_MODEL", "gemma4:12b"))
    p.add_argument("--url", default=os.environ.get("LLM_URL", "http://localhost:11434").rstrip("/"))
    p.add_argument("--apply", action="store_true")
    a = p.parse_args()
    apply() if a.apply else run(a)
