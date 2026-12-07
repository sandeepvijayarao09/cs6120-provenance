"""Two-note questions: the case the graph is for.

The interview questions each come from one note, so search alone usually finds it. Here each question
is about a note A but needs an idea from one of A's prerequisites B, and never names B. Claude Haiku 5.5
writes the question and a reference answer from the two notes' text; questions that contain B's title
(or every word of it) are dropped. Only notes in the test split are used as A.

Then, flat search vs. graph search, same number of notes in the context:
  retrieval: is A in the top k, is B, are both?
  answers  (k=8): Haiku answers from each context; a grader scores it 0/1/2 against the reference.

Usage: python -m sb.multihop [n_pairs]   -> data/multihop.jsonl, results/multihop.json
"""
import json, os, random, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from pydantic import BaseModel
import app
from sb.evaluate import split, boot
from sb.judge import grade  # same grader as the single-note test

N = int(sys.argv[1]) if __name__ == "__main__" and len(sys.argv) > 1 else 300
brain = app.brain
OUT = "data/multihop.jsonl"


def note_text(n, chars=3000):
    return "\n\n".join(brain.sections[s]["text"] for s in brain.by_note[n])[:chars]


class Item(BaseModel):
    question: str
    answer: str


def write_question(a, b):
    r = app.claude.messages.parse(
        model=app.CLAUDE_MODEL, max_tokens=4000, output_config={"effort": "low"}, output_format=Item,
        messages=[{"role": "user", "content":
                   f"Two study notes follow. Note B is a prerequisite of note A.\n\n"
                   f"NOTE A: {brain.notes[a]['title']}\n{note_text(a)}\n\n"
                   f"NOTE B: {brain.notes[b]['title']}\n{note_text(b)}\n\n"
                   "Write one exam question about A's topic that can't be fully answered from note A alone: "
                   "a good answer must also use an idea explained in note B. Do not write B's title, or any "
                   "word of it, in the question. Keep the question to one sentence. Then write a short "
                   "reference answer (2-4 sentences) that uses both notes."}])
    return r.parsed_output


def make_items(part="test", out=OUT, n=N):
    if os.path.exists(out):
        return [json.loads(l) for l in open(out)]
    topic = lambda n: brain.notes[n]["kind"] == "topic" and brain.by_note[n]
    pairs = [(a, b) for (b, a) in brain.prereq if split(a) == part and topic(a) and topic(b)]
    rng, seen, picked = random.Random(0), set(), []
    rng.shuffle(pairs)
    for a, b in pairs:  # one pair per note A
        if a not in seen:
            seen.add(a); picked.append((a, b))
    picked = picked[:n]
    with ThreadPoolExecutor(8) as ex:
        made = list(ex.map(lambda p: write_question(*p), picked))
    items = []
    for (a, b), it in zip(picked, made):
        words = [w for w in brain.notes[b]["title"].lower().replace("-", " ").split() if len(w) > 3]
        leaked = brain.notes[b]["title"].lower() in it.question.lower() or bool(words) and all(w in it.question.lower() for w in words)
        items.append(dict(a=a, b=b, question=it.question, answer=it.answer, leaked=leaked))
    with open(out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    return items


if __name__ == "__main__":
    items = [it for it in make_items() if not it["leaked"]]
    print(len(items), "questions kept (B's title not in the question)")

    # ---------- retrieval ----------
    ranked = []
    for it in items:
        qv = brain.embed(it["question"])
        fn, fb = brain.flat(it["question"], qv=qv)[:2]
        gn, gb = brain.graph(it["question"], qv=qv)
        ranked.append((fn, fb, gn, gb))
    retrieval = {}
    for k in (5, 8, 10):
        res = {}
        for name, idx in (("flat", 0), ("graph", 2)):
            top = [r[idx][:k] for r in ranked]
            res[name] = dict(a=[it["a"] in t for it, t in zip(items, top)], b=[it["b"] in t for it, t in zip(items, top)],
                             both=[it["a"] in t and it["b"] in t for it, t in zip(items, top)])
        retrieval[k] = {f"{m}_{name}": float(np.mean(res[name][m])) for name in res for m in ("a", "b", "both")}
        retrieval[k]["both_diff"] = boot([float(x) for x in res["flat"]["both"]], [float(x) for x in res["graph"]["both"]])
        retrieval[k]["b_diff"] = boot([float(x) for x in res["flat"]["b"]], [float(x) for x in res["graph"]["b"]])
    print("retrieval", json.dumps(retrieval, indent=1))

    # ---------- answers at k=8 ----------
    K = 8
    ctx = lambda notes, best: [dict(note=n, title=brain.notes[n]["title"], text=brain.sections[best[n]]["text"]) for n in notes[:K]]


    def run(pair):
        it, (fn, fb, gn, gb) = pair
        same = set(fn[:K]) == set(gn[:K])
        fa = app.generate(it["question"], ctx(fn, fb))
        ga = fa if same else app.generate(it["question"], ctx(gn, gb))
        fs = grade(it["question"], it["answer"], fa)
        gs = fs if same else grade(it["question"], it["answer"], ga)
        return dict(question=it["question"], a=it["a"], b=it["b"], same=same, flat_score=fs, graph_score=gs,
                    flat_answer=fa, graph_answer=ga, b_in_flat=it["b"] in fn[:K], b_in_graph=it["b"] in gn[:K])


    with ThreadPoolExecutor(8) as ex:
        out = list(ex.map(run, zip(items, ranked)))
    fs, gs = [r["flat_score"] for r in out], [r["graph_score"] for r in out]
    answers = dict(n=len(out), k=K, flat_mean=float(np.mean(fs)), graph_mean=float(np.mean(gs)), diff=boot(fs, gs),
                   flat_correct=float(np.mean([s == 2 for s in fs])), graph_correct=float(np.mean([s == 2 for s in gs])),
                   graph_better=sum(b > a for a, b in zip(fs, gs)), flat_better=sum(a > b for a, b in zip(fs, gs)),
                   tie=sum(a == b for a, b in zip(fs, gs)), same_context=sum(r["same"] for r in out))
    print("answers", json.dumps(answers, indent=1))
    json.dump(dict(retrieval=retrieval, answers=answers, rows=out), open("results/multihop.json", "w"), indent=1)
