"""Full RAG eval: every stage scored separately, so a miss can be traced to search, context or the model.

Per question (no LLM):
  hit@k           the note(s) holding the answer are among the k notes sent (two-note: both A and B)
Per question (one judge call, Claude Opus 5.5, structured output; it sees question, reference, sources, answer):
  context recall  every key point of the reference is in the sources           (score 2 of 0/1/2)
  faithfulness    share of the answer's claims the sources support (RAGAS style); claims the answer
                  itself marks as coming from outside the notes don't count against it
  relevance       the answer addresses this question                            (2 of 0/1/2)
  correctness     the answer matches the reference's key points                 (2 of 0/1/2)
  citations       every [n] supports the sentence it is attached to
Also: refusal rate, input tokens and cost per answer.

Configs change only the context builder, the prompt and k. Tune on dev, report on test:
  python -m sb.rag_eval dev  base full_k8 ...
  python -m sb.rag_eval test base full_k8
"""
import json, os, random, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from pydantic import BaseModel
import app
from sb.evaluate import split
from sb.multihop import make_items

JUDGE = "claude-opus-5-5"
GEN_PRICE = (0.10, 0.50)  # Haiku 5.5, $ per M tokens
brain = app.brain

STRICT = ("Answer the question using only the numbered sources. Cite them like [1]. "
          "If the sources don't cover it, say so.")
OPEN = ("Answer the question from the numbered study notes below. Cite the notes like [1] after each claim "
        "they support. If the notes cover only part of the question, answer that part from them, then finish the "
        "answer from your own knowledge and put those sentences after the words \"Beyond your notes:\". "
        "Don't say the notes don't cover something; answer it. Be complete but concise.")

CONFIGS = {  # name: (context mode, chars per note, k notes, prompt)
    "base":      ("section", 1500, 8, STRICT),   # what the app sends today
    "sec3_k8":   ("sections", 6000, 8, STRICT),  # top 3 sections of each note
    "full_k8":   ("note", 16000, 8, STRICT),     # whole note
    "full_k8_open": ("note", 16000, 8, OPEN),
    "sec3_k8_open": ("sections", 6000, 8, OPEN),
    "full_k12_open": ("note", 16000, 12, OPEN),
}


def note_context(n, qv, mode, chars, best):
    sids = brain.by_note[n]
    if mode == "section":
        return brain.sections[best[n]]["text"][:chars]
    if mode == "sections":  # the 3 sections closest to the question, kept in note order
        sims = brain.emb[[brain.pos[s] for s in sids]] @ qv
        keep = sorted(np.argsort(-sims)[:3])
        sids = [sids[i] for i in keep]
    return "\n\n".join(f"## {brain.sections[s]['heading']}\n{brain.sections[s]['text']}" for s in sids)[:chars]


def prompt(question, sources, instructions):
    ctx = "\n\n".join(f"[{i + 1}] {s['title']}:\n{s['text']}" for i, s in enumerate(sources))
    return f"{instructions}\n\nSources:\n{ctx}\n\nQuestion: {question}\nAnswer:"


class Verdict(BaseModel):
    context_recall: int      # 0 none, 1 some, 2 all key points of the reference are in the sources
    claims: int              # factual claims in the answer
    unsupported: int         # of those, claims the sources don't support (marked outside-notes claims excluded)
    relevance: int           # 0/1/2
    correctness: int         # 0/1/2
    citations_ok: bool       # every [n] supports its sentence (true if the answer cites nothing wrong)
    reason: str


def judge(question, reference, sources, answer, model=JUDGE):
    ctx = "\n\n".join(f"[{i + 1}] {s['title']}:\n{s['text']}" for i, s in enumerate(sources))
    r = app.claude.messages.parse(
        model=model, max_tokens=4000, output_config={"effort": "low"}, output_format=Verdict,
        messages=[{"role": "user", "content":
                   "You are evaluating a retrieval-augmented QA system. You get a question, a reference answer, "
                   "the numbered sources the system retrieved, and the system's answer. Score:\n"
                   "context_recall: 2 if every key point of the reference answer is stated in the sources, "
                   "1 if some are, 0 if none are. Judge the sources only, not what you know.\n"
                   "claims: how many distinct factual claims the answer makes.\n"
                   "unsupported: how many of those claims the sources do not support. Claims the answer puts "
                   "under \"Beyond your notes:\" are openly marked as outside the sources; count them as "
                   "supported if they are true, unsupported if false.\n"
                   "relevance: 2 if the answer addresses the question asked, 1 if partly, 0 if not.\n"
                   "correctness: 2 if the answer is correct and covers the key points of the reference, "
                   "1 if partly correct or missing a key point, 0 if wrong or it says it can't answer. "
                   "Judge content, not style or length.\n"
                   "citations_ok: true if every [n] citation points to a source that supports that sentence.\n"
                   "reason: one sentence.\n\n"
                   f"Question: {question}\n\nReference answer: {reference}\n\nSources:\n{ctx}\n\n"
                   f"System answer: {answer}"}])
    return r.parsed_output


def load(part):
    qa = [q for q in map(json.loads, open("data/qa.jsonl")) if split(q["note"]) == part and q["answer"]]
    if part == "test":
        mh = [q for q in map(json.loads, open("data/multihop.jsonl")) if not q["leaked"]]
        mh = random.Random(4).sample(mh, 150)
    else:  # two-note questions written from dev notes, never used for the report
        mh = [q for q in make_items("dev", "data/multihop_dev.jsonl", 80) if not q["leaked"]][:60]
    items = [dict(kind="two-note", question=q["question"], reference=q["answer"], need=[q["a"], q["b"]]) for q in mh]
    items += [dict(kind="interview", question=q["question"], reference=q["answer"], need=[q["note"]])
              for q in random.Random(4).sample(qa, 100)]
    return items


def retrieve(items):  # one at a time: the embedder isn't thread-safe
    for it in items:
        it["qv"] = brain.embed(it["question"])
        it["notes"], it["best"] = brain.graph(it["question"], k=12, qv=it["qv"])


def run(it, cfg):
    mode, chars, k, instr = CONFIGS[cfg]
    notes = it["notes"][:k]
    sources = [dict(note=n, title=brain.notes[n]["title"], text=note_context(n, it["qv"], mode, chars, it["best"]))
               for n in notes]
    r = app.claude.messages.create(model=app.CLAUDE_MODEL, max_tokens=16000, output_config={"effort": "low"},
                                   messages=[{"role": "user", "content": prompt(it["question"], sources, instr)}])
    ans = "".join(b.text for b in r.content if b.type == "text") if r.stop_reason != "refusal" else ""
    v = judge(it["question"], it["reference"], sources, ans)
    return dict(kind=it["kind"], question=it["question"], answer=ans, hit=all(n in notes for n in it["need"]),
                refusal=app.is_refusal(ans), tokens=r.usage.input_tokens,
                cost=(r.usage.input_tokens * GEN_PRICE[0] + r.usage.output_tokens * GEN_PRICE[1]) / 1e6,
                faith=1.0 if v.claims == 0 else 1 - min(v.unsupported, v.claims) / v.claims, **v.model_dump())


def stats(rs):
    m = lambda f: round(100 * float(np.mean([f(r) for r in rs])), 1)
    return dict(n=len(rs), hit=m(lambda r: r["hit"]), context_recall=m(lambda r: r["context_recall"] == 2),
                faithfulness=m(lambda r: r["faith"]), relevance=m(lambda r: r["relevance"] == 2),
                correctness=m(lambda r: r["correctness"] == 2), correct_or_partial=m(lambda r: r["correctness"] >= 1),
                citations=m(lambda r: r["citations_ok"]), refusal=m(lambda r: r["refusal"]),
                tokens=int(np.mean([r["tokens"] for r in rs])), cost=round(float(np.mean([r["cost"] for r in rs])), 5))


if __name__ == "__main__":
    part, cfgs = sys.argv[1], sys.argv[2:] or list(CONFIGS)
    items = load(part)
    retrieve(items)
    os.makedirs("results/rag_eval", exist_ok=True)
    for cfg in cfgs:
        with ThreadPoolExecutor(8) as ex:
            rows = list(ex.map(lambda it: run(it, cfg), items))
        out = {k: stats([r for r in rows if r["kind"] == k]) for k in ("two-note", "interview")}
        out["all"] = stats(rows)
        for k, s in out.items():
            print(f"{part} {cfg:14} {k:9} " + "  ".join(f"{a} {b}" for a, b in s.items()), flush=True)
        json.dump(dict(part=part, config=cfg, judge=JUDGE, summary=out, rows=rows),
                  open(f"results/rag_eval/{part}_{cfg}.json", "w"), indent=1)
