"""Provenance: ask questions of my ML notes. Answers come only from the local vaults and their graph.

Answers are written by an open model I serve myself with Ollama (on the GCP VM, or on my laptop):
  LLM_URL=http://localhost:11434 LLM_MODEL=gemma4:12b uvicorn app:app --port 8011
LLM_THINK=1 is for models that reason before answering (qwen3); the reasoning is dropped, only the answer is shown.
LLM_URL defaults to a local Ollama, so the app never calls an outside LLM. Claude is used only offline, as the
grader in some eval scripts (ANTHROPIC_API_KEY in .env); LLM_URL=claude makes it the generator for experiments.
"""
import json, os, re, threading, time
from collections import defaultdict, deque
import anthropic
import numpy as np
import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
from sb.retrieve import Brain, strip_links

if os.path.exists(".env"):  # local secrets file (ignored by git and Docker); real env vars win
    for line in open(".env"):
        k, _, v = line.strip().partition("=")
        if k and not k.startswith("#") and v.strip():
            os.environ.setdefault(k.strip(), v.strip())

CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")  # $0.10 / $0.50 per M tokens
LLM_URL = os.environ.get("LLM_URL", "http://localhost:11434").rstrip("/")  # the Ollama server we run
LLM_MODEL = os.environ.get("LLM_MODEL", "gemma4:12b")
LLM_THINK = os.environ.get("LLM_THINK", "") == "1"
LLM_CTX = int(os.environ.get("LLM_CTX", "16384"))  # Ollama's default window (4k) would cut off most of the 15 notes
USE_CLAUDE = LLM_URL == "claude"  # offline experiments only
claude = anthropic.Anthropic() if USE_CLAUDE or os.environ.get("ANTHROPIC_API_KEY") else None  # eval grader


def warm_up():
    """Load the served model into memory at start (and keep it there), so the first visitor doesn't wait for it."""
    try:
        requests.post(f"{LLM_URL}/api/generate", json={"model": LLM_MODEL, "keep_alive": -1}, timeout=900)
    except requests.RequestException:
        pass


if not USE_CLAUDE:
    threading.Thread(target=warm_up, daemon=True).start()

# No cross-encoder: on the test split it lowered nDCG@10 by 0.05 and added ~390 ms (see README).
brain = Brain(reranker=None)
app = FastAPI()


MAX_QUESTION = 1000
# Public site: cap what strangers can spend. Past a limit the site still searches and shows the graph,
# it just skips the paid answer. Counts live in memory, so run one instance (--max-instances 1).
PER_IP_HOUR = int(os.environ.get("PER_IP_HOUR", "20"))
DAILY_ANSWERS = int(os.environ.get("DAILY_ANSWERS", "500"))  # ~$0.50/day with Haiku at 15 short notes
recent = defaultdict(deque)   # ip -> times of its recent answered questions
day = {"date": "", "count": 0}


def over_limit(ip):
    now, today = time.time(), time.strftime("%Y-%m-%d")
    if day["date"] != today:
        day.update(date=today, count=0)
    q = recent[ip]
    while q and now - q[0] > 3600:
        q.popleft()
    if len(q) >= PER_IP_HOUR:
        return "You've asked a lot this hour, so here are the matching notes without a written answer."
    if day["count"] >= DAILY_ANSWERS:
        return "The site has hit today's answer limit, so here are the matching notes without a written answer."
    q.append(now); day["count"] += 1
    return None
REFUSAL = re.compile(r"\b(do(es)? not|don't|doesn't) (cover|contain|explain|describe|address|include|give|say)|not covered|"
                     r"no (mention|information)|not (explicitly )?(mentioned|defined|provided)|declined to answer", re.I)


def is_refusal(text):
    """The model saying the sources don't cover something (the prompt asks it to)."""
    return bool(REFUSAL.search(text))
CONTEXT_CHARS = 1500
CONTEXT_NOTES = 15  # hit@15 on test: interview 90.7%, two-note 91.8% (results/retrieval_test.txt)


def make_prompt(question, sources):
    context = "\n\n".join(f"[{i + 1}] {s['title']}: {s['text'][:CONTEXT_CHARS]}" for i, s in enumerate(sources))
    return ("Answer the question using only the numbered sources. Cite them like [1]. "
            "If the sources don't cover it, say so.\n\n"
            f"Sources:\n{context}\n\nQuestion: {question}\nAnswer:")


def generate(question, sources):
    prompt = make_prompt(question, sources)
    if not USE_CLAUDE:  # self-served model on Ollama
        r = requests.post(f"{LLM_URL}/api/chat", timeout=300,
                          json={"model": LLM_MODEL, "stream": False, "think": LLM_THINK, "keep_alive": -1,
                                "options": {"num_ctx": LLM_CTX, "temperature": 0.2},
                                "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        return re.sub(r"(?s)<think>.*?</think>", "", r.json()["message"]["content"]).strip()
    r = claude.messages.create(
        model=CLAUDE_MODEL, max_tokens=16000,
        output_config={"effort": "low"},  # short grounded answers; low keeps the wait down
        messages=[{"role": "user", "content": prompt}])
    if r.stop_reason == "refusal":
        return "The model declined to answer this question."
    return "".join(b.text for b in r.content if b.type == "text")


def check(answer, sources):
    """Hallucination aid: split the answer into sentences, read each one's [n] citations, and score how
    close the sentence is to the text of the sources it cites (cosine of bge embeddings). A sentence with
    no citation, or one citing a source that doesn't exist, is flagged."""
    out = []
    for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z*])", answer.strip()):
        if len(sent) < 20:
            continue
        cites = sorted({int(n) for grp in re.findall(r"\[([\d,\s]+)\]", sent) for n in re.findall(r"\d+", grp)})
        valid = [c for c in cites if 1 <= c <= len(sources)]
        support = None
        if valid:
            v = brain.model.encode([sent] + [sources[c - 1]["text"][:CONTEXT_CHARS] for c in valid], normalize_embeddings=True)
            support = round(float(np.max(v[1:] @ v[0])), 3)
        refusal = is_refusal(sent)
        out.append(dict(sentence=sent, cites=cites, support=support,
                        flag=None if refusal and not cites else "no citation" if not cites
                        else "cites a missing source" if len(valid) < len(cites) else None))
    return out


def confidence(answer, checks):
    """How much to trust the answer, from the sentence checks. Thresholds from the served model's test answers
    (results/served): average support below 0.66 is the bottom 10%, 0.73 the median."""
    if is_refusal(answer):
        return dict(level="low", reason="The notes may not cover this question.")
    support = [c["support"] for c in checks if c["support"] is not None]
    flagged = sum(c["flag"] is not None for c in checks) / max(len(checks), 1)
    if not support:
        return dict(level="low", reason="No sentence cites a source.")
    avg = float(np.mean(support))
    if flagged >= 1 / 3 or avg < 0.66:
        return dict(level="low", reason="Several sentences are uncited or far from what they cite. Check the sources.")
    if flagged == 0 and avg >= 0.73:
        return dict(level="high", reason="Every sentence cites a source that closely matches it.")
    return dict(level="medium", reason="Most sentences are backed by their sources; check the flagged ones.")


class Ask(BaseModel):
    question: str


# Off-topic guard: below this cosine for the best-matching section, no note is really about the question.
# Dev split: 1% of real questions score under 0.45; most chit-chat ("hello", "what is hi", "tell me a joke") does.
OFF_TOPIC = float(os.environ.get("OFF_TOPIC", "0.45"))


def clean(q):
    q = q.strip()
    if not q:
        raise HTTPException(422, "Ask a question.")
    if len(q) > MAX_QUESTION:
        raise HTTPException(422, f"Keep the question under {MAX_QUESTION} characters.")
    return q


def retrieve(q):
    """Search, plus everything the UI draws. Fast (~0.1 s), so the page can show it before the answer is written."""
    t0, trace = time.time(), {}
    # 15 notes: the first count at which the right notes are in the context 90%+ of the time on test
    sources = brain.search(q, k=CONTEXT_NOTES, trace=trace)
    used = [s["note"] for s in sources]
    return sources, dict(
        off_topic=sources[0]["score"] < OFF_TOPIC,
        sources=[dict(id=s["note"], title=s["title"], section=s["section"], where=s["note"].split("/")[0],
                      score=round(s["score"], 3), text=s["text"][:CONTEXT_CHARS]) for s in sources],
        edges=brain.subgraph(used), graph=brain.view(trace, used), flow=brain.flow(trace, used),
        timing=dict(retrieval_ms=round(1000 * (time.time() - t0))))


@app.post("/search")
def search(body: Ask):
    return retrieve(clean(body.question))[1]


@app.post("/ask")
def ask(body: Ask, request: Request):
    q = clean(body.question)
    sources, out = retrieve(q)
    t1 = time.time()
    ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "").split(",")[-1].strip()  # rightmost: added by the proxy, not the client
    if out["off_topic"]:  # don't let the model improvise from notes that aren't about the question
        return out | dict(answer="My notes don't seem to cover this. The closest notes are listed below; try asking about an ML or LLM topic.",
                          error=None, checks=[], confidence=dict(level="low", reason="No note closely matches the question."),
                          timing=out["timing"] | dict(generation_ms=0))
    limited = over_limit(ip)
    try:
        if limited:
            answer, error = limited, "limit"
        else:
            answer, error = strip_links(generate(q, sources)), None
    except anthropic.AuthenticationError:  # still show what was retrieved
        answer, error = "No Claude credentials, so here are the notes that match.", "set ANTHROPIC_API_KEY in .env"
    except (anthropic.APIError, requests.RequestException) as e:
        answer, error = "The language model didn't answer, so here are the notes that match.", str(e)[:200]
    checks = [] if error else check(answer, sources)
    return out | dict(answer=answer, error=error, checks=checks, confidence=None if error else confidence(answer, checks),
                      timing=out["timing"] | dict(generation_ms=round(1000 * (time.time() - t1))))


LINKS = sum(1 for e in map(json.loads, open("data/edges.jsonl")) if e["src"] in brain.notes and e["dst"] in brain.notes)


@app.get("/info")
def info():
    return dict(notes=len(brain.notes), sections=len(brain.sections), links=LINKS,
                model=CLAUDE_MODEL if USE_CLAUDE else LLM_MODEL, served=not USE_CLAUDE)


@app.get("/path")
def path(topic: str):
    levels = brain.prereq_path(topic)
    ids = [n for level in levels for n in level]
    return dict(levels=[[brain.notes[n]["title"] for n in level] for level in levels],
                graph=dict(nodes=[brain.node(n, "goal" if i == len(levels) - 1 else f"step{len(levels) - 1 - i}")
                                  for i, level in enumerate(levels) for n in level],
                           edges=[e for e in brain.subgraph(ids) if e["type"] == "prereq"]))


@app.get("/node")
def node(id: str):
    if id not in brain.notes:
        raise HTTPException(404, "No such note.")
    return brain.neighbours(id)


@app.get("/", response_class=HTMLResponse)
def home():
    return open("static/index.html").read()


@app.get("/d3.min.js")
def d3():  # served locally so the page loads nothing from the internet
    return FileResponse("static/d3.min.js", media_type="text/javascript")
