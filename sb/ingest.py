"""Parse the Obsidian vaults into notes, sections, graph edges and interview Q&A.

Usage: python -m sb.ingest VAULT_DIR [VAULT_DIR ...]
Writes data/notes.jsonl, data/sections.jsonl, data/edges.jsonl, data/qa.jsonl
"""
import json, os, re, sys
import yaml

LINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]")
ARXIV = re.compile(r"\b(\d{4}\.\d{4,5})(?:v\d+)?\b")
QUESTION = re.compile(r"^> \[!question\]-?\s*(.+)$")


def read_note(path):
    text = open(path, encoding="utf-8").read()
    meta = {}
    if text.startswith("---"):
        _, fm, text = text.split("---", 2)
        meta = yaml.safe_load(fm) or {}
    return meta, text


def clean(text):
    """Markdown -> plain text an embedder can use. Keeps code and math."""
    text = LINK.sub(lambda m: m.group(2) or m.group(1), text)
    text = re.sub(r"^>\s?\[![\w-]+\][-+]?\s*", "", text, flags=re.M)  # callout headers
    text = re.sub(r"^>\s?", "", text, flags=re.M)                     # callout bodies
    text = re.sub(r"<[^>]+>", " ", text)                               # stray html
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_sections(body):
    """Split on H2 headings. Returns [(heading, raw_text)]."""
    parts, head, buf = [], "Intro", []
    for line in body.splitlines():
        if line.startswith("## "):
            parts.append((head, "\n".join(buf)))
            head, buf = line[3:].strip(), []
        else:
            buf.append(line)
    parts.append((head, "\n".join(buf)))
    return [(h, t) for h, t in parts if t.strip()]


def parse_qa(raw):
    """Interview callouts: '> [!question]- Q' followed by '> answer' lines."""
    qas, q, ans = [], None, []
    for line in raw.splitlines() + [""]:
        m = QUESTION.match(line)
        if m or not line.startswith(">"):
            if q:
                qas.append((q, clean("\n".join(ans))))
            q, ans = (m.group(1).strip(), []) if m else (None, [])
        elif q:
            ans.append(line)
    return [(q, a) for q, a in qas if a]


def link_targets(values):
    out = []
    for v in values or []:
        out += [m.group(1).strip() for m in LINK.finditer(str(v))]
    return out


def ingest(vault):
    name = os.path.basename(os.path.normpath(vault))
    notes = []
    for root, dirs, files in os.walk(vault):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for f in sorted(files):
            if f.endswith(".md"):
                meta, body = read_note(os.path.join(root, f))
                title = str(meta.get("title") or f[:-3])
                folder = os.path.relpath(root, vault)
                kind = "hub" if folder.startswith("00 ") else "moc" if title.startswith("MOC - ") else "topic"
                notes.append(dict(vault=name, title=title, kind=kind, folder=folder, meta=meta, body=body))

    # resolve titles and aliases inside this vault
    by_name = {}
    for n in notes:
        for a in [n["title"]] + [str(a) for a in n["meta"].get("aliases") or []]:
            by_name.setdefault(a.lower(), n["title"])
    nid = lambda t: f"{name}/{t}"
    resolve = lambda t: by_name.get(t.strip().lower())

    out_notes, sections, edges, qa = [], [], [], []
    for n in notes:
        me, m = nid(n["title"]), n["meta"]
        cites = sorted(set(ARXIV.findall(n["body"])))
        out_notes.append(dict(id=me, vault=name, title=n["title"], kind=n["kind"], folder=n["folder"],
                              level=m.get("level"), aliases=[str(a) for a in m.get("aliases") or []],
                              branch=m.get("branch"), cites=cites))
        for i, (head, raw) in enumerate(split_sections(n["body"])):
            if "interview" in head.lower():
                for q, a in parse_qa(raw):
                    qa.append(dict(note=me, question=q, answer=a))
                continue  # held out of the index: these are the eval labels
            if "mind map" in head.lower() or "concept map" in head.lower():
                continue  # Mermaid diagram source, noise for retrieval
            text = clean(raw)
            if len(text) > 40:
                sections.append(dict(id=f"{me}#{i}", note=me, heading=head, text=f"{n['title']} — {head}\n{text}"))
        seen = set()
        for t in link_targets([n["body"]]):
            r = resolve(t)
            if r and r != n["title"] and r not in seen:
                seen.add(r); edges.append(dict(src=me, dst=nid(r), type="link"))
        for t in link_targets(m.get("prereqs")):
            if r := resolve(t): edges.append(dict(src=nid(r), dst=me, type="prereq"))
        for t in link_targets(m.get("leads_to")):
            if r := resolve(t): edges.append(dict(src=me, dst=nid(r), type="prereq"))
        for c in cites:
            edges.append(dict(src=me, dst=f"arxiv/{c}", type="cites"))
    return out_notes, sections, edges, qa


def main(vaults):
    os.makedirs("data", exist_ok=True)
    all_ = [[], [], [], []]
    for v in vaults:
        for acc, rows in zip(all_, ingest(v)):
            acc += rows
    for fname, rows in zip(["notes", "sections", "edges", "qa"], all_):
        with open(f"data/{fname}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"{fname}: {len(rows)}")


if __name__ == "__main__":
    main(sys.argv[1:])
