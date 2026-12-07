# Provenance

CS 6120 Natural Language Processing, final project. Sandeep Vijayarao, Fall 2026, Prof. Karl Ni.

Ask questions of my two Obsidian vaults of ML notes (1,084 notes, 10,584 sections, 35,707 typed links).
Answers come only from the notes and their link graph, written by an open model I serve myself
(Gemma 4 12B on Ollama, one NVIDIA L4 GPU on Google Cloud). No web search, no outside LLM API.

**Live:** http://34.73.61.177/

Every answer cites its notes with clickable [n] markers, shows the graph behind the search, and carries a
confidence label (high / medium / low) from a sentence-by-sentence check against the cited sources.
Questions the notes don't cover are declined before the model is called.

## Results (held-out test split)

| Retrieval, 3,275 interview questions | Graph search |
|---|---|
| Recall@10 | 0.875 |
| MRR | 0.616 |
| nDCG@10 | 0.680 (+0.046 [0.039, 0.053] over the untuned fusion) |
| Answer note in the 15 notes sent to the model | 90.0% (interview), 91.1% (two-note) |

| Answers from Gemma 4 12B, 120 test questions | |
|---|---|
| Correct or partly correct | 92.5% [87.5, 96.7] (fully correct 41.7%) |
| Faithfulness (claims backed by the cited notes) | 95.1% [93.3, 96.6] |
| Citations accurate | 78.3% |
| Wrong answers labelled "high" confidence | 0 of 9 (6 were labelled "low") |
| Off-topic and prompt-injection questions declined | 12 of 12 |
| Answer time on one L4 | 7.9 s median, 12.2 s p95 |

The graph doesn't change which note is found first (the top 8 are the same with or without it). It adds
background: 4.4 points more of each answer's prerequisite notes reach the model, and 12 graph notes carry the
same background as 15 plain-search notes. Full numbers, confidence intervals and the answer-quality eval are
in the report (`report/report.pdf`) and `results/`.

## How it works

1. **Ingest** (`sb/ingest.py`). Each note is split at its H2 headings. Wikilinks and the `prereqs` /
   `leads_to` frontmatter become typed graph edges. Interview questions are pulled out into `qa.jsonl`
   and kept out of the index, because they are the eval set.
2. **Index** (`sb/index.py`). BM25 (bm25s) and dense embeddings (bge-base-en-v1.5) for every section.
3. **Retrieve** (`sb/retrieve.py`).
   - BM25 and dense section rankings (depth 200) are fused with weighted reciprocal rank fusion
     (BM25 1, dense 0.5). A note scores the sum of its best 3 sections. Weights were tuned on the dev split only.
   - The top 8 notes seed a personalized PageRank (alpha 0.3) on their local graph: the seeds plus every
     note linked to them. Edges are weighted 1/sqrt(deg u · deg v) so hub notes don't soak up the walk.
   - The walk is fused back with the search ranking.
4. **Answer** (`app.py`). The best section of each of the top 15 notes goes to Gemma 4 12B through
   Ollama's chat API (temperature 0.2, 16k context). The prompt allows only the numbered notes and asks for
   [n] citations, or to say the notes don't cover it.
5. **Check.** Each sentence is compared with the notes it cites (cosine of bge embeddings). Uncited or
   weakly supported sentences are flagged, and the flags set the confidence label. If no section is close to
   the question (top cosine under 0.45), the app says so without calling the model.

## Run locally

Needs Python 3.12 and [Ollama](https://ollama.com).

```bash
python -m venv .venv && .venv/bin/pip install torch -r requirements.txt
ollama pull gemma4:12b                 # 8 GB; gemma4:e2b (7 GB) for a small laptop
./build_data.sh                        # downloads the vaults and builds every index
.venv/bin/uvicorn app:app --port 8011  # open http://localhost:8011
```

`build_data.sh` downloads the raw vaults (`sb/download.py`), then ingests and indexes them. It is safe to
re-run: each step skips work already done.

**Data.** The corpus is two Obsidian vaults of ML notes I wrote, *ML Foundations* (464 notes) and *LLM
Engineering* (620): 1,084 notes, 10,584 sections, 2.1M words, 4,162 held-out interview questions. They
are published as the repo's [data-v1 release](https://github.com/sandeepvijayarao09/cs6120-provenance/releases/tag/data-v1)
(two archives, 6.7 MB), which `sb/download.py` fetches by default. Set `VAULT_URLS` to use other copies, or
put the vault folders in `data/vaults/` yourself. The dev/test split is fixed in `sb/split.json`.

Settings (environment variables): `LLM_URL` (Ollama, default `http://localhost:11434`), `LLM_MODEL`
(default `gemma4:12b`), `LLM_THINK=1` for thinking models such as qwen3, `PER_IP_HOUR` and `DAILY_ANSWERS`
(rate limits).

## Run with Docker

```bash
docker build -t provenance .
docker run --network host -v $PWD/data:/app/data -e PORT=8080 provenance   # Linux, Ollama on the host
# macOS: docker run -p 8080:8080 -v $PWD/data:/app/data -e LLM_URL=http://host.docker.internal:11434 provenance
```

On first start the container downloads the data and builds the indexes; later starts reuse `data/`.

## Deploy on Google Cloud

`deploy/vm.sh` creates one VM with a GPU, installs Docker and Ollama, pulls the model, and runs the app on
port 80. Run it from the repo root after `gcloud auth login` and `gcloud config set project <project>`.

```bash
SPOT=1 ./deploy/vm.sh         # g2-standard-8 + one L4, Gemma 4 12B (spot: cheaper, and in stock more often)
GPU=t4 ./deploy/vm.sh         # one T4 instead
GPU=0 MODEL=gemma4:e2b ./deploy/vm.sh   # CPU only, slower answers
```

It tries each US zone until one has a GPU. Stop the VM when you're done:
`gcloud compute instances stop second-brain-gpu --zone <zone>`.

## Evaluate

The eval set is the 4,162 interview questions pulled out of the notes, plus two-note questions that need a
note and one of its prerequisites. The split is by note (md5 of the note id): 20% dev for tuning, 80% test
for reporting, so dev and test never share a note.

```bash
python -m sb.evaluate test           # retrieval: R@10, MRR, nDCG@10, ctx@10, with paired-bootstrap 95% CIs
python -m sb.tune_fusion dev         # the fusion grid (dev only); `test` scores the chosen setting once
python -m sb.graph_value             # where the graph helps: background coverage, navigation
LLM_URL=http://localhost:11434 python -m sb.served_eval gen gemma4:12b   # answers from the served model
python -m sb.rag_eval dev base       # stage-by-stage answer eval (uses Claude as the grader, needs a key)
```

Metrics:
- R@10, MRR and nDCG@10: is the note that holds the answer found, and how high.
- ctx@10: share of the answer note plus its prerequisites that land in the top 10.
- Answer quality: correctness, faithfulness (share of claims the notes support), citation accuracy,
  refusals, and answer time.

Outputs go to `results/`.

## Graph agent (offline)

`sb/graph_agent.py` is an agent loop over the data files that finds links the notes are missing. It is not
part of the app. For each note that is new or changed since the last run, it takes the closest notes it
isn't linked to, asks the served model whether one is a prerequisite of the other (or a see-also), and
keeps a proposal only if the model quotes, word for word, a phrase from one note that names the other
note's topic. Hub notes and prerequisites that would close a cycle are dropped. Proposals go to
`data/proposed_edges.jsonl` for review; `--apply` adds them to the graph and keeps a backup.

```bash
LLM_URL=http://localhost:11434 python -m sb.graph_agent --limit 20   # ~6 s a note on one L4
python -m sb.graph_agent --apply
```

On the first 20 notes it proposed 7 links, all real prerequisite gaps (for example, Maximum Likelihood
Estimation -> Generalized Linear Models: the GLM note says the models are "fit by maximum likelihood"
but never linked it), and dropped 34 candidates it couldn't back with a quote.

## Layout

```
app.py              FastAPI app: /search, /ask, /info, the page
static/index.html   the front end (d3 is served locally; the page loads nothing from outside)
sb/                 ingest, index, retrieve, and the eval scripts
build_data.sh       download + build every index
deploy/vm.sh        the GCP GPU VM
report/             the report (LaTeX + PDF)
results/            eval outputs
```
