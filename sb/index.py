"""Build search indexes: BM25 + dense embeddings for the note sections.

Usage: python -m sb.index notes
Writes data/<name>.bm25/, data/<name>.emb.npy (float16, L2-normalised), data/<name>.ids.json
"""
import json, os, sys
import bm25s, numpy as np
from sentence_transformers import SentenceTransformer

EMBEDDER = "BAAI/bge-base-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge convention


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load(name):
    rows = [json.loads(l) for l in open("data/sections.jsonl")]
    return [r["id"] for r in rows], [r["text"] for r in rows]


def build(name):
    ids, texts = load(name)
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize(texts, stopwords="en"))
    retriever.save(f"data/{name}.bm25")
    model = SentenceTransformer(EMBEDDER, device=device())
    model.max_seq_length = 512
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    np.save(f"data/{name}.emb.npy", emb.astype(np.float16))
    json.dump(ids, open(f"data/{name}.ids.json", "w"))
    print(name, len(ids), emb.shape)


if __name__ == "__main__":
    build(sys.argv[1])
