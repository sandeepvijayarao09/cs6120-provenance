#!/bin/sh
# Download the raw data and build every index. Safe to re-run: each step skips work already done.
set -e
[ -f data/notes.jsonl ]    || python -m sb.download
[ -f data/notes.jsonl ]    || python -m sb.ingest $(find data/vaults -mindepth 1 -maxdepth 1 -type d)
[ -f data/notes.emb.npy ]  || python -m sb.index notes
