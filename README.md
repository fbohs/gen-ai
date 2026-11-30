# gen-ai

Offline RAG, built one experiment at a time. Hybrid dense + sparse retrieval
over Qdrant, scored with real IR metrics against BEIR relevance judgments — no
LLM in the loop, so quality is measured rather than asserted.

**Experiment 01 — simple RAG over BEIR FiQA — is complete and verified.**

## Results

Full FiQA test split, 648 queries, `BAAI/bge-m3` dense + Qdrant BM25 sparse,
60,990 chunks, max-pooled to documents, retrieval depth 100.

| config | nDCG@10 | recall@10 | recall@100 | MRR@10 |
|---|---|---|---|---|
| `dense` | **0.4087** | 0.4707 | 0.7072 | 0.4986 |
| `dense+bm25+dbsf` | 0.3985 | 0.4770 | 0.6938 | 0.4765 |
| `dense+bm25+rrf` | 0.3898 | 0.4641 | 0.7008 | 0.4727 |
| `bm25` | 0.2393 | 0.2938 | 0.5376 | 0.2975 |

Three findings worth stating plainly:

- **Hybrid loses to dense-only here.** Not a bug. BM25 is 0.17 nDCG behind the
  dense branch on FiQA, and both fusion rules give the weaker branch enough
  weight to cost more than it adds. The leaderboard results where hybrid wins
  fused two *comparable* branches.
- **BM25 anchors the metric code.** Our 0.2393 sits +0.003 from a published
  0.236 (arXiv 2306.07471, confirmed in two tables), which is what makes the
  hand-rolled nDCG trustworthy without `pytrec_eval`.
- **The dense number is above anything re-sourceable.** 0.4087 is ~0.034 above
  the highest bge-m3 FiQA figure that could actually be verified (0.375); the
  M3-Embedding paper reports no BEIR table at all. Not evidence of a bug, but
  not "inside the published band" either. See `GOTCHAS.md`.

Do not read `recall@k` or `precision@k` against 1.0 — FiQA test queries have
2.63 relevant documents on average, so perfect retrieval scores recall@1 0.577
and precision@10 0.260. nDCG@10 is the metric that normalizes this away.

## Quickstart

```
docker compose up -d                                   # Qdrant, loopback only
uv sync --extra dev
uv run python experiments/01_simple_rag/run.py ingest   # ~51 min, dense-bound
uv run python experiments/01_simple_rag/run.py sweep --split test --k 100
uv run python experiments/01_simple_rag/run.py query    # interactive
```

`ingest` is idempotent and resumable: it detects an existing complete collection
and embeds nothing, and a killed run resumes rather than restarting. A config
change that would invalidate stored vectors fails loudly instead of silently
re-embedding.

Pass `--k 100` to `sweep` or the deeper metric cutoffs get clamped to the
default depth of 10 — `recall@100` over a 10-document ranking is `recall@10`
with a wrong label.

Browse past runs:

```
uv run --extra ui streamlit run experiments/01_simple_rag/ui.py
```

## Layout

```
experiments/01_simple_rag/
├── config.py       # settings, collection naming, config hash
├── dataset.py      # FiQA download + load
├── chunking.py     # token-based chunking
├── embedding.py    # dense + sparse encoders
├── store.py        # Qdrant: multi-sparse collection, manifest
├── ingest.py       # existence check → resume/ingest → progress
├── search.py       # dense / sparse / hybrid + fusion
├── metrics.py      # chunk→doc aggregation + IR metrics
├── sweep.py        # run all search configs, comparison table
├── run.py          # CLI entry: ingest | sweep | query
├── results.py      # read data/results/*.json (no torch, no Qdrant)
└── ui.py           # Streamlit viewer over results.py
data/raw/fiqa/      # downloaded parquet + tsv (gitignored)
data/results/       # run JSON (tracked) + per-query JSONL (gitignored, ~3MB/run)
```

Each experiment is a self-contained directory of flat modules that import each
other as siblings and run as scripts. Nothing is shared between experiments;
they are allowed to diverge by copy. `CLAUDE.md` explains why this cannot be
turned into a package.

## Where things are written down

| File | Holds |
|---|---|
| `GOTCHAS.md` | Verified, non-obvious facts per module. Read before changing one. |
| `CLAUDE.md` | Conventions, commands, and rules for working in this repo. |
| `DECISIONS.md` | Design decisions and the reasoning behind them. |
| `ROADMAP.md` | What is deliberately deferred, and until when. |
| `pyproject.toml` | Dependency choices, with the rationale in comments. |
| `docker-compose.yml` | Qdrant setup, with the rationale in comments. |
