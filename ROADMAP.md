# Roadmap

What is deliberately not built yet, and what would trigger building it. Items
leave this file when they land; findings they produce go to `GOTCHAS.md`.

| Item | When |
|---|---|
| `git init` + first commit | **Due now** — experiment 01 is complete and verified |
| Experiment 02: cross-encoder reranker (`bge-reranker-v2-m3`) | Next. Measured headroom, see below |
| SPLADE ablation | Code exists, never ingested. See below |
| Experiment 03: LLM generation / agentic RAG | After 02 |
| Embedder fine-tuning | Later. Needs `accelerate` + `datasets` — both need approval |
| Semantic chunking | Later experiment. Out of scope for 01 by decision |
| Offset-slicing chunker | Only if an uncased or `bge-*-en` model becomes the dense model |
| `pytrec_eval` for official BEIR scoring | Only if the hand-rolled metrics prove unreliable. No trigger yet |
| Qdrant API key / auth | Before any non-loopback exposure |

## Experiment 02 is the highest-value next step, and it is measured

Of the 208 test queries where dense scores `nDCG@10 == 0`, **121 retrieved a
relevant document and ranked it 11th or worse** — 58% of the complete failures
are recoverable by reordering alone, which is exactly what a cross-encoder does.
Only 87 of 648 queries are genuinely unreachable at depth 100.

That headroom is invisible in `recall@100` (0.7072), because that cutoff already
contains those documents. nDCG@10 is bounded by 1.0 here, so the gap to 0.4087
is real headroom rather than a dataset ceiling. `GOTCHAS.md`, `metrics.py`
item 14.

## SPLADE is implemented but has never been ingested

`--with-splade` is wired end to end and refuses cleanly today. Two things to
know before running it:

- `sparse_models` feeds `config_hash`, so it is a **different collection**, not
  a different query. The symptom of a missing SPLADE ingest is "collection does
  not exist", not "vector unavailable".
- It runs on ONNX **CPU** in fastembed with no MPS path, which makes it the
  slowest stage in the pipeline — slower than the dense model on GPU. Budget for
  a full re-ingest, not an incremental one.

Whether it is worth the ingest is an open question: BM25 already loses to dense
by 0.17 nDCG here and fusion with it costs more than it adds, so a learned
sparse branch has to close most of that gap before fusion stops being a tax.

## Things that are deliberately *not* on this roadmap

- **Fixing hybrid's loss to dense-only.** Measured, explained, and corroborated
  upstream as a known regime. It is a property of fusing branches 0.17 apart,
  not a bug. `GOTCHAS.md`, `metrics.py` items 10 and 15.
- **The 38 empty FiQA documents.** They cost 0.00017 nDCG@10 on the test split —
  one query. A real recall ceiling, and an irrelevant one.
