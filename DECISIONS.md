# Decisions

Design choices that the code cannot explain on its own, with the reasoning that
produced them. Decided during experiment 01 and still in force.

These are settled, not immutable: reversing one needs a reason, not a
preference. Measured consequences of a decision live in `GOTCHAS.md`.

The dataset throughout is BEIR **FiQA** (`BeIR/fiqa` + `BeIR/fiqa-qrels`) — not
FinQA, which is an unrelated dataset with a confusingly similar name.

## 1. Experiments are self-contained; nothing is shared between them

Each experiment is one directory of flat modules. The earlier `src/genai/`
shared-package layout was dissolved into `experiments/01_simple_rag/`.

Experiments are **allowed to diverge by copy.** A shared package would couple
experiment 02's needs to experiment 01's verified behaviour, and the whole point
of a numbered experiment is that its numbers stay reproducible after the next
one starts. Duplication is the cheaper failure here.

## 2. Experiment 01 terminates at retrieval plus metrics — no LLM

Retrieval quality is measurable with IR metrics against BEIR judgments; adding
generation would replace a number with an opinion. Reranking is experiment 02,
generation experiment 03.

## 3. The collection name encodes config, and a hash backs it up

Collection names are per-config, full-length, with `/` → `--` and an 8-character
config hash suffix.

Both halves are needed. The **name** is for humans — configs never overwrite
each other and are browsable in the dashboard. But a name cannot capture
everything that affects stored vectors (title concatenation, chunk threshold,
normalization, tokenizer, corpus content), so the **hash** carries correctness.
Slashes are replaced because collection names sit in REST URL paths.

Query-time settings (`dense_k`, `sparse_k`, `final_k`, `fusion`) are
deliberately excluded from the hash: tuning `k` must not invalidate a 51-minute
ingest.

## 4. One collection holds multiple named sparse vectors

Never one collection per sparse model. `bm25` and `splade` are named vectors in
the same collection, selected at query time.

The dense side is the expensive half and gets embedded **once**; every search
permutation across dense, sparse, and fusion then becomes nearly free. One
collection per sparse model would re-embed the dense vectors per variant.

## 5. A config mismatch fails loudly; an incomplete ingest resumes

Never silently re-embed, never auto-drop, never restart from zero.

Staleness is detected in three layers — the collection name, the stored
manifest, and `status`/count — because each catches what the others miss: the
name catches config changes that should produce a new collection, the manifest
catches changes that would silently corrupt an existing one, and `status` catches
a killed process. A mismatch names the differing fields and stops; the user
chooses whether to change config back or accept a new collection.

## 6. Chunking is token-based, in the embedding model's own tokenizer

Models truncate past `max_seq_length` **silently** — no error, the tail is just
dropped — so chunk length must be counted in the unit the limit uses. The
word→token ratio swings 1.2–2.5x with content, and financial text is the bad
case (`$1,234.56`, `EBITDA`, tickers, URLs each become several tokens while
counting as one word). Only the model's own tokenizer counts what the model will
actually process.

The 512-token threshold is a retrieval-granularity choice, not a model limit —
bge-m3 allows 8192. Documents under the threshold pass through as a single
unmodified chunk.

## 7. Document text follows the BEIR convention exactly

`(title + " " + text).strip()`. Deviating makes nDCG incomparable to published
numbers, which would cost the only external check the pipeline has. (On FiQA
every title is empty, so this is a no-op here — but it is load-bearing for the
next dataset.)

## 8. Chunks are pooled to documents by max, and pooling is pluggable

qrels judge **documents**; retrieval returns **chunks**. Something must bridge
them, and the choice measurably moves nDCG.

Max matches what relevance means — "this document contains an answer." Mean
punishes a long document with one excellent passage; sum has a length bias where
long documents win for having more chunks. Pluggable so max/mean/sum stays a
one-line ablation.

## 9. Metrics are hand-rolled, not `pytrec_eval`

Official BEIR scoring uses `pytrec_eval`; adding it is a dependency for one
number. The risk was tie-handling and zero-qrel drift, so the conventions are
documented and the output is anchored against published BM25 (0.2393 vs 0.236).
That +0.003 agreement is what makes the hand-rolled code trustworthy. Revisit
only if the anchor breaks.

## 10. One sweep runs every search config

Not one config per invocation. Query embeddings are cached across configs within
a sweep, so the marginal cost of another config is a Qdrant query — comparison
is the point of the tool, and a per-config invocation would re-encode 648
queries each time.

## 11. The full corpus is the default; `--limit` is for debugging only

A limited ingest is recorded in the manifest, because a 200-document collection
is not the same dataset as a 57,638-document one and must never be mistaken for
one by a completeness check.

## 12. The results viewer cannot import the retrieval stack

`results.py` reads `data/results/*.json` with no `torch` and no Qdrant import,
and must not import `sweep`. The price is a duplicated schema constant, paid
knowingly: the alternative is that opening the UI drags in a 2GB model stack,
and that `streamlit` stops being an optional extra. Run artefacts are the
contract between the two sides, so the schema stays flat and stable.
