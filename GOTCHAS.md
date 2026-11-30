# Gotchas

Things that are true, non-obvious, and verified by measurement — each one would
otherwise be rediscovered as a bug, or deleted by a well-meaning
"simplification". This file outlives any individual task or planning doc.

One section per module as it lands. Keep entries in this shape: **what**, **why
it matters**, **what not to undo**. Constraints are addressed to the module that
has to honour them, not to a task number — task numbers move, modules don't.

---

## Index

| Section | Items | Covers |
|---|---|---|
| `chunking.py` | 6 | Token windows, the lossy round trip, the 38 empty docs |
| `config.py` | — | Why aliased settings fields were unusable |
| `embedding.py` | 8 | Dense prompts, multi-sparse, batching and throughput |
| `store.py` | 8 | Multi-sparse schema, the ingest manifest, point IDs |
| `ingest.py` | 7 | Resume, progress, what `--limit` costs you |
| `search.py` | 9 | Configs, fusion, ties, the prefetch cap |
| `metrics.py` | 15 | Chunk→doc pooling, and the convention behind every number |
| `run.py` / `sweep.py` | 10 | The sweep, the result files, what `--k` costs |
| `dataset.py` | 4 | What FiQA actually contains |
| `results.py` / `ui.py` | 10 | The Streamlit results viewer |

### The fifteen that bite hardest

Each one has cost someone time already. References are `section §item`.

1. **Empty-string prompts.** bge ships `{'query':'','document':''}` — a truthy
   dict with a missing prefix. Check by value. → `embedding.py` §1
2. **BM25 asymmetry.** `query_embed()` for queries, `embed()` for documents.
   Mixing them is silent quality loss. → `embedding.py` §4
3. **IDF modifier.** Required for BM25 (fastembed emits raw TF), wrong for
   SPLADE (weights are already final). → `embedding.py` §2, `store.py` §6
4. **FiQA split mixing.** `queries.parquet` holds train+dev+test in one file.
   → `dataset.py` §2
5. **BEIR document construction.** `(title + " " + text).strip()`, or nDCG is
   not comparable. → `dataset.py` §1, `DECISIONS.md` #7
6. **`_ID_NAMESPACE`** in `store.py` must never change — it orphans every
   existing point. → `store.py` §8
7. **Slashes in collection names** break REST routing, hence `/` → `--`.
   → `DECISIONS.md` #3
8. **Query-time settings must not affect `config_hash`,** or tuning `k`
   invalidates a 51-minute ingest. → `DECISIONS.md` #3
9. **Tokens, not words.** Silent truncation past `max_seq_length`; the word→
   token ratio is unstable and worse on financial text. → `DECISIONS.md` #6,
   `chunking.py` §1–2
10. **`uv sync` can mask an empty editable install.** → `CLAUDE.md`, Commands
11. **A metric cutoff deeper than the retrieval depth** is a lie, not a low
    score. Pass `--k 100` for the deep numbers. → `metrics.py` §7,
    `run.py`/`sweep.py` §2
12. **Reading raw `recall@k` / `precision@k` against 1.0.** Perfect retrieval
    scores recall@1 0.577 and precision@10 0.260 on FiQA. → `metrics.py` §4
13. **Library progress bars keyed off the logging level.** sentence-transformers
    prints one per `encode_query` when the root logger is at INFO; the default
    is not "off". → `run.py`/`sweep.py` §6, `ingest.py` §7
14. **`--with-splade` is a different collection, not a different query.** The
    symptom of a missing SPLADE ingest is "collection does not exist".
    → `store.py` §7, `run.py`/`sweep.py` §3
15. **`streamlit run` binds 0.0.0.0** and advertises a public URL;
    `.streamlit/config.toml` pins it to loopback and is only read from the
    project root. → `results.py`/`ui.py` §3

---

## `chunking.py` — token windows

Docs at or under `chunk_threshold_tokens` are stored whole and untouched (~95%
of FiQA). The rest are cut into `chunk_size` token windows overlapping by
`chunk_overlap`, and turned back into text. Everything below is a consequence of
that last step.

### 1. The token → text round trip is lossy, and can come back LONGER

Chunks are cut in token space, then decoded back to text. Decoding is not exact:

```
original:   "$1,234.56"
to tokens:  [1002, 1015, 1010, 22884, 1012, 5179]
back again: "$ 1, 234. 56"      <- spaces appeared
```

Re-count that text and it is **2 tokens longer** than the window that produced
it (measured: +2 on bge-small, +1 on bge-m3).

So a 512-token window can become 514 tokens of stored text. Labelling that chunk
"512" would be a lie, and 514 is past bge-small's 512 limit — which the model
truncates **silently**, no error, tail dropped. That is the exact failure
token-based chunking exists to prevent, so it must not be reintroduced by
trusting the window length.

`Chunk.token_count` is therefore measured on the final text, not taken as
`len(window)`, and a window that comes back over budget is trimmed by one token
and re-measured (`TokenChunker._emit`). Nothing is lost — the trimmed token is
in the next chunk, which starts `chunk_overlap` tokens earlier.

**Invariant to keep:** `len(encode(chunk.text)) == chunk.token_count <= chunk_size`.
Asserted per chunk in the tests, and verified across all 60,990 real chunks.

### 2. BERT-family tokenizers leak `##` into chunk text

WordPiece splits uncommon words and marks the continuation pieces with `##`:

```
"EBITDA"  ->  "e" + "##bit" + "##da"
```

Glueing pieces back into text normally eats those markers. But when a chunk
*starts* mid-word, the first piece keeps its marker, because the join that
removes `" ##"` has no space in front of it to consume:

```
chunk text:  "##bitda of $ 1, 234. 56 for aapl ..."
              ^^ would be embedded, and shown to users
```

It gets stripped — but **only using the prefix the tokenizer itself reports**
(`backend_tokenizer.model.continuing_subword_prefix`), never a hardcoded `"##"`.
FiQA doc 20255 genuinely begins `#####&amp;#009;`, and bge-m3 has no such
convention, so a blind strip would corrupt real text. Verified on that doc.

Affects bge-small/base/large-en only. bge-m3 (SentencePiece) does not do this.

### 3. Split chunks store rebuilt text, NOT a substring of the original

Follows from (1). For the ~5% of docs that split, stored text is whatever the
decode produced: whitespace is respaced, and an **uncased** model lowercases it.
bge-m3 preserves case, so the default config is unaffected — this only bites if
a bge-`*`-en model becomes the dense model.

The better fix, if it ever matters: encode with `return_offsets_mapping=True` and
slice the **original** text by character offsets. Chunk text would then be an
exact substring, and (1), (2) and (3) all disappear. Not done because the
chunker was specified as decode-back-to-text.

> **Constrains `store.py` (manifest):** switching to offset slicing changes
> stored text *without* changing `config_hash` — the hash covers settings, not
> implementation. The manifest cannot currently tell the two apart. Either put a
> chunker implementation marker in the manifest, or accept that two ingests with
> different chunk text are indistinguishable.
>
> **CLOSED** by `CHUNK_TEXT_IMPL` (this module) carried as `chunker.impl` in the
> manifest. If you make that switch, **bump the marker** — it is the only thing
> that will make the two ingests distinguishable, and `store.check()` raises on
> it. See the `store.py` section.

### 4. 38 FiQA docs are empty, and all 38 are judged in the qrels

They are `title=''`, `text=''` in BEIR — genuinely empty, so they produce zero
chunks. Not a chunking bug, but it propagates:

> **Constrains `ingest.py` (resume/completeness):** compare against
> `expected_chunks` from `estimate_chunk_count`, never against the document
> count. 57,638 docs produce 60,990 chunks and 38 docs produce nothing, so a
> `count == docs` check can never pass and a complete ingest would look partial
> forever.
>
> **CLOSED** by `ingest.survey_corpus`, which carries `expected_chunks` into
> the manifest and reports `empty_doc_ids` separately. It agrees with
> `estimate_chunk_count` by construction (both delegate to `doc_chunks`) and a
> test pins that; the dropped docs are logged as a warning, not inferred.

> **Constrains `metrics.py` and any run report:** those 38 are unretrievable by
> construction, so a few queries hold a relevant doc that no retriever can ever
> return. It is a recall ceiling in the dataset, not a retrieval failure. Do not
> debug it as one.

### 5. `estimate_chunk_count` is exact, and costs a second full pass

It runs the real chunker over the real docs (~16s for FiQA), because the number
is a completeness target for resume — an approximation would make a complete run
look partial.

Both it and ingest must go through `doc_chunks()`, which is where
`doc.content()` is applied. The title is part of what gets chunked: it shifts
every token offset and can push a doc over the threshold on its own. An estimate
built from `doc.text` while ingest chunks `doc.content()` hands resume a target
the real run can never reach.

### 6. Two warnings it emits, both silent-divergence guards

- **chunk budget vs `model_max_length`** — encode adds 2 special tokens, so
  `chunk_size=512` on bge-small (limit 512) is already 2 tokens into silent
  truncation. Fires for bge-small; silent for bge-m3 (8192).
- **tokenizer != `settings.tokenizer_id`** — `tokenizer_id` feeds `config_hash`
  and therefore the collection name, so chunking with a different tokenizer
  fills a collection whose name describes token boundaries it does not have.

Unrelated noise to expect: `transformers` logs its own "Token indices sequence
length is longer than the specified maximum" line per long doc when the
tokenizer's limit is small (bge-small). Harmless — that id list is never fed to
the model — but it clutters an ingest log.

### Measured, full corpus (bge-m3, size=512, overlap=64, threshold=512)

```
docs=57,638   chunks=60,990   split=2,769 (4.80%)   docs yielding nothing=38
max token_count=512          chunks over chunk_size=0
15.9s per pass, ~3,600 docs/sec, single process
estimate_chunk_count=60,990  — identical to real chunking
collection: 01_simple_rag_fiqa_baai--bge-m3_token512-64-thresh512_e7689a1b
```

### Wiring

`TokenChunker(dense.tokenizer, settings)`. `DenseEncoder.tokenizer` now exists
and returns the loaded model's own tokenizer; use it rather than reaching
through `dense.model.tokenizer`. The chunker must always be built from the
tokenizer of the model that will embed the text.

---

## `config.py` — aliased fields were unusable

Found while adding `fastembed_cache_dir`; it had been broken for
`qdrant_api_key` the whole time.

**`validate_by_name=True` is required in `model_config`.** With a
`validation_alias` set and this flag off, pydantic accepts *only* the alias
spellings — so `Settings(fastembed_cache_dir=...)` was silently ignored and the
field kept its default. That is the exact dropped-override failure
`_reject_unknown_settings` exists to catch, except worse: it never reaches a
validator at all, so nothing can complain. Alias resolution is unaffected; a
prefixed env var still beats an unprefixed one.

**`_reject_unknown_settings` must treat validation-alias names as known.**
pydantic-settings rekeys an aliased field to its **first alias** before
validators run, so both `Settings(qdrant_api_key=...)` and an unprefixed
`QDRANT_API_KEY` arrive in `data` as `"GENAI_QDRANT_API_KEY"` — not a field
name. The stray-kwarg check rejected them outright:

```
QDRANT_API_KEY=from-compose  ->  ValidationError:
  GENAI_QDRANT_API_KEY: not a setting
```

So the alias that exists specifically so one value can feed both
docker-compose and the client was itself rejected. The check now also passes a
key whose upper-cased name is in `_known_env_names()`. A real typo
(`dense_modl=`) is still caught — pinned by a test, because widening that
check is how it would quietly become a hole.

Any future field with a `validation_alias` depends on both of these.

---

## `embedding.py` — dense prompts, multi-sparse, batching

### 1. bge ships prompts whose VALUES are empty, so truthiness lies

bge models ship `prompts={"query": "", "document": ""}` — both keys present,
both values empty. Every natural guard passes while the prefix is actually
missing:

```python
if not model.prompts:          # False: the dict is non-empty
if "query" in model.prompts:   # True: the key exists
```

The query instruction is then silently absent and the only symptom is lost
recall. `_apply_fallback_prompts` therefore checks **per key, by value**
(`if not own.get(role)`), which catches absent *and* empty.

Measured, bge-small, same text through both paths:

```
prompts after fallback   {'query': 'Represent this sentence for searching
                          relevant passages: ', 'document': ''}
query  vs document       0.966344   <- the prefix measurably moves the vector
document vs plain encode 1.000000   <- bge passages correctly take no prefix
L2 norms                 1.000000 both
```

(An earlier run measured 0.972181 for the same comparison on other text — the exact
value is text-dependent; what matters is that it is well under 1.0.)

`FALLBACK_PROMPTS` is only consulted when the model supplies nothing of its
own — applying both would double-prefix.

**bge-m3 is deliberately absent from `FALLBACK_PROMPTS`.** It is trained
WITHOUT instructions; adding one makes it worse. Prefix requirements are
per-model facts, not a family convention — do not "complete" the table.

### 2. BM25 and SPLADE need DIFFERENT Qdrant modifiers

The one thing in this module that is silently wrong if copied rather than
checked. Both are sparse vectors in the same collection, and they must not
share a modifier:

| vector name | model | modifier | why |
|---|---|---|---|
| `bm25` | `Qdrant/bm25` | `Modifier.IDF` | fastembed emits the **term-frequency half only** and leaves IDF to Qdrant, computed per shard at query time |
| `splade` | `prithivida/Splade_PP_en_v1` | `Modifier.NONE` | weights are **learned and final** (`log1p(relu(logits))` max-pooled) and already carry corpus-level term importance |

Getting either one wrong produces plausible-looking rankings:

- BM25 **without** IDF degenerates to a plain TF dot product — common and rare
  terms weigh the same.
- SPLADE **with** IDF counts term rarity twice, once in the learned weight and
  once server-side.

Evidence: fastembed declares this itself as `requires_idf` on each model
description — `True` for `Qdrant/bm25` (and bm42, miniCOIL), unset for
`Splade_PP_en_v1`. `bm25.py`'s own docstring: *"expected to be used with
`modifier="idf"`"*. Qdrant's docs agree: SPLADE already includes corpus-level
term weighting, so the modifier would count rarity twice.

`sparse_modifier()` reads that flag rather than hardcoding the answer, since
fastembed is what produces the vectors. Both resolutions are pinned in
`tests/test_embedding.py::TestSparseModifiers` so an upstream flag change fails
a test instead of quietly changing a new collection's geometry.

> **Constrains `store.py`:** `sparse_vectors_config` takes one entry per name
> with that name's own modifier — use `MultiSparseEncoder.modifiers`, do not
> apply IDF collection-wide.

### 3. The sparse vector NAME is collection schema, not a label

`SPARSE_VECTOR_NAMES` maps model id → vector name (`"bm25"`, `"splade"`). Names
are fixed at collection creation and not retrofittable. Re-pointing an existing
name at a different model changes what a stored vector *means* while the
collection — and its `config_hash` — still claims otherwise. Add names; never
repoint one. `sparse_vector_name()` raises on an unknown model rather than
deriving a name from the model id, because a derived name would move with any
upstream rename and orphan every vector written under the old spelling.

Iteration is sorted by vector name, so `settings.sparse_models` **order** never
reaches the collection schema — matching `config_hash`, which sorts the list.

### 4. `query_embed` vs `embed` is a per-model fact, not a BM25 special case

Both encoders use fastembed's `query_embed` for queries, because that is where
each model declares its own query path:

- **BM25 overrides it** — asymmetric. Documents carry TF-weighted values,
  queries carry term indices at weight 1.0. Verified: doc values
  `[1.5498, 1.5498, 1.5498]` vs query `[1.0, 1.0, 1.0]`. Using `embed()` for a
  query applies document TF weighting and skews ranking.
- **SPLADE does not override it** — it falls through to `embed()` by design,
  because SPLADE is symmetric and expands both sides. Verified: SPLADE query
  values are learned weights (`[0.9367, 1.6811, 0.0324]`), not 1.0s.

So neither side should be special-cased in our code. Deferring to the model is
what keeps a future sparse model correct for free.

### 5. Naive sub-batching for a progress bar costs HALF the dense throughput

ST sorts its **entire** input by length so each batch pads to a similar maximum.
Slicing the caller's arbitrary order into sub-batches to report progress throws
that away:

```
bge-m3 / MPS, 512 real FiQA chunks (p50=130, max=512 tokens), bs=16
  one call                17.2 docs/sec
  naive sub-batching       8.5 docs/sec     <- 50.4% slower, same vectors
```

`encode_documents` therefore cuts its sub-batches in **length order** and
scatters the vectors back into input order, which brings the overhead to
nothing (20.0 vs 20.0 docs/sec over 1024 chunks). The scatter is the risky part:
an off-by-one there pairs text N with text M's vector — wrong results, no error
— so it is pinned by
`tests/test_embedding.py::TestDenseProgress::test_order_survives_length_sorted_subbatching`.

Do not "simplify" this back to `for batch in batched(texts)`.

### 6. SPLADE is the slowest stage in the pipeline — slower than the dense model

fastembed runs SPLADE as ONNX on **CPU** — there is no MPS backend — while the
dense model gets the GPU. At 6.8 docs/sec it is ~3x slower than bge-m3 on MPS
(20.0) and ~1,130x slower than BM25 (7,696), so it, not the embedding model,
sets the wall clock once enabled. That is why it is opt-in and BM25-only is the
default.

### 7. fastembed caches its models in macOS TEMP, so "no network" is not true

Discovered while measuring SPLADE, and it affects the **default** BM25 path too.
`fastembed.common.utils.define_cache_dir()` with no `cache_dir` argument
resolves to `tempfile.gettempdir()`, not `~/.cache/huggingface`:

```
/var/folders/0b/29gmty3958ddt_wznznc0s0h0000gn/T/fastembed_cache
  blobs                            507M      <- SPLADE weights live here
  models--Qdrant--bm25
  models--Qdrant--Splade_PP_en_v1
~/.cache/huggingface/hub           SPLADE absent
```

macOS purges `/var/folders/*/T` on reboot and under disk pressure, so this is
cache in the evictable sense. Consequences:

- `config.py`'s "all local, no network after first download" holds for the
  dense model (real HF cache) but **not** for either sparse model.
- An offline or post-reboot run re-downloads — 532MB for SPLADE, ~10MB for
  BM25 — or fails. BM25 being the default means this can break a plain ingest,
  not just `--with-splade`.
- A 2.5h `--with-splade` ingest is exposed to a surprise download at step one.

**Fixed.** `settings.fastembed_cache_dir` defaults to `~/.cache/fastembed` —
sibling of the HF cache where the dense model already lives, durable, shared
across experiments — and `MultiSparseEncoder` passes it as `cache_dir=` on
every `SparseTextEmbedding`. Never leave that argument off.

Verified with `HF_HUB_OFFLINE=1` after moving the existing weights across:
bm25 loads in 0.07s, bm25+splade in 0.39s, against 48.8s when it was
downloading.

Three things that keep it fixed:

- `fastembed_cache_dir` is **not** in `ingest_config()`, so it does not touch
  `config_hash`. A path says where bytes live, not what is computed from them;
  in the hash it would change the collection name on a machine that merely
  caches weights elsewhere, orphaning a valid collection.
- A validator **warns** (not raises — temp is legitimate in CI) when the
  resolved dir sits under `tempfile.gettempdir()`, so the original default
  cannot come back silently through an env var nobody reads.
- `FASTEMBED_CACHE_PATH`, fastembed's own var, is honoured as an alias, so an
  existing override keeps working instead of being silently replaced.

### 8. A BIGGER `embed_batch_size` is SLOWER here — padding, not parallelism

The natural instinct for "make the ingest faster" is to raise the batch size.
On bge-m3/MPS over real FiQA chunks it goes the wrong way, monotonically:

```
bs   chunks/sec   60,990 chunks   vs bs=16     padded tokens (modelled)
 1       21.40        47.5 min       0.98x      182,798   (+0.0%)
 2       23.86        42.6 min       1.15x      191,524   (+4.8%)
 4       23.94        42.5 min       1.15x      201,344  (+10.1%)
 8       22.19        45.8 min       1.07x      211,368  (+15.6%)
16       20.91        48.6 min       1.00x      224,224  (+22.7%)   <- current default
32       19.11        53.2 min       0.91x      241,696  (+32.2%)
64       16.35        62.2 min       0.78x      265,344  (+45.2%)
```

**Why: the model is already compute-saturated, so extra batching buys nothing
and costs padding.** sentence-transformers length-sorts the call and pads each
batch to its own longest sequence, so a wider batch spans a wider length band
and processes more padded tokens. FiQA chunks are p50=130 / p90=413 / max=512 —
a 3.9x spread at the 90th percentile — which is what makes the effect this
large. The right-hand column is a pure arithmetic model of padded tokens (no
GPU), and it predicts the measured ratios to within a few percent across the
whole range, so this is the mechanism and not a coincidence.

Below bs=2 it reverses: bs=1 has *zero* padding waste and is still 12% slower
than bs=4, because per-batch Python and kernel-launch overhead finally
dominates. The optimum is the bottom of those two curves: **bs=4** (bs=2 is
indistinguishable, 42.6 vs 42.5 min).

Consequences:

- `embed_batch_size=16` leaves ~13-15% on the table: ~42.5 min instead of
  ~48.6 min for the full corpus. Measured as 1.15x in a single interleaved run,
  and 1.14x across two separate runs.
- Re-derive the optimum with the padded-token model, not the GPU, when the
  model or the corpus length mix changes. It costs nothing and it was accurate
  here.
- Do NOT generalize this to CUDA or to a corpus of uniform-length text. It is a
  consequence of a wide length distribution plus a model large enough to
  saturate the device at tiny batches.

**Batch size does not change what gets stored — verified exactly.** bs=32 and
bs=64 reproduce bs=16's vectors bit for bit (`max|delta| = 0.000e+00`, min
cosine `1.000000000000` over 1024 chunks), so bge-m3's masked pooling is
genuinely padding-invariant. That is what makes `embed_batch_size`'s absence
from `ingest_config()` correct rather than merely convenient: it is a
throughput knob, tunable mid-project without invalidating a collection.
Contrast fp16, which would change the vectors while leaving `config_hash`
identical — that one would need a manifest marker like `chunker.impl` before it
could be shipped.

Methodology, because it is easy to get a wrong answer here: batch sizes
**interleaved** across repetitions (an M4 Pro throttles under sustained GPU
load, and blocked runs charge all the drift to whichever config ran last), one
warm-up call discarded (MPS compiles kernels on first use), and encoding done
in 256-chunk calls to match `ingest.CHUNK_BATCH` — a single 1024-chunk call
gives ST a wider sorting pool than production ever has and flatters every
config.

### Measured (M4 Pro, 48GB; real FiQA chunks, p50=130 / p90=413 / max=512 tokens)

```
                                     docs/sec      60,990 chunks
dense  bge-m3        MPS, bs=16          20.0      51 min
dense  bge-m3        MPS, bs=4           23.9      43 min   <- optimum, item 8
  one call vs with progress         20.0 / 20.0    (+0.3%, i.e. noise)
sparse bm25          CPU              7,696        8 sec
sparse bm25+splade   CPU                  6.8      149 min (2.5 h)
```

3 runs each, spread under 2%. Stages are sequential per batch, so a full ingest
is ~51 min BM25-only and ~51 + 149 = **~3.3 h** with SPLADE. One-time cost:
532MB download, ~48s.

> **Constrains `ingest.py` and any runtime estimate:** BM25-only is dense-bound at
> ~51 min; `--with-splade` is a ~4x wall-clock decision, not a flag to flip
> casually. Embedding excludes chunking (~16s/pass) and upsert.

---

## `store.py` — multi-sparse schema + the ingest manifest

One collection holds `dense` plus one named sparse vector per configured model.
The manifest lives in the collection's own **metadata**, so it cannot be
separated from the data it describes.

### 1. Collection metadata is a real key-value store, and it is updatable

The question was whether `create_collection(metadata=...)` survives a read back
and can be changed afterwards (the manifest has to flip `status` at the end of
an ingest). All verified against qdrant-client 1.20.0 / server v1.20.2:

```
create_collection(metadata={...})     -> stored
get_collection().config.metadata      -> returns it (REST and gRPC)
update_collection(metadata={...})     -> True, and the change is visible
```

It is NOT on `CollectionInfo` directly — it is `info.config.metadata`, and
`CollectionInfo.model_fields` does not list it, so "no metadata field" is a
wrong conclusion from the wrong object. Raw REST shows it under
`result.config.metadata`.

**So there is no sentinel point.** A reserved point carrying the manifest as a
payload was the fallback, and it is not needed: it would also have to be
excluded from `count()`, from `existing_doc_ids()` and from every search, which
is four places to forget.

Also verified, by accident and worth keeping: the metadata survived an
**unclean host shutdown** and container restart. It is part of the collection
config, not a cached field.

### 2. Metadata merge rules — the manifest's single-key layout depends on them

`update_collection(metadata=...)` **merges at the top level only**, and that is
load-bearing:

| write | effect |
|---|---|
| `{"manifest": {...}}` over an existing `manifest` | **replaces the whole value** — nested keys do not merge |
| `{"other": 1}` | leaves `manifest` untouched |
| `{"k": None}` where `k` exists | **deletes `k`** |
| `{"k": None}` where `k` does not exist | no-op (REST), dropped before send (gRPC) |
| `{"k": {"inner": None}}` | `inner` stored as a real null, both transports |

Consequences, all deliberate:

- The whole manifest sits under **one** key, so every write is a full replace
  and a field removed by a schema change cannot survive as a stale leftover.
  Pinned by `test_a_write_replaces_rather_than_merges`.
- `limit` and `dense_revision` are nullable and sit *nested*, where nulls
  survive. Even so, `Manifest` defaults both to `None`, so an absent key and an
  explicit null parse the same — do not add a field whose meaning depends on
  telling those apart.
- Never put a manifest field at the top level of the metadata map: a null there
  means "delete", and the two transports disagree about it.

### 3. `status` is the completeness signal; the count is only a cross-check

`"complete"` is written **only** after the final batch commits (`mark_complete`,
which also refuses while `count < expected_chunks`), so a killed process
provably leaves `"ingesting"` behind. `check()` then treats
`count < expected_chunks` as INCOMPLETE *even when status says complete* —
belt and braces for points deleted underneath a finished ingest.

Do not "optimize" the flip to happen before the last upsert, and do not infer
completeness from the count alone: an ingest that never ran at all and one that
died on its last batch are both `0 < expected`, but only `status` distinguishes
a *finished* run from one that merely reached its target.

### 4. `chunker.impl` closes the gap `config_hash` cannot

`config_hash` is computed from settings, so it answers "same config?" and
nothing else. The manifest adds the three things it structurally cannot cover:

| field | question it answers |
|---|---|
| `corpus_fingerprint` | is this the same corpus? |
| `dense_revision` | did the weights move under a floating HF tag? |
| `chunker.impl` | was the stored text built the same way? |

None of them belongs in `config_hash` — putting them there would change the
collection *name* and orphan valid collections (a re-download of byte-identical
data, or a comment-level chunker edit, would each cost a 51-minute re-ingest).
They fail loudly in `check()` instead, which keeps the name stable and the
error precise.

`dense_revision` is compared **only when both sides know it**. Offline, or with
a model loaded from a path outside the hub cache, it resolves to `None`
(`resolve_dense_revision` reads the HF cache with `local_files_only=True`, never
the network) — and an unknown label must not invalidate a good ingest. Two
*known and different* revisions do raise.

### 5. `existing_doc_ids()` proves SOME chunk, not all of them

> **Constrains `ingest.py`:** a document's chunks must be upserted **within a
> single `upsert()` call**, never split across batches. `existing_doc_ids()`
> reports a doc_id as present if *any* of its chunks landed, so a process killed
> part-way through a document leaves one that resume will skip — permanently
> dropping the rest of its chunks, with a point count that looks plausible.
> Deterministic IDs make a re-run safe; they do not make a half-written document
> visible.
>
> **CLOSED** by `ingest._BatchWriter`: it accumulates whole documents and
> flushes with `batch_size >= len(points)`, so a batch boundary is always a
> document boundary and `upsert` issues exactly one request. See `ingest.py`
> item 5.

### 6. A wrong sparse modifier is an ERROR here, not a warning

`_verify_compatible` raises on a missing sparse vector name (names are fixed at
creation, so every upsert carrying one would be rejected and no search over it
is possible) and on a **wrong modifier**. The modifier case is the reason it was
escalated from the warning it used to be: nothing breaks visibly, every query
is just scored wrong — bm25 without IDF degenerates to a TF dot product, splade
with IDF counts term rarity twice. Qdrant reports an explicit `"none"` today,
but `_modifier_of` normalizes an unset field to `Modifier.NONE` so an older
collection does not read as a false mismatch.

`upsert()` also refuses a point carrying an unknown sparse name, and warns once
per call when points are written *missing* a configured one — Qdrant accepts a
point with a named vector omitted, which silently drops that chunk out of that
sparse index and out of every hybrid search using it.

### 7. `sparse_models` is in `config_hash`, so `--with-splade` is a new collection

The one-collection design exists so the dense side is embedded once and the
search permutations are free. That holds **within** an ingest config: a
collection ingested with bm25+splade can be swept across dense / bm25 / splade
/ rrf / dbsf for nothing extra.

It does **not** span the splade flag. `sparse_models` feeds `ingest_config()`,
so flipping `--with-splade` changes `config_hash`, changes the collection name,
and re-embeds the dense side from scratch (~51 min). Decide splade before the
long ingest, not after.

### 8. `_ID_NAMESPACE` must never change

Point IDs are `uuid5(_ID_NAMESPACE, f"{doc_id}:{chunk_index}")`. Changing the
namespace re-derives every ID, so a re-ingest *inserts* instead of overwriting
and every existing point is orphaned — the collection silently doubles and
idempotency is gone.

---

## `ingest.py` — resume, progress, and what `--limit` costs you

### 1. `--limit` lands in the SAME collection as a full ingest, and then blocks it

`limit` is deliberately **not** in `config_hash` (it is not a setting), so a
`--limit 200` debug run fills the collection a full run wants:

```
--limit 200   -> 01_simple_rag_fiqa_baai--bge-m3_token512-64-thresh512_e7689a1b
no limit      -> the same name
```

The manifest records `limit`, so the full run does not silently top it up — it
raises, naming `limit`, `doc_count` and `expected_chunks`. That is the design
working. But the only way forward is a **human dropping the collection**, and
nothing does it automatically. Verified: `--limit 200` then a no-limit run
refuses.

So: a limited run is not a cheap preview of a full one. Either drop the
collection before the real ingest, or point the debug run somewhere else with
`--collection`.

**Do not "fix" this by folding `limit` into `config_hash`.** The hash is
computed from `Settings`, and `limit` is a per-invocation argument; putting it
there means the collection name stops being a function of the config, and every
limit value becomes a separate 51-minute collection.

### 2. A config change you expect to raise MISMATCH usually renames instead

Only fields **outside** `config_hash` can produce a mismatch under a stable
name — `corpus_fingerprint`, `dense_revision`, `chunker.impl`, `limit`,
`doc_count`, `expected_chunks`. Everything in `ingest_config()` (including
`concat_title`, the obvious staleness example) changes the collection *name*
first, so the run reports MISSING and ingests fresh alongside the old one.

To see the MISMATCH path on a name-affecting field you must pin the name, which
is what `--collection` is for — i.e. the real-world case of a collection that
predates the current config. Verified:

```
GENAI_CONCAT_TITLE=false ingest.py --limit 200 --collection <the old name>
  REFUSED: ... was ingested with a different config:
    concat_title: stored=True current=False
    config_hash: stored='e7689a1b' current='469a55b2'
```

Nothing was written and the 219 points were untouched. The cheap `check_config()`
pre-flight runs **before** the dense model loads, so this fails in ~2s rather
than after 2.3GB of weights — keep it there.

### 3. The progress bar must count SETTLED docs, not docs read

First version advanced the bar as each document was chunked. FiQA averages
~1.06 chunks/doc against a 256-chunk batch, so the bar ran ~241 documents ahead
of the embedder and showed:

```
embed+upsert: 100%|██████████| 200/200 [00:13<00:00, 14.96doc/s, chunks=0/219
```

100% complete, zero chunks written, and a rate and ETA computed over work that
had not happened. The bar now advances only when a batch **commits** (by that
batch's document count); resumed and empty documents settle immediately, since
there is nothing to wait for. That makes `docs/sec` and the ETA real:

```
embed+upsert:  12%|█▏  | 237/2000 [00:14<01:49, 16.06doc/s, chunks=256/2,120 empty=3]
```

### 4. Every run pays the survey pass, including a complete no-op

`check()` needs `expected_chunks`, which is a full chunking pass, which needs
the dense model's tokenizer, which means loading the model. So a re-run that
embeds nothing still costs ~10s at `--limit 200` and ~50s on the full corpus.

That is accepted on purpose. The number could be taken from the stored manifest
whenever the fingerprint, config and `chunker.impl` all match — it *is* a pure
function of those — but recomputing it is what catches a `transformers` upgrade
that re-tokenizes the same text under the same `tokenizer_id`, which no
manifest field covers. One honest path beats two paths and an argument.

A query-time caller must not pay this: use `store.check_config()`, which
asserts everything settings can prove and leaves the corpus fields unasserted.

### 5. One upsert call per batch, cut only on document boundaries

`store.upsert(points, batch_size=...)` re-splits internally, so it is called
with `batch_size >= len(points)` to force exactly one request. Combined with
flushing only after a whole document's chunks are queued, no document can
straddle two requests — which is the constraint `existing_doc_ids()` imposes
(store.py item 5). Pinned by
`tests/test_ingest.py::TestBatchWriter::test_a_document_is_never_split_across_upserts`.

### 6. Duplicate `doc_id` would make completeness unreachable

Point IDs derive from `doc_id`, so a repeated id overwrites the first copy's
chunks while `expected_chunks` counted both. The collection then sits
permanently below target and `mark_complete()` refuses — after the full
embedding cost. The survey raises `DuplicateDocIdError` instead, ~16s in. FiQA
has no duplicates; the guard is for the next corpus.

### 7. `httpx` logs one INFO line per request

At INFO, qdrant-client's transport prints a URL for every count, scroll and
upsert — thousands of lines interleaved with the progress bar. The CLI entry
point sets `logging.getLogger("httpx").setLevel(WARNING)`. Belongs in the entry
point, not the module: a library that reconfigures another library's logger is
a surprise in every other caller.

### Measured (M4 Pro, bge-m3/MPS, bm25 only, chunk_batch=256)

```
--limit 200    219 chunks,    0 empty docs,  12.2s embed  (16.4 docs/sec)
--limit 2000  2120 chunks,    3 empty docs,  90.2s embed  (19.5 docs/sec)
no-op re-run     0 chunks embedded,           9.8s total (model load + survey)
```

19.5 docs/sec matches `embedding.py`'s standalone 20.0, so chunking, the sparse
leg and the upsert add roughly nothing on top of the dense model — the full
corpus stays dense-bound at ~51 min. Resume verified by SIGINT at 237/2000 docs
(256 points, `status="ingesting"`), re-run resumed to exactly 2,120.

---

## `search.py` — configs, fusion, and the prefetch cap

`SearchConfig` makes a retrieval configuration data instead of a branch, so the
sweep enumerates rows rather than code. Everything below was measured against
Qdrant v1.20.2 on a 6-document throwaway collection whose dense and sparse
rankings are **exact reverses** of each other — the most adversarial input
fusion can get, and the reason these effects are visible at all.

### 1. Fused scores TIE, and the order of a tie is not stable across calls

RRF scores by rank only, so two anti-correlated branches produce pairs with
identical fused scores. Qdrant's weight is `1/(2 + rank)` with a **0-based**
rank (`1/2 + 1/7 = 0.6429` for a doc ranked first in one branch and last in the
other — verified against the numbers below, and *not* the textbook `k=60`).

Three identical calls, same collection, same config:

```
dense+bm25+rrf  ['doc-5','doc-0','doc-1','doc-4','doc-2','doc-3']  [0.6429, 0.6429, 0.5, 0.5, 0.45, 0.45]
dense+bm25+rrf  ['doc-5','doc-0','doc-1','doc-4','doc-3','doc-2']  <- same scores, doc-2/doc-3 swapped
dense+bm25+rrf  ['doc-5','doc-0','doc-1','doc-4','doc-3','doc-2']
```

The tie order is not a function of the fused score, and it is not repeatable.
Left alone it makes the whole pipeline non-reproducible: a tie straddling
position k moves recall@k and nDCG@k between two runs of the same sweep over
the same collection — indistinguishable from a real difference, and impossible
to bisect.

**CLOSED by `search._stable_order`.** Every `search()` result is re-sorted into
a **total** order before it is returned:

```
key = (-score, doc_id, chunk_index, id)
```

Same probe, after the fix — three calls per config, and the two sparse branches
(whose raw scores differ 13x, item 4) now agree because only ranks reach RRF:

```
dense+bm25+rrf    ['doc-0','doc-5','doc-1','doc-4','doc-2','doc-3']   x3, identical
dense+splade+rrf  ['doc-0','doc-5','doc-1','doc-4','doc-2','doc-3']   x3, identical
```

Three things about that key are load-bearing:

- **Total, not merely stable.** A stable sort over `-score` alone preserves the
  arrival order, which is precisely the nondeterminism being removed.
  `(doc_id, chunk_index)` identifies a chunk uniquely (`store.point_id` derives
  the id from exactly that pair) and the point `id` is appended so that even a
  payload-less hit — `SearchHit.from_scored_point` falls back to `""` / `-1` —
  cannot tie with anything. Pinned by
  `TestStableOrder::test_reversing_the_input_does_not_change_the_output`.
- **Nothing is lost.** The server's order inside a tie was arbitrary too; this
  one is merely arbitrary *and fixed*.
- **Applied to every config**, not just the fusions. Ties are rarer in a single
  branch but identical scores are possible there too, and a determinism
  guarantee with an exception in it is not one.

> **Still constrains `metrics.py`:** search now hands you a
> deterministic ranking, and aggregation must not throw that away. Max-pooling
> chunks into documents can produce *document* scores that tie, so sort the
> document ranking with a **stable** sort (Python's `sorted` on `-score` alone
> is fine — it then inherits the chunk order fixed here) or extend the key with
> `doc_id`. Re-sorting through anything order-dependent reintroduces the
> problem one layer up. The pytrec_eval tie-handling question is separate and
> still open: a deterministic ranking is not necessarily the ranking
> pytrec_eval would score.

> **Constrains any test over fused results:** pin the invariant, not Qdrant's
> RRF constants. `tests/test_search.py` asserts that repeated calls agree and
> that equal scores come back with `doc_id` ascending — the exact fused order
> would re-pin `1/(2 + rank)`, which is Qdrant's choice to change.

### 2. DBSF reorders on margins, and can demote both branches' best hit

Same two branches, same six candidates, same call shape:

```
dense            doc-0:1.0000  doc-1:0.9578  doc-2:0.8575  doc-3:0.7433  doc-4:0.6402  doc-5:0.5547
bm25             doc-5:1.3339  doc-4:1.1116  doc-3:0.8893  doc-2:0.6670  doc-1:0.4446  doc-0:0.2223
dense+bm25+rrf   doc-0 doc-5 | doc-1 doc-4 | doc-2 doc-3      (3 tied pairs, see item 1)
dense+bm25+dbsf  doc-1:1.0222  doc-2:1.0169  doc-5:0.9991  doc-3:0.9985  doc-4:0.9905  doc-0:0.9728
```

DBSF normalizes each branch to `(x - (mean - 3*std)) / (6*std)` and sums; doing
that arithmetic by hand reproduces the measured scores to ~0.01 and their
ordering (the adjacent doc-3/doc-5 pair sits inside that margin). The
consequence is the interesting part: **doc-0, rank 1 in the dense branch,
finishes last**, because one strong rank cannot outweigh a weak normalized
score in the other branch. RRF, which never sees a margin, puts it first.

So the two fusions are not variants of one knob, and which wins is a property
of how well calibrated the branches are on *your* corpus. Sweep both; do not
pick one from a blog post.

### 3. A hybrid prefetch left at `settings.dense_k/sparse_k` silently caps the result

Fusion can only rank what the prefetches retrieved. `store.hybrid_search`
defaults `dense_k`/`sparse_k` to settings, which have nothing to do with the
limit a caller asks for, so a wide post-fusion limit comes back short:

```
dense_k=2, sparse_k=2, limit=6
  prefetch=limit      (search.py)  -> 6 hits
  prefetch=settings   (defaults)   -> 4 hits      <- 2 documents, silently absent
```

`search()` therefore passes `dense_k=sparse_k=limit` on every hybrid call. It
also keeps the ablation honest: dense-only, sparse-only and both fusions then
see the same per-branch depth, so a difference in the table is the fusion rule
and not a difference in how much each config was allowed to look at. Pinned by
`test_hybrid_prefetch_is_not_capped_by_the_configured_k`.

### 4. Raw sparse scores are not comparable between bm25 and splade

Identical stored vectors, identical query, different modifier:

```
bm25    doc-5: 1.3339      (= 3 terms x 6.0 x IDF 0.0741, IDF applied server-side)
splade  doc-5: 18.0000     (= 3 terms x 6.0, weights taken as final)
```

A 13x scale difference from the modifier alone — an independent confirmation of
`embedding.py` item 2, visible without reading fastembed's flags. Two practical
consequences: a score threshold tuned on one sparse index is meaningless on the
other, and DBSF's normalization step is doing real work rather than ceremony
(RRF is scale-free by construction, which is why it is the safer default).

### 5. `limit` is a CHUNK count; the number everything downstream wants is a DOCUMENT count

`search()` takes a chunk-level `limit` with **no default**, and `chunk_limit(doc_k,
over_retrieval)` is the only thing that converts. Several chunks of one document
can occupy several top slots and then collapse into a single document in task
9's aggregation, so retrieving exactly k chunks can yield fewer than k
documents — which truncates the document ranking and under-reports recall@k and
nDCG@k with no symptom other than a slightly low number.

`settings.over_retrieval = 4` is the multiplier and the only place it lives
(hence no default on the argument: a caller who forgets it fails loudly instead
of quietly measuring a different depth). It is a query-time knob and is
**absent from `ingest_config()`** — in the hash, tuning it would invalidate a
51-minute ingest.

On FiQA this will rarely bite: ~95% of documents are a single chunk (measured,
`chunking.py`), so k chunks are usually k documents. "Rarely" is not "never",
and the over-fetch costs one wider query and zero embedding.

### 6. Config availability is a question for the COLLECTION, not for settings

Sparse vector names are fixed at creation, so `--with-splade` over a collection
ingested bm25-only can never work. `collection_sparse_names()` reads
`info.config.params.sparse_vectors` from the server and `available_configs()`
**raises** rather than silently returning 4 configs where 7 were asked for — a
4-row table under a 7-config heading is a wrong answer, not a smaller one.
Settings cannot answer this: `sparse_models` is editable after the fact.

The check proves the collection has the *index*, not that every chunk carries a
vector for it. `store.upsert` warns about the latter and `store.check` owns
completeness.

### 7. The query path, and why the cache is per encoder rather than per config

`QueryEncoders` has **no document method at all**, deliberately: encoding a
query through the document path raises nothing and just costs recall (bge's
empty-string query prompt, BM25's asymmetric TF weighting — `embedding.py`
items 1 and 4). The only way to reach a document encoder from here is to not
use this class.

Caching is keyed by query text, not by config, because a sweep is config-major:
648 FiQA test queries x 7 configs would otherwise be 4,536 encodings per
encoder for byte-identical vectors. Pinned by
`test_query_embeddings_are_encoded_once_per_query_across_configs`.

One cost to know about: `MultiSparseEncoder.encode_query` encodes *all* loaded
models in one call, so a bm25-only config on a bm25+splade encoder pays
SPLADE's query encoding too — ONNX on CPU, the slowest stage in this pipeline
(`embedding.py` item 6). Right trade for a sweep (the splade configs need it
anyway, and it is paid once per query instead of once per config), irrelevant
for one interactive query, and the reason a bm25-only run should simply not
load SPLADE rather than load it and skip it.

The cache is unbounded on purpose — it has to outlive the whole sweep to be
worth anything (~25MB of Python floats for 648 x 1024). `clear()` between
splits.

### 8. The config name is derived, not supplied

`SearchConfig.name` is filled in `__post_init__` (`dense+bm25+rrf`) and a
supplied name that disagrees is refused. It is the id every result file,
per-query record and table row is keyed by, so a name that misdescribes its
config is wrong in exactly the place nobody re-reads. `parse_config()` is a
lookup over the same canonical set rather than a parser, so `bm25+dense+rrf`
cannot become a second spelling of one measurement.

### 9. `_stable_order` fixes the ORDER of what came back, not WHICH candidates did

The honest boundary on item 1's determinism guarantee, found by running the same
full sweep twice over an unchanged collection and diffing the per-query files:

```
2,592 records, two runs, same collection
  every metric, exact float equality            IDENTICAL   (not just to 4dp)
  `retrieved` (top 100 documents)               IDENTICAL   byte for byte
  `depth` (full document-ranking length)        differs on 7 records, by +/-1
  all 7 are dense+bm25+rrf                      no other config ever differs
```

Mechanism, and it follows from item 1 rather than contradicting it. RRF scores
by **rank**, so fused scores tie densely. The prefetch asks for 400 chunks, and
at that cut Qdrant must choose among candidates whose fused scores are **equal**
— a choice it does not make repeatably. `_stable_order` then imposes a total
order on whatever arrived, which is why the top 100 are identical; what it
cannot do is recover a chunk the server never returned. So tail *membership*
past rank ~370 wobbles by one chunk, which pools into +/-1 documents.

Why it is harmless here, and the condition under which it would stop being:

- The divergence sits at rank ~380, and the deepest metric cutoff is 100. Every
  metric is exactly equal, so **no reported number is affected**.
- It is exclusively RRF because only RRF manufactures ties this densely. The
  dense and bm25 branches score on continuous values; DBSF showed no divergence
  either.
- **It would matter if a cutoff ever approached the prefetch depth.** At
  `--k 100` the ranking is ~3.9x deeper than the deepest cutoff (item 5, and
  `run.py`/`sweep.py` item 9) and the wobble is buried. A sweep whose metric
  cutoff sat near `chunk_limit` would expose it as a real run-to-run delta.

So: do not treat a `depth` difference between two runs as a regression, and do
not try to "fix" it inside `_stable_order` — the fix would have to be a
deterministic tie-break *server-side*, at the prefetch cut, which is Qdrant's
to make and not ours.

---

## `metrics.py` — chunk→doc pooling, and the conventions behind every number

The qrels judge DOCUMENTS and retrieval returns CHUNKS, so `aggregate()` has to
bridge them. Everything else here exists because a hand-rolled nDCG is only
trustworthy if the places it could disagree with `pytrec_eval` are written down
and then measured.

### 1. The hand-rolled nDCG agrees with the published BM25 number to 0.003

The only real validation available: BM25 on FiQA is the one value two official
sources state identically (BEIR / Thakur et al. 2021, and the reproducible
leaderboard in arXiv 2306.07471, which reports 0.236 for both `flat` and
`multifield`). Measured over the full 60,990-chunk collection, 648 test
queries, doc_k=100:

```
                  ours      published     delta
bm25              0.2393     0.236        +0.003
dense (bge-m3)    0.4087     0.366-0.408   inside the band, at the top
```

bge-m3's published FiQA figure is NOT a single number — sources give 0.366,
0.375, 0.408 depending on query prompt, max length and whether the sparse head
is counted — so it is a band, and landing inside it is the check. BM25 is the
anchor that actually constrains the metric code, and it matches.

> **Amended by item 11.** On re-checking the sources, the `0.408` top end could
> not be found in any primary table, and bge-m3's own paper reports no BEIR
> results at all. The verifiable range is **0.366-0.375**, which puts our 0.4087
> *above* published rather than inside the band. BM25's 0.236 re-confirmed.
> Read item 11 before quoting this row.

**Read this as: the metric is not the thing to suspect.** If a future config
lands wildly off, look at the retriever or the aggregation.

### 2. `sum` pooling is not a mild variant — it destroys the ranking

The max-pooling decision was argued from first principles (a judgment says "this
document contains an answer", which is a claim about its best passage). It is
also the biggest single effect measured in this project:

```
config            max      mean      sum
dense           0.4087    0.4066    0.1065      <- -0.30 nDCG@10
bm25            0.2393    0.2344    0.1071
dense+bm25+rrf  0.3898    0.3894    0.3861
dense+bm25+dbsf 0.3985    0.3940    0.2934
```

The length bias is real and it is enormous on the raw-score configs. Only ~5% of
FiQA documents split into multiple chunks, and `sum` promotes exactly those
hard, over the 95% that can only ever contribute one chunk's score. RRF survives
it (fused scores are rank-based and compressed into a narrow band, so summing
two of them cannot outrun a single top-ranked document by much); DBSF does not.

`mean` tracks `max` within ~0.005 everywhere, which is the honest result: on a
corpus that is 95% single-chunk, the two agree by construction on 95% of
documents. **Do not read that as "the choice doesn't matter"** — it will matter
on a corpus with longer documents, which is why all three stay pluggable.

Also note `recall@100` is nearly pool-invariant (dense: 0.7072 for both max and
sum). Pooling reorders a document set it does not change, so a deep recall
cutoff cannot see it. Only the ordered metrics can.

### 3. The 38 empty documents cost essentially nothing — stop blaming them

`chunking.py` item 4's recall ceiling is real but, on the test split, trivial.
`ceiling()` scores the best possible ranking through the same metric code:

```
split   queries capped   judgments lost   nDCG@10 ceiling
test          1 / 648            1         0.99983   (-0.00017)
dev           2 / 500            2         0.99910
train        34 / 5500          35         0.99862
```

The capped test query is 5206, which cannot retrieve document 117276. A gap of
0.59 to the leaderboard is not 0.0002 of dataset artifact.

### 4. What DOES cap the numbers: perfect retrieval does not score 1.0 on recall@k or precision@k

Much more useful than the ceiling above, and the thing to get wrong when reading
a results table. FiQA test queries have 2.63 relevant documents on average
(median 2, max 15), so most of these metrics are bounded well below 1.0 for
reasons that have nothing to do with the retriever:

```
                perfect retrieval   our best run
recall@1             0.57674           0.2055
recall@5             0.97216           0.3929
precision@5          0.47716           0.1799
precision@10         0.26049           0.1119
nDCG@10              1.00000           0.4087
```

A recall@1 of 0.577 is a *perfect* score — one document retrieved cannot cover
2.63 relevant ones. `precision@10` can never exceed 0.26 because `precision@k`
divides by k (trec_eval's convention) and almost no query has 10 relevant
documents. nDCG@10 is the metric that normalizes this away (IDCG comes from that
query's own judgments), which is most of why BEIR reports it and why it is the
primary number here. Print `ceiling(qrels, frozenset())` next to any table that
shows raw recall@k or precision@k.

### 5. FiQA qrels are BINARY, so the gain-formula question is unobservable here

Every judgment in all three splits is grade 1 (verified: `grades=[1]` for train,
dev and test). trec_eval uses LINEAR gain (`gain = rel`) and most ML ranking
libraries use exponential (`2^rel - 1`); `2^1 - 1 == 1`, so the two are
identical on this dataset. `_gain` implements the linear form to match the
reference implementation — it is up to ~0.025 nDCG on a graded collection, and
the next corpus may well be graded.

### 6. Two conventions that could explain a drift elsewhere, but are provably inert on FiQA

Both are counted on `EvalResult` rather than logged, so they can never be
invisible in a result file:

| convention | ours | pytrec_eval | FiQA test |
|---|---|---|---|
| query with no positively judged doc | skipped, excluded from the mean | scored 0.0 | **0 queries** |
| judged query with no ranking | scored as zeros | omitted from the run | **0 queries** |

So neither can account for the +0.003 on BM25. The remaining candidate is
tie-handling: ours is `(-score, doc_id)` ascending, pytrec_eval's is descending
score then *descending* docno. Ties are common only in RRF (which scores by
rank), so a fused config is where to look if one drifts further than a dense one.

### 7. `recall@100` silently becomes `recall@10` if the run is not deep enough

`MetricKs.max_k` is 100 by default, which means the run must supply **100
documents per query**, i.e. `search.chunk_limit(100, over_retrieval=4)` = 400
chunks. A sweep that retrieves `--k 10` and then asks for recall@100 gets a
number that is capped by its own retrieval depth and looks like poor recall.

`evaluate` warns per run (`queries_below_depth`, "UNDER-report"), and the
verified run above reported `below depth=0`. Do not silence that warning by
lowering the cutoffs — lower the cutoffs only if the depth is deliberate.

### 8. `aggregate` raises on a hit with no `doc_id`

`SearchHit.from_scored_point` falls back to `""` when the payload lacks one.
Such a hit matches no qrels entry, so it would occupy a rank slot and score as a
non-relevant document — reading as a retrieval-quality problem when it is
actually points written by something other than `store.ChunkPoint`.

Same reason `evaluate_query` raises on a duplicated doc_id: passing chunk-level
doc_ids straight in (skipping `aggregate`) double-counts gain and inflates
precision, with no symptom but a flattering number.

### 9. Pooling and averaging use `math.fsum`, not `sum`

Float addition is not associative. `search._stable_order` went to some trouble
to make the chunk ranking reproducible; summing a document's chunk scores in
arrival order would reintroduce last-bit differences one layer up, and a tie
straddling position k moves nDCG@k between two runs. `fsum` is exact and
therefore order-independent. Pinned by
`test_sum_pooling_is_order_independent_to_the_last_bit`.

### 10. Measured: fusion with BM25 made bge-m3 WORSE on FiQA

```
dense            0.4087     <- best
dense+bm25+dbsf  0.3985
dense+bm25+rrf   0.3898
bm25             0.2393
```

> **Constrains any write-up of these numbers:** hybrid is not automatically a win, and this
> is not a metric bug — BM25 is 0.17 nDCG behind the dense branch here, and both
> fusion rules give the weaker branch enough weight to cost more than it adds.
> The published 0.374 "dense-sparse hybrid" figure fused TAS-B (0.296) with
> SPLADE (0.351), two comparable branches. Report the number; do not assume the
> leaderboard's hybrid conclusion transfers.

### 11. The bge-m3 band's TOP END (0.408) is not re-sourceable; BM25's 0.236 is

Item 1 records bge-m3 on FiQA as a band, `0.366-0.408`. Re-checking the sources
rather than trusting the note: **the band is real but its top end is not, at
least not findably.**

```
claim            status on re-check                                  source
BM25   0.236     CONFIRMED, twice over                               arXiv 2306.07471, Tables 2 and 3
                 ("flat" 0.236 and "multifield" 0.236 - identical)
bge-m3 0.366     CONFIRMED, named table                              arXiv 2605.23618, Table II
bge-m3 0.375     CONFIRMED as a reported figure (MTEB-derived)        secondary tables
bge-m3 0.408     NOT CONFIRMED - no primary table found              (surfaced only as a claim)
```

The reason there is no single authoritative number: **the M3-Embedding paper
reports no BEIR table at all** (verified against arXiv 2402.03216 — it reports
MIRACL, MKQA, MLDR and NarrativeQA, and FiQA appears in none of them). So every
bge-m3 FiQA figure in circulation is third-party, measured under that party's
own max-length, query-instruction and pooling choices, which is exactly why they
spread by 0.04.

**Consequence for our number.** Our dense 0.4087 is not "inside the band at the
top" — it is **~0.034 above the highest figure that can be verified** (0.375).
That is the honest statement. It is not evidence of a bug (item 1's BM25 anchor
still holds to +0.003, and the metric code is what BM25 constrains), but do not
quote "inside the published band" as if it were settled.

### 12. Chunk + max-pool is NOT what puts us above published dense numbers

The obvious explanation for (11) — published dense FiQA numbers encode each
document **once, truncated** to the model's max length, while we cut documents
over 512 tokens into overlapping windows and max-pool, which hands the retriever
more surface area per document. Plausible, and **measured false.**

If chunking were the edge, queries whose relevant documents actually split would
benefit disproportionately. Partitioning the 648 test queries by that:

```
config            all     split-rel   single-rel    delta
dense           0.4087     0.3977       0.4113     -0.0136   <- WRONG SIGN
dense+bm25+dbsf 0.3985     0.4263       0.3919     +0.0343
dense+bm25+rrf  0.3898     0.4056       0.3860     +0.0195
bm25            0.2393     0.2727       0.2313     +0.0414
```

Dense does **worse** on the queries chunking was supposed to be helping. The
hypothesis is rejected for the config it was raised about. The positive deltas
are the lexical branch: a longer document gives BM25 more term matches, which is
a length bias, not a win.

The effect is small either way — only **152 of 1,706** test judgments (8.9% of
judged documents) sit on a document that splits at all, mean 1.107 chunks per
judged document, max 5. Do not reach for chunking to explain a dense-side
discrepancy on this corpus; there is not enough of it to explain anything.

### 13. `relevant_retrieved` is a tuple of doc IDs, not a count

A trap for anything that reads the per-query JSONL. `EvalResult` carries
`relevant_retrieved` (ids), `relevant_ranks` (ints) and `relevant_missed` (ids),
so the natural analysis line is silently always-false:

```python
r["relevant_retrieved"] == 0     # a list is never 0 -> "no failures found"
len(r["relevant_retrieved"]) == 0  # what was meant
```

The first spelling reports zero total failures on a run that has 87. Verified
consistent in both directions: `len(relevant_retrieved) == 0` holds exactly when
`len(relevant_missed) == num_relevant`, on all 2,592 records.

### 14. The dominant dense failure is RANKING, not retrieval — it is reranker-shaped

Splitting the queries that score `nDCG@10 == 0` by whether the ranking found a
relevant document anywhere in its ~390-document depth:

```
config            ndcg@10=0   found one deeper than rank 10   found nothing at all
dense                   208                             121                     87
bm25                    346                             177                    169
dense+bm25+rrf          210                             121                     89
dense+bm25+dbsf         210                             119                     91
```

So **58% of dense's complete failures at cutoff 10 are documents it did
retrieve and ranked 11th or worse** (the best such rank is exactly 11). Those are
recoverable by reordering alone, which is what a cross-encoder reranker does, and
they are invisible in `recall@100` (0.7072) because that cutoff already contains
them. Only 87/648 queries are genuinely unreachable at this depth.

Read against item 4's ceiling: nDCG@10 is bounded by 1.0 here, so this gap is
real headroom, not a dataset artifact.

### 15. The fusion tax, quantified per query — and independently named upstream

Item 10 records that fusion with BM25 made bge-m3 worse, and explains it by the
0.17 nDCG gap between branches. The per-query file shows the trade directly:

```
dense scores 0 on                208 queries
bm25  scores 0 on                346 queries
BOTH fail                        179
only dense fails (bm25 could save)   29    <- the upside fusion is buying
only bm25 fails (dense must carry)  167    <- the downside it is exposed to

dense+bm25+rrf    rescued 22   newly broken 24
dense+bm25+dbsf   rescued 37   newly broken 39
```

Both rules break slightly more queries than they rescue, and the upside pool
(29) is ~6x smaller than the risk pool (167). **The aggregate loss is this
per-query trade, not a scoring artifact** — which is the thing to be able to say
when someone asks whether the hybrid number is a bug.

Independent corroboration that this is a known regime and not our setup: arXiv
2610.30612, *"The Fusion Tax: A Diagnostic Analysis of When Hybrid Retrieval
Hurts"*, names the same mechanism — a strong dense branch fused via RRF with a
weak lexical one lands below dense alone, worst when the capability gap is
large. (Its own FiQA figures are not quoted here; the summary's BM25 number did
not agree with BEIR's 0.236 and was not independently checked. The mechanism is
the citation, not the table.)

### Verified run (M4 Pro, full collection, 648 FiQA test queries, doc_k=100)

```
collection 01_simple_rag_fiqa_baai--bge-m3_token512-64-thresh512_e7689a1b (60,990 pts)
dense            30.7s   47ms/query   <- query encoding, paid once, cached after
bm25              8.7s   13ms/query
dense+bm25+rrf    9.9s   15ms/query
dense+bm25+dbsf  10.2s   16ms/query
n=648  skipped=0  missing=0  ignored=0  below-depth=0
```

The dense config pays all 648 query encodings; every later config reads them
from `QueryEncoders`' cache, which is why it is 3x the others and they are not.

---

## `run.py` / `sweep.py` — the sweep, the result files, and what `--k` costs

One invocation runs every config. The entry point logs the collection name and
`config_hash` first, then runs the manifest state machine, then loads only the
encoders the chosen configs actually need.

### 1. The sweep reproduces `metrics.py`'s verified run exactly — it is the anchor

`run.py sweep --split test --k 100` over the full collection, against the
numbers `metrics.py` recorded independently:

```
config            sweep   metrics.py   delta
dense            0.4087     0.4087       0
bm25             0.2393     0.2393       0
dense+bm25+rrf   0.3898     0.3898       0
dense+bm25+dbsf  0.3985     0.3985       0
recall@100 (dense) 0.7072   0.7072       0
```

Identical to four decimal places on all nine metrics, and the `perfect
retrieval` row matches `metrics.py` item 4 (recall@1 0.5767, recall@5 0.9722,
precision@5 0.4772, precision@10 0.2605). So the sweep's
`aggregate` -> `evaluate` path is equivalent to whatever produced those
numbers, and a future drift is a change in this code rather than a difference
in how the two were driven. **Keep this as the regression check**: it is the
only end-to-end number in the project tied to a published figure.

Per-config wall clock also matches `search.py`'s measurement (28.1 / 7.9 / 9.4
/ 9.4s against 30.7 / 8.7 / 9.9 / 10.2s), including the shape: the dense config
pays every query encoding and the rest pay none.

### 2. A metric cutoff deeper than the retrieval depth is a LIE, not a low score

`MetricKs.max_k` is 100 by default and `--k` defaults to 10, so the two
disagree by design on every default sweep. recall@100 over a 10-document
ranking is recall@10 with a misleading label — it reads as poor deep recall,
and there is no other symptom (`metrics.py` item 7).

`metric_ks_for_depth(doc_k)` therefore CLAMPS every cutoff to `doc_k` and
returns a map of what it changed:

```
--k 10   ->  8 metrics, clamped={'recall@100': 10}   <- recall@100 is not reported
--k 100  ->  9 metrics, clamped={}
```

Three parts of that are load-bearing:

- **Clamped, not dropped.** A family that emptied out would take nDCG with it,
  and nDCG is the primary number *and* the sort key. At `--k 1` every cutoff
  becomes 1 and the table still has a sort column.
- **The sort key is derived** (`primary_metric(ks)`, the deepest nDCG cutoff),
  never the literal `"ndcg@10"`. A hardcoded key raises KeyError at `--k 5`,
  at the one moment the whole table is being assembled.
- **`clamped_metrics` is written into the result file**, not just logged. It is
  the only thing that stops a shallow column being read later as a deep one.

`--k 100` is what reproduces item 1. `--k 10` is the cheap default.

### 3. `--with-splade` refuses as MISSING, and `UnavailableConfigError` never fires

The intuitive failure for a splade sweep over a bm25-only collection is
`search.available_configs()` raising `UnavailableConfigError`. It does not
happen through this CLI, because `sparse_models` feeds `config_hash` and
therefore the collection NAME (`store.py` item 7):

```
sweep --with-splade  ->  01_..._56343f99   <- a DIFFERENT collection, absent
sweep                ->  01_..._e7689a1b
REFUSED: collection '01_..._56343f99' does not exist.
```

Measured at **0.82s**, with no model loaded and no 532MB SPLADE download —
because `check_searchable()` and `available_configs()` both run before
`_load_encoders()`. **Do not reorder those.** The refusal message names the
rename explicitly, since "collection does not exist" is otherwise a confusing
answer to "sweep with splade".

`available_configs()` is still called: it is the authority on what the
collection can serve, and it is the path that fires if a collection is ever
pinned with `--collection` against a mismatched flag.

### 4. `sweep` refuses an INCOMPLETE collection; `query` only warns

Deliberately asymmetric, and both directions are the conservative choice for
what they produce. A sweep emits a table of numbers, and numbers depressed by
missing chunks with nothing in the table saying so is the worst possible
output. Interactive querying produces hits a human reads, so a partial
collection is worth a warning and not a refusal.

Both use `store.check_config()`, never `check()`: the full check re-derives
`expected_chunks` from a real chunking pass, which needs the dense model's
tokenizer and costs ~50s on FiQA for a question a query-time caller never asked
(`ingest.py` item 4). The consequence shows up in the state line and must not
be read as a complete verification:

```
state : complete (60990/60990 chunks, corpus unverified)
                                      ^^^^^^^^^^^^^^^^^ config matches; corpus unasserted
```

### 5. `ingest --limit 200` refuses against a full collection — after ~19s, not instantly

`ingest.py` item 1 says a limited run lands in the same collection as a full
one and then blocks it. Which pre-flight catches it matters for the wait:
`check_config()` passes (every settings field genuinely matches — `limit` is
not a setting), so the refusal comes from the full `check()`, which runs
*after* the model load and the survey pass:

```
run.py ingest --limit 200          ->  REFUSED after ~19s
  doc_count: stored=57638 current=200
  expected_chunks: stored=60990 current=219
  limit: stored=None current=200
```

Nothing is written. There is no cheap pre-flight for this and there cannot be:
all three differing fields are measured from the corpus. A limited run needs
`--collection <throwaway>`, which is what that flag is for.

### 6. ST prints a progress bar PER QUERY when the root logger is at INFO

`sentence_transformers.encode_query` leaves `show_progress_bar` unset, and ST's
default is "show it if the logger is at INFO" — which every entry point here
sets. Measured: a 20-query sweep emitted **21** one-batch `Batches:` bars
interleaved with the sweep's own progress bars; a full test sweep would emit
648.

**Fixed** by passing `show_progress_bar=False` explicitly in
`DenseEncoder.encode_query`. One query has no progress to report, so there is
no case where the bar is wanted. Do not remove the argument — the bug comes
back silently through a logging level, not through this file.

### 7. The per-query JSONL is flushed per CONFIG, not per query

Per query is impossible without duplicating `metrics.evaluate`: a per-query
record carries that query's metrics, and `evaluate` has to iterate the whole
split's qrels before any of them exist (a judged query with no ranking must
score zeros, convention 8, which is only knowable at the end). So the unit is a
config, appended and flushed before the next one starts — a crash costs the
config in flight and nothing earlier. Verified by reading the file from a
second handle while the writer is still open.

Append mode, never truncate: two sweeps writing the same stem is a
same-second collision, and losing the first one's records to make room is
worse than a mixed file that every line labels by config.

### 8. The sweep holds RANKINGS, not hits

`metrics.evaluate_hits` wants `{query_id: [SearchHit]}`, and a `SearchHit`
carries its chunk text. At `--k 100` that is 648 queries x 400 chunks of up to
512 tokens — several hundred MB of strings whose only use is `doc_id`. Each
query's hits are pooled with `aggregate()` the moment they arrive and only the
document ranking survives, so peak memory is flat in the number of configs.

The ranking is NOT truncated to `ks.max_k` before `evaluate`: `QueryResult.depth`
is documented as the length handed in, and `queries_below_depth` compares
against it. Truncating first would make every query look exactly at depth.

### 9. `depth` in the per-query JSONL is the DOCUMENT-ranking length, not `--k`

Item 8 says the ranking is not truncated to `ks.max_k` before `evaluate`. The
consequence surprises anyone reading the file: at `--k 100`, `depth` is not 100.

```
doc_k requested                    100
chunk_limit retrieved              400        (k x over_retrieval)
depth handed to evaluate           min=368  median=388  max=399
queries with depth < 100             0
queries_below_depth in the file      0  (all four configs)
```

400 chunks pool into 368-399 **distinct documents** — the gap from 400 is the
~5% of documents contributing more than one chunk (`search.py` item 5, visible
here as a real number for the first time). So every query is measured ~3.9x
deeper than the deepest cutoff, `queries_below_depth=0` is earned rather than
lucky, and metrics at cutoff <=100 are unaffected.

**Do not "fix" this by asserting `depth == doc_k`** — that assertion fails on a
correct run, which is how it reads as a bug. The question `depth` answers is
"was the ranking long enough for the cutoff", and `queries_below_depth` is the
field that answers it.

### 10. Measured (M4 Pro, full collection, 648 FiQA test queries, 4 configs)

```
sweep --split test --k 100        55s total   (28.1 / 7.9 / 9.4 / 9.4s per config)
query cache                       648 distinct queries held
                                  648 dense + 648 sparse encoder calls
                                  (not 2,592 each - 4x saved, config-major + text key)
result files                      2,592 per-query records, 4 config rows
ingest --limit 200 (throwaway)    219 chunks, 19.0s total, 11.2s embed (17.9 docs/sec)
sweep over that 200-doc collection  10s, nDCG@10 ~0.008 - 200 of 57,638 docs indexed
query, interactive                148ms first query (cold), 34-39ms after
```

`--config bm25` loads no dense model and `--config dense` loads no sparse one
(verified: neither "Loading SentenceTransformer" nor "sparse encoders ready"
appears in the other's log). That is not a micro-optimization — SPLADE is
532MB and `MultiSparseEncoder.encode_query` encodes every LOADED model on every
call, so a loaded-but-unused SPLADE is paid per query on CPU, the slowest stage
in the pipeline (`search.py` item 7).

---

## `dataset.py` — what FiQA actually contains

### 1. EVERY FiQA title is empty, so `concat_title` is a bit-for-bit no-op here

Measured over the whole corpus, not sampled:

```
documents                        57,638
title == ''                      57,638   (100.0000%)
title == '' and text == ''           38   <- the unretrievable docs
content() differs on/off flag         0   (0.0000%)
```

Both halves matter. The first says the title leg of `Doc.content()` contributes
nothing on this corpus. The second is the stronger claim and had to be checked
separately, because the two code paths are **not** the same expression:

```python
if not concat_title:
    return self.text                              # NOT stripped
return (self.title + sep + self.text).strip()      # stripped
```

With an empty title those differ by a `.strip()`, so `concat_title=False` would
produce different text on any document with leading or trailing whitespace. Zero
FiQA documents have any, so the flag is genuinely inert — same bytes, same
chunks, same vectors.

Consequences:

- **`concat_title` is in `ingest_config()` and therefore in `config_hash`**, so
  flipping it renames the collection and costs a ~51-minute re-ingest to produce
  **byte-identical** stored text. On FiQA that is pure waste. (`ingest.py` item 2
  uses exactly this flag as its rename example, and now has a measured reason to.)
- **Do not conclude the flag is useless and delete it.** Most BEIR corpora
  (NFCorpus, SciFact, TREC-COVID, …) have real titles, where it is the difference
  between BEIR's own document construction and a deviation from it. The 100% here
  is a property of FiQA, not of the design.
- Any "did the title help?" ablation on FiQA is unanswerable by construction.
  There is no title to help. Measure it on a corpus that has them.

### 2. Split contamination is ruled out by measurement, not by assumption

`queries.parquet` holds **all 6,648 queries across all three splits** in one
file, so a split is only as clean as the filtering that produced it. The
pairwise query-id overlap is zero:

```
train: 5,500 queries  14,166 qrels  2.58 rel/query
dev  :   500 queries   1,238 qrels  2.48 rel/query
test :   648 queries   1,706 qrels  2.63 rel/query
overlap: train/dev=0  train/test=0  dev/test=0
```

This is the first thing to re-check if a number ever drifts upward
unexpectedly — an over-broad split filter is the cheapest way to accidentally
score a model on its own training queries. `dataset.py`'s `__main__` prints it.

### 3. Exactly ONE test-split judgment is on an empty document

Confirmed independently of `chunking.py` item 4, by asking the live collection
how many points each judged-relevant document has:

```
unique judged-relevant docs (test)   1,706
present in the collection            1,705
with NO points at all                    1   <- doc 117276, query 5206
```

Query 5206 has 6 relevant documents and loses one of them permanently; it still
scores 0.1303 on dense (it finds another). This is the whole of the
empty-document tax on the test split. `metrics.py` item 3 prices it at 0.00017
nDCG@10 — **stop reaching for it as an explanation for anything.**

### 4. Degenerate-but-legitimate short documents exist, and they are not a bug

21 documents carry 1-20 characters of content — real forum fragments, not
corruption:

```
43450  'Two points.'          73148  'The downsides:'
80953  'Source'               87010  'I wish I would have:'
92561  'Two possibilities:'   102243 "Yes, that's correct."
```

They embed and index fine (one chunk each) and are simply never relevant to
much. Do not add a minimum-length filter to "clean" these: they are part of the
corpus every published FiQA number was measured over, and dropping them makes
our numbers incomparable while changing `doc_count` and `expected_chunks` — i.e.
invalidating the manifest — for no measurable gain.

Length spread for context: mean 185.5 tokens, median 126, p95 505, max 3,832;
longest document is 16,990 characters (doc 418057).

---

## `results.py` / `ui.py` — the Streamlit results viewer

A read-only viewer over `data/results/*.json`. No Qdrant client, no encoder, no
`store.check()`: `run.py query` owns live search, and this page owns reading
what a sweep already measured. The split is deliberate and worth keeping — a
page that could reach the collection could also be the thing that touches a
51-minute ingest.

`results.py` is the interpretation (schema, ceiling arithmetic, diffing);
`ui.py` is layout only. Everything the viewer *claims* about a number is
therefore testable without a browser, and is tested in `tests/test_results.py`.

### 1. `results.py` must not import `sweep`, and the copied constant is the price

Importing `sweep` reaches `search` → `embedding` → sentence-transformers →
torch. Measured import cost:

```
import results    0.03s
import sweep      0.90s
```

0.9s on first page load is survivable; the real objection is that it makes
*reading a JSON file* fail whenever the ML stack cannot load. So
`results.SUPPORTED_SCHEMA_VERSIONS` restates `sweep.RESULT_SCHEMA_VERSION`
instead of importing it.

**Constrains anyone bumping the schema:** that copy is the one place this can
rot. `tests/test_results.py::test_schema_version_matches_sweep` asserts the two
agree — it is the whole reason the duplication is allowed. Do not "tidy" it into
an import of `sweep`.

### 2. An unknown `schema_version` is refused, not rendered

`load_run` raises `ResultSchemaError` on any version outside
`SUPPORTED_SCHEMA_VERSIONS`, and `discover_runs` reports the file as skipped
rather than dropping it. The version field exists so a reader has exactly one
thing to branch on (`sweep.py` RESULT_SCHEMA_VERSION); a viewer that renders a
v2 file under v1 assumptions produces a plausible table whose columns silently
mean something else. Same reasoning as `store.check()` failing loudly on a
config mismatch instead of searching a stale collection.

### 3. `streamlit run` binds 0.0.0.0 by default and advertises a public URL

Observed on first launch, before any config existed:

```
Network URL:  http://192.168.1.75:8601
External URL: http://103.85.10.59:8601     <- the machine's public address
```

Qdrant in this project is loopback-bound and unauthenticated on purpose. A
results page on the LAN would be the one listening socket nobody decided to
open. Fixed durably in **`.streamlit/config.toml`** (`server.address =
127.0.0.1`, `browser.gatherUsageStats = false`), not by remembering a flag.
Verified after the change:

```
Uvicorn server started on 127.0.0.1:8602
lsof: TCP 127.0.0.1:8602 (LISTEN)        # no 0.0.0.0 socket
curl /_stcore/health -> 200
```

**That file is read from the working directory**, so `streamlit run` must be
invoked from the project root — which is also what makes the flat sibling
imports (`from config import Settings`) resolve.

### 4. The per-query JSONL is cheap; the caching is about staleness

Measured over the full test-split run (3.3MB, 2,592 records):

```
discover_runs (3 runs)        0.003s
load_per_query (all configs)  0.03s   2,592 rows
load_per_query (one config)   0.02s     648 rows
```

So `@st.cache_data` is not there for speed. Streamlit re-executes the whole
script on every widget interaction and caches by argument, so the cache keys
include the file's `mtime` (and a directory signature for discovery) —
otherwise a sweep finishing while the page is open keeps serving the version
cached at first load with nothing on screen to say so.

**Do not "optimise" the loader.** Streaming it, indexing it, or converting it to
parquet buys nothing measurable and costs the crash-tolerance below.

### 5. A truncated final JSONL line is expected, a bad middle line is not

`sweep.per_query_writer` appends during the run precisely so a crash leaves
usable data, which means a crashed sweep's last line is half-written.
`load_per_query` tolerates exactly that one line and reports anything malformed
*before* the end as `bad_lines`. The distinction is the point: one is the
documented design working, the other is corruption.

### 6. Two display rules the viewer has to enforce, because the file cannot

Both re-litigate decisions already made in `metrics.py` and `sweep.py`, and both
are pinned by `tests/test_ui.py`:

- **The `perfect retrieval` row is always in the table, last.** FiQA test
  queries average 2.63 relevant documents, so `recall@1` caps at 0.58 and
  `precision@10` at 0.26 (`metrics.py` item 4). The `show as share of
  attainable` toggle divides through by that row — `dense` precision@10 of
  0.1119 is 43% of attainable, not 11% of anything.
- **`clamped_metrics` is a banner, not a footnote.** A `--k 10` sweep's
  "recall@100" column is recall@10 wearing the wrong label, and the result file
  is the only place that records it.

The viewer also surfaces the four convention counters
(`queries_without_relevant`, `queries_missing_from_run`, `rankings_ignored`,
`queries_below_depth`) whenever any is non-zero. `metrics.evaluate` carries them
on the result rather than logging them so they cannot be invisible in a result
file; a viewer that drops them puts them back out of sight.

### 7. Two runs are only diffable if they measured the same thing

`comparability_warnings` compares `dataset`, `split`, `config_hash`, `doc_k`,
`pooling` and `num_queries` and warns on any difference. `config_hash` covers
what was **ingested**; `doc_k` and `pooling` decide what was **measured**, and
neither is in the hash — so two files with the same hash and different `doc_k`
are not comparable rows (`sweep.run_metadata` says this; the UI is where it
would otherwise be ignored).

### 8. Testing it needs `AppTest`, and bare mode is not a substitute

`uv run python experiments/01_simple_rag/ui.py` executes in Streamlit's bare
mode: it catches import errors and bad API calls, but every widget returns its
default, so nothing past the first render is exercised. `tests/test_ui.py` uses
`streamlit.testing.v1.AppTest`, which runs the script with a real script-run
context and can set widget values and rerun.

Two things that cost time to find:

- `AppTest.from_file` resolves a **relative path against the calling file**, not
  the working directory. Pass an absolute path.
- The tests point the app at a tmp directory with `GENAI_DATA_DIR` (pydantic's
  `GENAI_` prefix over `Settings.data_dir`) rather than the real
  `data/results/`, so they neither depend on nor are slowed by whatever sweeps
  are on disk. One test deliberately does not override it.

`tests/test_ui.py` is skipped by `pytest.importorskip` when streamlit is absent,
so a plain `uv run pytest` in an ingest environment is unaffected.

### 9. `streamlit` is an optional extra, not a dependency

`[project.optional-dependencies] ui`. It pulls 16 packages including a web
server (starlette/uvicorn/websockets) and pandas; an ingest or sweep environment
has no use for any of them, and nothing in the retrieval path imports
`streamlit`. Launch with:

```
uv sync --extra dev --extra ui
uv run --extra ui streamlit run experiments/01_simple_rag/ui.py
```

### 10. `settings.results_dir` now exists, and both sides use it

`run.py` built the path inline as `settings.data_dir / "results"`. Two things
now have to agree on it, so it is a property on `Settings` — and
`GENAI_DATA_DIR` relocates the writer and the reader together.
