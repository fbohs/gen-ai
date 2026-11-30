# Handoff: experiment 01 — simple RAG over BEIR FiQA

Temporary planning doc. Gitignored. Delete once experiment 01 runs end to end.

Findings that must survive that deletion go in **`GOTCHAS.md`** at the project
root — verified, non-obvious facts about built modules, and the constraints they
place on modules not written yet. Nothing load-bearing belongs only in here.

Each task below is a **self-contained prompt** meant to be pasted into a fresh
agent window. They assume no shared chat context. Run them in order — each
states its prerequisites.

---

## Locked decisions (do not re-litigate inside a task)

| Decision | Value |
|---|---|
| Dataset | BEIR **FiQA** (`BeIR/fiqa` + `BeIR/fiqa-qrels`). Not FinQA — different dataset |
| Structure | Everything lives in `experiments/01_simple_rag/`. `src/genai/` is dissolved |
| Reuse across experiments | None. Experiments are allowed to diverge by copy |
| Generation | **No LLM.** Experiment 01 terminates at retrieval + metrics. Reranker is experiment 02, LLM/agentic is experiment 03 |
| Collection naming | Per-config, `/` → `--`, full length, plus 8-char config hash suffix |
| Sparse vectors | **One** collection holding multiple named sparse vectors (`bm25`, `splade`), selected at query time. Never one collection per sparse model |
| Staleness detection | 3 layers: collection name + stored manifest + `status`/count |
| Config mismatch | **Fail loudly.** Never silently re-embed |
| Incomplete ingest | **Detect and resume**, never restart |
| Chunking | Token-based, using the embedding model's own tokenizer. Only chunk docs over the token threshold |
| Semantic chunking | **Out of scope** for experiment 01 |
| Document text | BEIR convention: `(title + " " + text).strip()` |
| Chunk → doc scoring | Max-pooling, pluggable |
| Search configs | Sweep all permutations in one invocation |
| SPLADE | **Opt-in** via flag. BM25 only by default |
| Corpus size | Full corpus by default; `--limit` exists for debugging only |
| Metrics | In experiment 01: nDCG@10, recall@k, MRR, precision@k |
| Interactive mode | Supported |
| Results | `data/results/` — JSON per run + JSONL per-query |
| New dependency | `pyarrow` (approved); `streamlit` (approved, as the `ui` optional extra). Nothing else without asking the user |
| git init | Not now |

### Final file layout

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
data/raw/fiqa/      # downloaded parquet + tsv
data/results/       # run JSON + per-query JSONL
.streamlit/         # loopback binding for the viewer
```

Modules import each other as **top-level siblings** (`from config import Settings`),
and are run as scripts: `uv run python experiments/01_simple_rag/run.py`. This is
deliberate — `01_simple_rag` starts with a digit so it can never be a Python
package name, and `python -m experiments.01_simple_rag.run` is impossible.

### Task order

| # | Task | Needs | Status |
|---|---|---|---|
| 1 | Restructure + `pyarrow` | — | done |
| 2 | `config.py` | 1 | done |
| 3 | `dataset.py` | 1, 2 | done |
| 4 | `chunking.py` | 2 | done |
| 5 | `embedding.py` | 2 | done |
| 6 | `store.py` | 2 | done |
| 7 | `ingest.py` | 2–6 | done |
| 8 | `search.py` | 5, 6 | done |
| 9 | `metrics.py` | 3 | done |
| 10 | `sweep.py` + `run.py` | all | done |
| 11 | First full run + verification | all | **next** |

> **Tasks 1–10 are done**, each verified against live Qdrant and ruff/mypy
> clean. 369 tests pass (`uv run pytest`).
>
> **Everything they learned is in `GOTCHAS.md`, one section per module — not
> here.** This doc gets deleted; that file does not. Task 11 touches every
> module, so read all of it, but these four sections change what task 11 should
> actually DO rather than merely how to read it:
>
> - `chunking.py` — the lossy token→text round trip, and 38 FiQA docs that are
>   empty yet judged in the qrels (a recall ceiling, not a retrieval bug).
> - `ingest.py` — `--limit` lands in the same collection as a full ingest and
>   then blocks it.
> - `metrics.py` — what perfect retrieval actually scores on FiQA. `recall@1`
>   cannot exceed 0.58 and `precision@10` cannot exceed 0.26, so neither is a
>   number to read against 1.0.
> - `run.py` / `sweep.py` — `--k` defaults to 10 and clamps every deeper metric
>   cutoff to it. **Task 11 must pass `--k 100`** or it gets no recall@100.
>
> Read "TASK 10 IS DONE" (after the task 10 prompt) before starting 11: the
> full-corpus collection already exists, which changes step 1.

---

## SHARED CONTEXT (embedded in every prompt below)

```
PROJECT: /Users/madhusudansinghrathore/Desktop/work/personal-work/ai-ml/gen-ai
Python 3.14.5, uv-managed. Venv at .venv. Not a git repo (intentional, for now).
Platform: macOS, Apple M4 Pro, 48GB RAM, 14 cores. MPS available; no CUDA.

COMMANDS
  uv run python <script>        uv run pytest
  uv run ruff check experiments/ tests/
  uv run ruff format experiments/ tests/
  uv run mypy experiments/01_simple_rag/ tests/

DEPENDENCIES (installed; do NOT add others without asking the user)
  qdrant-client 1.20.0, sentence-transformers 6.3.0, fastembed 0.9.1,
  pydantic 2.14.4, pydantic-settings 2.16.3, pyarrow, huggingface-hub 1.33.0,
  tqdm (transitive — fine to use), torch 2.15.0
  dev: pytest 9.2.0, ruff 0.17.6, mypy 2.4.1

QDRANT (already running)
  docker compose up -d   # qdrant/qdrant:v1.20.2
  REST 127.0.0.1:6333 (dashboard at /dashboard), gRPC 127.0.0.1:6334
  No auth. Loopback-bound only. Named volume: genai-qdrant-storage
  COLLECTIONS, as of 2026-11-30:
    01_simple_rag_fiqa_baai--bge-m3_token512-64-thresh512_e7689a1b
      60,990 points, status=complete. The full FiQA ingest. ~51 min to rebuild.
      Do not drop it without asking the user.
  Treat any other collection as the user's: never drop, overwrite or recreate
  one this task did not create, and ask before touching it.

CODE STANDARDS
  ruff line-length 100, select E,F,I,N,UP,B,SIM,RUF,ASYNC,S
  mypy strict, python_version 3.14 — must pass clean
  Comments: terse, explain WHY/intent. No verbose restatement of the code.
  Correctness first. Consider failure modes, partial failure, idempotency.
  Prefer boring, proven solutions.

GOTCHAS.md (project root)
  Verified, non-obvious facts about modules already built, each one a bug if
  ignored. READ the section for every module your task touches or depends on,
  before writing code. Append what you learn, in that file's format - it is the
  durable record and outlives this planning doc.

HARD RULES
  - Never delete/overwrite files, collections, or volumes without listing exact
    targets and getting explicit confirmation. "Not referenced" != "safe".
  - Never add a dependency without asking.
  - Never start background/scheduled jobs.
  - Report failures honestly with real output. Do not claim success unverified.
```

---

# TASK 1 — Restructure into `experiments/01_simple_rag/` + add pyarrow

````
<PASTE SHARED CONTEXT HERE>

GOAL
Collapse the `src/genai/` shared-package layout into a single self-contained
experiment directory, and add pyarrow.

CURRENT STATE
  src/genai/config.py                 (written, verified, ruff+mypy clean)
  src/genai/retrieve/qdrant_store.py  (written, verified against live Qdrant)
  src/genai/embed/encoder.py          (written, verified)
  src/genai/{ingest,eval,obs}/__init__.py   (empty placeholders)
  experiments/01_simple_rag/          (exists, empty)
  pyproject.toml declares an installable package `genai` via hatchling,
  with [tool.hatch.build.targets.wheel] packages = ["src/genai"]

THE USER HAS EXPLICITLY AUTHORIZED THIS MOVE. Still list exact paths before
removing anything, and confirm the empty-directory cleanup.

DO
1. Move, preserving content (adapt only imports):
     src/genai/config.py                -> experiments/01_simple_rag/config.py
     src/genai/embed/encoder.py         -> experiments/01_simple_rag/embedding.py
     src/genai/retrieve/qdrant_store.py -> experiments/01_simple_rag/store.py
2. Rewrite cross-imports as flat siblings: `from config import Settings`,
   NOT `from genai.config import Settings`.
3. `PROJECT_ROOT` in config.py currently resolves via
   `Path(__file__).resolve().parents[2]`. From the new location that is WRONG —
   recompute it so it still points at the repo root, and verify by printing it.
4. Remove the now-empty `src/` tree. List every path first, confirm, then remove.
5. pyproject.toml:
   - add `pyarrow` to [project.dependencies]
   - the project is no longer an installable package. Set `[tool.uv] package = false`
     and remove the hatchling build-system + [tool.hatch...] wheel config.
   - add `experiments/01_simple_rag` to [tool.mypy] mypy_path
   - keep ruff/mypy/pytest config otherwise unchanged
6. `uv sync --extra dev`. Confirm the stale editable `genai` install is gone
   (`uv pip list | grep genai` should return nothing).
7. Add `HANDOFF.md` to .gitignore.

ACCEPTANCE
  - `uv run python experiments/01_simple_rag/config.py` — add a temporary
    __main__ print of PROJECT_ROOT, confirm it equals the repo root, remove it
  - `uv run python -c "import sys; sys.path.insert(0,'experiments/01_simple_rag'); import config, embedding, store; print('ok')"`
  - uv run ruff check experiments/  -> clean
  - uv run mypy experiments/01_simple_rag/  -> clean
  - `src/` no longer exists; nothing imports `genai.*` anywhere

DO NOT
  - Rewrite the logic inside the three moved files. This task is a move plus
    import/path fixes only. Behavioral changes happen in tasks 2, 5, 6.
  - Touch any Qdrant collection this task did not create.
````

---

# TASK 2 — `config.py`: collection naming + config hash

````
<PASTE SHARED CONTEXT HERE>

PREREQ: Task 1 done. experiments/01_simple_rag/config.py exists, imports flat.

GOAL
Extend config.py with deterministic per-configuration collection naming and an
ingest-config fingerprint. Keep the existing pydantic-settings `Settings`,
`KNOWN_DENSE_DIMS`, and the existing validators — the user wants them kept as-is
for now.

BACKGROUND: WHY A HASH AND A NAME
The collection name encodes config identity so configs never overwrite each
other and are browsable in the dashboard. But a name cannot capture everything
(title concatenation, chunk threshold, normalization, model revision, corpus
content). The hash does. Both are needed: the name for humans, the hash for
correctness.

DO
1. Add a `sanitize_name(s: str) -> str`:
     - lowercase
     - "/" -> "--"   (REQUIRED: collection names sit in REST URL paths, so a
       raw "/" breaks routing — this is the whole reason the rule exists)
     - any char outside [a-z0-9._-] -> "-"
     - collapse runs of "-", strip leading/trailing "-"
     - NO truncation (the user wants full-length names)
2. Add settings fields for experiment identity and ingest params:
     experiment: str = "01_simple_rag"
     dataset: str = "fiqa"
     chunk_threshold_tokens: int = 512   # only chunk docs longer than this
     concat_title: bool = True
     title_separator: str = " "
     sparse_models: list[str] = ["Qdrant/bm25"]   # splade appended when opted in
   Keep existing chunk_size=512 / chunk_overlap=64.
3. Add `chunker_id` property producing e.g. `token512-64-thresh512`.
4. Add `ingest_config()` -> dict containing EVERY field that affects stored
   vectors: dataset, dense_model, dense_dim, distance, normalization, sparse
   model list, chunk strategy/size/overlap/threshold, concat_title,
   title_separator, tokenizer id. Deliberately EXCLUDE query-time-only settings
   (dense_k, sparse_k, final_k, fusion, use_reranker) — changing those must NOT
   invalidate an ingest.
5. Add `config_hash` property: sha256 over `json.dumps(ingest_config(),
   sort_keys=True, separators=(",",":"))`, first 8 hex chars.
6. Add `collection_name` property:
     f"{experiment}_{dataset}_{sanitize(dense_model)}_{chunker_id}_{config_hash}"
   For the defaults this yields roughly:
     01_simple_rag_fiqa_baai--bge-m3_token512-64-thresh512_<hash8>
7. Add a validator rejecting a collection name longer than 255 chars or
   containing anything outside [a-z0-9._-].

ACCEPTANCE
  - Write tests in tests/test_config.py:
      * sanitize_name("BAAI/bge-m3") == "baai--bge-m3"
      * sanitize_name("snowflake/snowflake-arctic-embed-m-long") ==
        "snowflake--snowflake-arctic-embed-m-long"
      * config_hash is STABLE across two Settings() instances
      * changing chunk_size changes the hash
      * changing dense_k does NOT change the hash   <- critical
      * collection_name contains no "/"
  - uv run pytest tests/test_config.py -v  -> all pass
  - uv run ruff check experiments/ && uv run mypy experiments/01_simple_rag/

DO NOT
  - Remove KNOWN_DENSE_DIMS or the existing chunking/funnel validators.
  - Truncate names.
````

---

# TASK 3 — `dataset.py`: FiQA loader

````
<PASTE SHARED CONTEXT HERE>

PREREQ: Tasks 1-2 done. pyarrow installed.

GOAL
Download and load BEIR FiQA. No `datasets` library — use huggingface_hub +
pyarrow + stdlib csv.

VERIFIED FACTS ABOUT THE SOURCE (checked 2026-11-27)
  repo BeIR/fiqa          corpus/corpus-00000-of-00001.parquet   27,700,817 bytes
                          queries/queries-00000-of-00001.parquet    321,680 bytes
  repo BeIR/fiqa-qrels    train.tsv 209,842 | dev.tsv 18,327 | test.tsv 25,256
  corpus columns : _id, title, text
  queries columns: _id, text
  qrels TSV      : query-id <TAB> corpus-id <TAB> score   (has a header row)

DO
1. `download_fiqa(dest: Path) -> FiqaPaths` using
   `huggingface_hub.hf_hub_download(repo_id=..., repo_type="dataset", filename=...)`
   into data/raw/fiqa/. Idempotent — hf_hub_download caches, so a second call
   must not re-download.
2. `load_corpus(path, limit: int | None = None) -> Iterator[Doc]` streaming
   pyarrow record batches (do NOT read 27MB into one Python list; stream so the
   caller can show a progress bar and so memory stays flat).
   Doc = frozen dataclass(doc_id: str, title: str, text: str).
3. `Doc.content(concat_title: bool, sep: str) -> str` implementing the BEIR
   convention `(title + sep + text).strip()`. This MUST match BEIR or the
   resulting nDCG is not comparable to published numbers.
4. `load_queries(path) -> dict[str, str]`.
   IMPORTANT GOTCHA: queries.parquet contains train+dev+test queries ALL IN ONE
   FILE. Callers must filter by the query-ids in their chosen qrels split.
   Document this in the docstring.
5. `load_qrels(path) -> dict[str, dict[str, int]]` mapping
   query_id -> {corpus_id: score}, via stdlib csv with delimiter="\t".
   Skip the header. Load all three splits; keep them separate. The user wants
   all splits kept — filtering happens at the call site.
6. `corpus_fingerprint(path) -> str`: sha256 of the parquet file bytes, for the
   manifest in task 6. Stream it in chunks; do not slurp the file.

VERIFICATION STEP THE USER EXPLICITLY ASKED FOR
  Report what fraction of FiQA corpus titles are empty. The expectation is that
  most/all are empty (it is a forum corpus), which would make title
  concatenation a near no-op for this dataset. Print: total docs, count with
  non-empty title, a couple of examples. State the real measured number.

ACCEPTANCE
  - A __main__ block that downloads, then prints: corpus doc count, empty-title
    fraction, query counts per split, qrel counts per split, avg/median/p95/max
    document token length. Paste the real output in your final report.
  - tests/test_dataset.py with a tiny inline fixture (3 docs, 2 queries,
    2 qrels) covering content() concatenation and qrels parsing. No network.
  - ruff + mypy clean

DO NOT
  - Add the `datasets` dependency.
  - Mix query splits.
````

---

# TASK 4 — `chunking.py`: token-based chunking

````
<PASTE SHARED CONTEXT HERE>

PREREQ: Task 2 done.

GOAL
Token-based chunking with a threshold, measured in the EMBEDDING MODEL'S OWN
tokenizer.

WHY TOKENS, NOT WORDS (this was explicitly discussed — do not "simplify" it)
A model truncates input past max_seq_length SILENTLY — no error, the tail is
just dropped. So chunk length must be counted in the unit the limit uses:
tokens. The word->token ratio swings ~1.2x-2.5x with content, and financial
text is the bad case ("$1,234.56", "EBITDA", tickers, URLs each become several
tokens while counting as one word). Counting with the model's own tokenizer is
the only count that reflects what the model will actually process.
Note 512 is NOT the model limit (bge-m3 allows 8192) — it is a deliberate
retrieval-granularity choice.

DO
1. `Chunk` frozen dataclass: doc_id, chunk_index, text, token_count.
2. A `Chunker` Protocol: `chunk(doc_id: str, text: str) -> list[Chunk]`.
   Pluggable because chunking strategy is a thing to ablate later.
3. `TokenChunker` implementing it:
     - takes the tokenizer FROM the loaded embedding model
       (`SentenceTransformer.tokenizer`), not a hardcoded or generic one
     - if token_count <= chunk_threshold_tokens: return ONE chunk, unmodified
       text, chunk_index 0. Most FiQA docs are ~180-200 words and will hit this
       path, so it must be exact, cheap, and lossless.
     - else: sliding window of chunk_size with chunk_overlap, decoded back to
       text. Guard against the window failing to advance
       (overlap >= size is already rejected in config, but assert it here too —
       an infinite loop over a 57k corpus is an ugly way to find out).
     - never emit empty or whitespace-only chunks
4. Decode/encode round-trip: special tokens must not leak into chunk text
   (`add_special_tokens=False` when encoding, `skip_special_tokens=True` when
   decoding). Verify on a real doc.
5. `estimate_chunk_count(docs, chunker)` for the manifest's expected_chunks —
   it must use the identical code path as real chunking, or resume logic will
   compare against a wrong target.

ACCEPTANCE
  - tests/test_chunking.py (use a small real tokenizer, e.g. bge-small, so the
    test stays fast):
      * short doc -> exactly 1 chunk, text identical to input
      * long doc -> >1 chunk, every chunk token_count <= chunk_size
      * consecutive chunks overlap by ~chunk_overlap tokens
      * no chunk is empty; no special tokens in any chunk text
      * chunk_index is 0-based and contiguous
      * deterministic: same input twice -> identical output
  - ruff + mypy clean

DO NOT
  - Chunk by characters or words.
  - Use a tokenizer other than the embedding model's.
````

## TASK 4 IS DONE

`chunking.py` + `tests/test_chunking.py` exist, are verified on the full corpus,
and are ruff/mypy clean.

**What it found is written up in `GOTCHAS.md` (project root, section
`chunking.py`), not here** — this doc gets deleted, those findings must not.
Four of them constrain later tasks: the token->text round trip being lossy and
able to come back *longer*, the `##` marker WordPiece leaks into chunk text,
split chunks storing rebuilt text rather than a substring of the original, and
38 FiQA docs that are empty yet judged in the qrels.

Read that section before starting tasks 5, 6, 7, 9 or 11.
---

# TASK 5 — `embedding.py`: dense + sparse encoders

````
<PASTE SHARED CONTEXT HERE>

PREREQ: Tasks 1-2 done. experiments/01_simple_rag/embedding.py exists (moved
from the old encoder.py) and already contains working, verified DenseEncoder
and SparseEncoder. chunking.py is done and already consumes
`dense.model.tokenizer`.

READ FIRST: GOTCHAS.md, section `chunking.py`. Item 5 below (expose `tokenizer`)
is what the chunker builds its token boundaries from; that section says why it
must be the embedding model's own tokenizer and nothing else.

GOAL
Extend to multiple named sparse models (bm25 + optional splade) emitting vectors
keyed by name, ready for a multi-sparse collection.

WHAT ALREADY WORKS — DO NOT REGRESS IT
  - DenseEncoder uses ST's encode_query/encode_document so the model's own
    prompts apply, with FALLBACK_PROMPTS for models shipping empty prompts.
    THERE IS A SUBTLE BUG ALREADY FIXED HERE: bge models ship
    prompts={'query':'','document':''} — keys present, values EMPTY. A
    truthiness check on the dict passes while the prefix is actually missing,
    silently costing recall. The fix checks per-key BY VALUE. Keep it.
    Verified: prefixed-vs-unprefixed query cosine 0.972181 (prompt applied);
    document path 1.000000 (bge passages correctly take no prefix).
  - bge-m3 is deliberately ABSENT from FALLBACK_PROMPTS: it is trained WITHOUT
    instructions, so adding one makes it worse.
  - normalize_embeddings=True on both paths (verified L2 norm 1.000000).
  - SparseEncoder.encode_query uses query_embed(), NOT embed(). BM25 is
    asymmetric: documents carry TF-weighted values, queries carry term indices
    only. Verified: doc [1.9894, 1.6697, 1.6697] vs query [1.0, 1.0, 1.0].
    Using embed() for queries applies document TF weighting and skews ranking.

DO
1. Refactor SparseEncoder into a `MultiSparseEncoder` holding
   {vector_name: SparseTextEmbedding}:
     "bm25"   -> "Qdrant/bm25"                   (always on)
     "splade" -> "prithivida/Splade_PP_en_v1"    (OPT-IN only)
   Methods return dict[str, SparseVector] keyed by vector name.
2. SPLADE is opt-in because it is 532MB and runs on ONNX **CPU** in fastembed
   (no MPS), so it is far slower than BM25 (a Rust stemmer, effectively
   instant). Default must be BM25-only. Log the model list at startup.
3. IMPORTANT AND EASY TO GET WRONG — verify before coding:
   BM25 needs Qdrant's IDF modifier because fastembed emits raw term
   frequencies and IDF is computed server-side. SPLADE emits LEARNED FINAL term
   weights, so applying IDF on top would double-weight and degrade ranking.
   So the two named sparse vectors need DIFFERENT modifiers. Confirm against
   Qdrant docs / fastembed behaviour, then record the finding in a comment.
   Task 6 consumes this.
4. Keep the dim guard that checks the loaded model's real dim against
   settings.dense_dim before any vector is written. Note
   get_sentence_embedding_dimension is deprecated in ST 6.x in favour of
   get_embedding_dimension; the existing code already handles both.
5. Expose `tokenizer` from DenseEncoder so TokenChunker (task 4) uses the same
   tokenizer that will embed the text.
6. Batch encoding must accept a progress callback or return a generator, so
   ingest can drive a tqdm bar over ~57k docs.

ACCEPTANCE
  - tests/test_embedding.py using bge-small (130MB, fast) not bge-m3:
      * query vs document embeddings differ for a prompted model (cosine < 0.999)
      * L2 norms == 1.0
      * sparse doc vs query asymmetry holds
      * multi-sparse returns exactly the configured names
      * dim guard raises on a lying dense_dim
  - Report measured dense throughput (docs/sec) for bge-m3 on MPS, and for
    SPLADE on CPU if you enable it, so task 11 can predict the full-run time.
  - ruff + mypy clean

NOTE: bge-m3 is ALREADY fully cached (~2.1GB safetensors in
~/.cache/huggingface, dated 2026-11-25). No large download needed for it.
````

---

# TASK 6 — `store.py`: multi-sparse collection + manifest

````
<PASTE SHARED CONTEXT HERE>

PREREQ: Tasks 1-2, 5 done. experiments/01_simple_rag/store.py exists (moved
from qdrant_store.py) and is already verified against live Qdrant.

READ FIRST: GOTCHAS.md, section `chunking.py`, items 3 and 5. The manifest is
what has to carry those facts, and item 3 names a gap this task has to close or
consciously accept.

GOAL
(a) multiple named sparse vectors in ONE collection, (b) a manifest enabling
genuine staleness and completeness detection.

WHAT ALREADY WORKS — VERIFIED AGAINST LIVE QDRANT, DO NOT REGRESS
  - create/verify/upsert/dense_search/sparse_search/hybrid_search(rrf|dbsf),
    filtered search, delete_doc, deterministic UUID5 point IDs (idempotent
    re-upsert: 4 points -> re-upsert -> still 4), CollectionMismatchError on a
    dim mismatch.
  - Server-side config confirmed: dense 1024/Cosine, sparse {modifier: "idf"},
    payload indexes doc_id(keyword) + chunk_index(integer).
  - `_ID_NAMESPACE` must NEVER change — it would orphan every existing point.

DO
1. Replace the single hardcoded SPARSE name with the configured name->model map
   from task 5. `sparse_vectors_config` gets one entry per name, each with the
   modifier task 5 determined (IDF for bm25; for SPLADE, whatever task 5
   verified — do not blindly copy IDF).
   Rationale for one collection rather than one per sparse model: the dense
   side gets embedded ONCE and the search permutations in task 10 become nearly
   free. This was an explicit user decision.
2. Collection name comes from `settings.collection_name` (task 2). Refactor so
   the name is passed/derived explicitly rather than read from a generic
   `collection` field — the user approved this refactor.
3. MANIFEST. Content:
     schema_version, experiment, dataset, corpus_fingerprint, doc_count,
     expected_chunks, dense_model, dense_revision, dense_dim, distance,
     normalized, sparse_models{name: model_id}, chunker{strategy,size,overlap,
     threshold,tokenizer_id}, concat_title, title_separator, config_hash,
     status ("ingesting"|"complete"), created_at, updated_at
   NOTE on `chunker` and `config_hash`: both describe SETTINGS, not the
   chunker's implementation. GOTCHAS.md item 3 records a pending change (slicing
   the original text by character offsets instead of decoding tokens back) that
   would alter every stored chunk's text while leaving `config_hash` identical —
   two incompatible ingests, indistinguishable. Either add a chunker
   implementation marker to this dict, or state in the task report that you
   accepted the gap. Do not leave it undecided.
   `expected_chunks` must come from chunking.estimate_chunk_count — see item 5
   there, and note it is NOT the document count (GOTCHAS.md item 4).
4. MANIFEST STORAGE — RESOLVE THIS BY EXPERIMENT FIRST:
   `QdrantClient.create_collection` has a `metadata: Dict[str, Any]` parameter
   (present in the 1.20.0 signature), but its read-back semantics are
   UNVERIFIED. Test whether a dict written there survives and is retrievable
   via get_collection, AND whether it can be UPDATED after creation (needed to
   flip status -> "complete").
   If it does not support update, fall back to a sentinel point at a reserved
   deterministic ID carrying the manifest as payload. Report which you used
   and the evidence.
5. State machine:
     check(settings) -> one of
       MISSING            -> caller does a full ingest
       MISMATCH(diff)     -> raise, listing exactly which manifest fields
                             differ from current config. FAIL LOUDLY.
       INCOMPLETE(n_done) -> caller resumes
       COMPLETE           -> caller skips to retrieval
   `status` is the primary incompleteness signal: write "complete" ONLY after
   the final batch commits, so a killed process provably leaves "ingesting".
   Also treat count < expected_chunks as INCOMPLETE even if status says
   complete (belt and braces).
6. `existing_doc_ids() -> set[str]` via client.scroll with
   with_payload=["doc_id"], with_vectors=False, paging through everything.
   ~57k docs makes this fine. Task 7 diffs this against the corpus to resume.
7. Keep drop_collection() irreversible-and-loud. Nothing may call it
   automatically — a human confirms.

ACCEPTANCE
  Integration test against live Qdrant on a THROWAWAY collection name prefixed
  `_t6_`. Verify and paste real output:
    * collection created with dense + 2 named sparse vectors; confirm via
      `curl localhost:6333/collections/<name>` that both sparse names and their
      modifiers are present
    * manifest round-trips; status flips ingesting -> complete
    * check() returns MISSING / INCOMPLETE / COMPLETE correctly
    * MISMATCH raised when chunk_size changes, naming the differing field
    * existing_doc_ids() returns exactly the upserted doc_ids
    * re-upsert keeps count stable (idempotency intact)
  Then LIST the throwaway collections you created and ASK before deleting them.
  Do not touch any collection this task did not create.
  ruff + mypy clean.
````

---

# TASK 7 — `ingest.py`: orchestration, resume, progress

````
<PASTE SHARED CONTEXT HERE>

PREREQ: Tasks 1-6 done.

READ FIRST: GOTCHAS.md, section `chunking.py`, items 4 and 5. Item 4 is a
correctness trap for the resume check specifically: 38 FiQA docs are empty and
produce ZERO chunks, so chunks != docs and a `count == doc_count` completeness
test can never pass. Use expected_chunks, and surface the dropped-doc count.

GOAL
Wire dataset -> chunking -> embedding -> store into one idempotent, resumable,
progress-reporting ingest.

DO
1. `ingest(settings, limit=None, with_splade=False) -> IngestReport`:
     a. download + fingerprint corpus (task 3)
     b. build encoders (task 5), chunker using the dense model's tokenizer (4)
     c. store.check() (task 6) and branch:
          COMPLETE   -> log and return immediately, embedding nothing
          MISMATCH   -> raise; print the differing fields; tell the user their
                        options (change config back, or pick a new config which
                        yields a new collection name). NEVER auto-regenerate.
          MISSING    -> create collection, write manifest status="ingesting",
                        full ingest
          INCOMPLETE -> resume: diff corpus doc_ids against
                        store.existing_doc_ids(), embed only the missing ones
     d. stream docs -> chunking.doc_chunks(doc, chunker, settings) -> dense +
        sparse encode -> upsert in batches. Call doc_chunks, do NOT re-implement
        `content() -> chunk`: it is the one path the chunk-count estimate also
        uses, and the two must not diverge (GOTCHAS.md item 5)
     e. flip status -> "complete" only after the last batch commits
2. PROGRESS (tqdm, console):
     - docs processed / total, chunks produced, docs/sec, ETA
     - separate visible phases: download, chunk-count estimate, embed+upsert
     - on resume, state plainly how many docs were already done and how many
       remain
3. PARTIAL FAILURE: if a batch raises, the already-committed batches must stay
   valid and status must remain "ingesting" so the next run resumes. Do not
   wrap the whole thing in a transaction illusion — Qdrant has none across
   batches. Deterministic IDs are what make this safe; say so in a comment.
4. `--limit N` for DEBUGGING ONLY. It must be recorded in the manifest (a
   10-doc collection is not the same dataset as a 57k one), so a limited ingest
   can never be mistaken for a full one by check().
5. Log at start: collection name, config hash, dense model + device, sparse
   model list, doc count, estimated chunk count.
6. Report, at the end, how many docs produced NO chunks. Expect 38 on full
   FiQA (empty documents). A dropped doc is unretrievable, so this number has
   to be visible rather than inferred from a count mismatch.

ACCEPTANCE
  - `--limit 200` run: full ingest, correct counts, status complete
  - Immediate re-run: skips entirely, embeds nothing (prove it — timing or log)
  - Kill mid-run (Ctrl-C), re-run: detects INCOMPLETE, resumes, final count
    matches expected. Paste the real console output of all three.
  - Change chunk_size, re-run: new collection name, fresh ingest (does NOT
    collide with the old one)
  - Change concat_title with the SAME name-affecting fields: must raise
    MISMATCH naming concat_title  <- this is the staleness case the whole
    manifest design exists for; prove it works
  - ruff + mypy clean

DO NOT
  - Auto-delete or auto-recreate a mismatched collection.
  - Load the whole corpus into memory.
````

---

# TASK 8 — `search.py`: dense / sparse / hybrid + fusion

````
<PASTE SHARED CONTEXT HERE>

PREREQ: Tasks 5, 6 done.

GOAL
One uniform interface over every search configuration, so task 10 can sweep
them and task 9 can score them identically.

DO
1. `SearchConfig` frozen dataclass:
     name: str                     # stable id for results, e.g. "dense+bm25+rrf"
     dense: bool
     sparse: str | None            # "bm25" | "splade" | None
     fusion: str | None            # "rrf" | "dbsf" | None
   Validate: fusion set iff (dense and sparse); sparse name must exist in the
   collection's configured sparse vectors.
2. `search(store, encoders, query, cfg, limit) -> list[SearchHit]` dispatching
   to dense_search / sparse_search / hybrid_search.
3. `enumerate_configs(with_splade: bool) -> list[SearchConfig]`:
     always:        dense, bm25, dense+bm25+rrf, dense+bm25+dbsf
     +with_splade:  splade, dense+splade+rrf, dense+splade+dbsf
   So 4 by default, 7 with SPLADE. SPLADE configs must be unavailable unless
   splade vectors were actually ingested — check the collection, do not assume.
4. OVER-RETRIEVAL (matters for task 9): chunk-level `limit` must exceed the
   document-level k, because many chunks can collapse into few unique docs.
   Make the multiplier explicit and configurable (default 3-5x), and document
   why. For FiQA most docs are single-chunk so this will rarely bite here, but
   it must be correct.
5. Query encoding must use the QUERY path (dense: encode_query; sparse:
   query_embed). Re-assert this here — using the document path for queries is
   silent quality loss.
6. Cache query embeddings across configs within a sweep: the same query text
   is encoded once per encoder, not once per config. 648 test queries x 7
   configs is a pointless 7x cost otherwise.

ACCEPTANCE
  - tests/test_search.py against a small live collection (reuse task 6's
    throwaway pattern, prefix `_t8_`):
      * each config returns hits
      * dense-only and bm25-only produce DIFFERENT rankings (proves the
        branches are really distinct)
      * rrf and dbsf produce different orderings on the same candidates
      * an invalid config (fusion without sparse) is rejected
      * SPLADE configs are refused when splade vectors are absent
      * query-embedding cache: encoder called once per unique query
  - List throwaway collections and ASK before deleting. Leave every collection
    this task did not create.
  - ruff + mypy clean
````

---

# TASK 9 — `metrics.py`: chunk→doc aggregation + IR metrics

````
<PASTE SHARED CONTEXT HERE>

PREREQ: Task 3 done.

READ FIRST: GOTCHAS.md, section `chunking.py`, item 4. There is a RECALL CEILING
in this dataset: 38 FiQA documents are empty, produce no chunks, and are
therefore unretrievable — yet all 38 appear in the qrels. Perfect retrieval
cannot score 1.0 on the queries that judge them. Do not debug that as a
retrieval or metric bug, and account for it when comparing to the leaderboard.

GOAL
Score retrieval against FiQA qrels. This is what makes "production-grade
retrieval quality" measurable rather than a claim.

THE CENTRAL METHODOLOGY POINT
qrels judge DOCUMENTS; retrieval returns CHUNKS. Something must bridge them and
the choice measurably moves nDCG.
Decision already made: MAX-POOLING — a document's score is its single best
chunk's score. Rationale: max matches what relevance means ("this doc contains
an answer"); mean punishes a long doc with one excellent passage; sum has a
length bias (long docs win just for having more chunks).
Must be PLUGGABLE so max/mean/sum is a one-line ablation.

DO
1. `aggregate(hits: list[SearchHit], how="max") -> list[tuple[doc_id, score]]`
   grouping by parent doc_id, deduping, re-sorting descending. Support
   max|mean|sum.
2. Metrics over the AGGREGATED DOCUMENT ranking, against doc-level qrels:
     nDCG@{10}   <- primary, BEIR-standard
     recall@{1,5,10,100}
     MRR@10
     precision@{1,5,10}
   Use the standard nDCG definition with graded relevance from qrels, and IDCG
   from the ideal ordering of that query's judgments.
3. COMPARABILITY WARNING: BEIR officially scores with `pytrec_eval`. We are NOT
   adding that dependency, so a hand-rolled nDCG can drift on tie-handling and
   on queries with no judgments. Therefore:
     - document the exact conventions chosen (tie-breaking, queries with zero
       qrels, truncation at k, how missing docs score)
     - sanity-check the output against published BEIR FiQA leaderboard values
       for BM25 and a strong dense model. Look the numbers up; do not trust
       memory. If you land wildly off, suspect the metric before the retriever.
4. Only evaluate queries present in the chosen qrels split. FiQA's
   queries.parquet holds train+dev+test together — mixing splits silently
   invalidates everything.
5. Emit both aggregate metrics and PER-QUERY records (query_id, per-metric
   values, retrieved doc_ids, which were relevant) for failure analysis.

ACCEPTANCE
  - tests/test_metrics.py with hand-computed fixtures:
      * nDCG@10 on a tiny known case matches a value you compute BY HAND in the
        test comment — not just "whatever the code returns"
      * perfect ranking -> nDCG == 1.0
      * reversed ranking -> nDCG strictly less
      * recall@k monotonically non-decreasing in k
      * max vs mean vs sum aggregation give the expected different orderings
      * a query with no qrels is handled per your documented convention
  - ruff + mypy clean

DO NOT
  - Add pytrec_eval or any other dependency without asking.
  - Compute metrics at chunk level.
````

---

# TASK 10 — `sweep.py` + `run.py`: CLI, sweep, interactive mode

````
<PASTE SHARED CONTEXT HERE>

PREREQ: Tasks 1-9 done.

GOAL
One entry point: ingest, sweep all search configs in a single invocation, and
an interactive query mode.

DO
1. `run.py` CLI (argparse — do not add click/typer):
     ingest  [--limit N] [--with-splade]
     sweep   [--split test|dev|train] [--limit N] [--with-splade] [--k 10]
     query   [--config dense+bm25+rrf] [--k 5]      # interactive
   All subcommands must first run the task 6 check() and fail loudly on
   MISMATCH rather than searching a stale collection.
2. `sweep.py`: run EVERY config from enumerate_configs in ONE invocation
   (explicit user decision — not one config per run):
     - for each config: run all queries in the split, aggregate to docs,
       compute metrics
     - reuse cached query embeddings across configs (task 8)
     - progress bar per config and overall
     - print a comparison table to console, configs as rows, metrics as
       columns, sorted by nDCG@10 descending
3. RESULTS to data/results/ (the user plans a Streamlit UI over these, so the
   schema matters — keep it flat and stable):
     data/results/<timestamp>_<experiment>_<config_hash>.json
       { run: {timestamp, experiment, dataset, split, collection_name,
               config_hash, dense_model, sparse_models, chunker, limit,
               device, durations_sec},
         configs: [ {name, metrics:{ndcg@10, recall@10, ...}, timing} ] }
     data/results/<same stem>_per_query.jsonl
       one JSON object per (config, query) for failure analysis
   JSONL is appended DURING the run, not buffered to the end, so a crash still
   leaves usable data.
4. Interactive mode: read a query from stdin in a loop, encode, search with the
   chosen config, print rank / score / doc_id / chunk_index / text snippet.
   Handle Ctrl-C and EOF cleanly. Do not re-load models per query.
5. Log the collection name and config hash at startup of every subcommand, so
   it is always obvious which collection is being used.

ACCEPTANCE
  - `ingest --limit 200` then `sweep --split test --limit 200`: paste the real
    comparison table
  - Confirm the JSON and JSONL files exist, are valid, and match the documented
    schema (load them back and assert)
  - `query` mode: paste a real session with 2-3 queries and their top hits
  - `sweep --with-splade` refuses cleanly if splade vectors were not ingested
  - ruff + mypy clean

DO NOT
  - Add a CLI framework dependency.
  - Run only one search config per invocation.
````

## TASK 10 IS DONE

`run.py`, `sweep.py` and `tests/test_sweep.py` exist, are verified against the
live full collection, and are ruff/mypy clean. 369 tests pass.

**What it found is written up in `GOTCHAS.md`, section `run.py` / `sweep.py`.**
Read it before starting task 11. Five things there change task 11 directly:

1. **`--k` defaults to 10 and clamps deeper metric cutoffs to it.** A bare
   `sweep` reports 8 metrics and no recall@100. Task 11 wants `--k 100`.
2. **The sweep already reproduces task 9's numbers exactly** — dense 0.4087 /
   bm25 0.2393 / rrf 0.3898 / dbsf 0.3985, identical to 4dp on all nine
   metrics. That is the regression anchor; a task 11 run that disagrees means
   something changed since 2026-11-30.
3. **`sweep --with-splade` refuses as MISSING, not `UnavailableConfigError`,**
   because `sparse_models` feeds `config_hash` and therefore the collection
   name. Verified at 0.82s with no model loaded.
4. **`sweep` refuses an INCOMPLETE collection; `query` only warns.** Both use
   `store.check_config()`, never `check()` — so the state line reads
   `corpus unverified` and that is not a complete verification.
5. **`ingest --limit N` against the existing full collection refuses after
   ~19s**, from the full `check()` (not the cheap pre-flight — `limit`,
   `doc_count` and `expected_chunks` are all corpus-measured). A limited run
   needs `--collection <throwaway>`.

Two incidental changes to modules task 11 reads:

- `ingest._resolve_settings` is now public `ingest.resolve_settings` — `run.py`
  shares it.
- `embedding.DenseEncoder.encode_query` now passes `show_progress_bar=False`.
  Left unset, sentence-transformers printed one progress bar PER QUERY whenever
  the root logger was at INFO (648 of them on a full sweep). Do not remove the
  argument; the bug returns through a logging level, not through that file.

### State task 11 inherits

```
Qdrant   01_simple_rag_fiqa_baai--bge-m3_token512-64-thresh512_e7689a1b
         60,990 points, status=complete, limit=None, bm25 only
         => the FULL ingest already exists. Task 11 step 1 is a no-op skip.
data/results/
         20261130T015501Z_01_simple_rag_e7689a1b.{json,jsonl}   test, 200q, k=100
         20261130T015555Z_01_simple_rag_e7689a1b.{json,jsonl}   test, 648q, k=100
         The second is the verified full-split run. Keep both for comparison.
```

---

# TASK 11 — First full run + verification

````
<PASTE SHARED CONTEXT HERE>

PREREQ: Tasks 1-10 done and individually verified.

GOAL
Produce the first real, trustworthy numbers over the FULL FiQA corpus, and say
honestly how credible they are against published baselines.

CURRENT STATE — READ THIS BEFORE PLANNING THE RUN
The full ingest ALREADY EXISTS and is complete:

  01_simple_rag_fiqa_baai--bge-m3_token512-64-thresh512_e7689a1b
  60,990 points, status=complete, limit=None, bm25 only

It was built and verified during tasks 7 and 9. So there is no multi-tens-of-
minutes job to launch unless the user asks for a clean-room rebuild — which
costs ~51 min (dense-bound) and means dropping that collection first. That is
the user's call, not yours. ASK before proposing it; do not drop anything.

The ingest numbers task 11 was originally meant to produce are therefore
already measured and recorded in GOTCHAS.md (`chunking.py` and `ingest.py`):
57,638 docs -> 60,990 chunks, 2,769 split (4.80%), 38 docs yielding nothing,
19.5 docs/sec. Your job is to VERIFY them against the live collection, not to
re-derive them by re-embedding.

DO
1. Verify the existing full ingest rather than redoing it. Run `run.py ingest`
   with no --limit: it must report state=complete and embed NOTHING. Paste the
   real report. Cross-check doc count, chunk count and config hash against the
   GOTCHAS numbers above; a disagreement means something changed under the
   collection (corpus re-download, tokenizer upgrade) — find out what before
   trusting any metric computed over it.
   NOTE this still costs ~50s: check() needs expected_chunks, which is a real
   chunking pass, which loads the dense model (GOTCHAS ingest.py item 4). That
   is the design, not a hang.
2. That no-op IS the idempotency proof. Report points before and after, and the
   manifest status. Nothing should be written.
3. `sweep --split test --k 100`. The --k matters: it defaults to 10, which
   clamps recall@100 down to recall@10 rather than reporting a capped number
   (GOTCHAS run.py/sweep.py item 2). Report the full comparison table including
   the `perfect retrieval` row.
   Expect to reproduce, to 4dp: dense 0.4087, dense+bm25+dbsf 0.3985,
   dense+bm25+rrf 0.3898, bm25 0.2393. If you do, the pipeline is unchanged
   since 2026-11-30 and you can spend your effort on step 4 instead.
4. SANITY-CHECK AGAINST PUBLISHED BASELINES. Look up BEIR FiQA leaderboard
   nDCG@10 for BM25 and for strong dense models — look them up, do not quote
   from memory. GOTCHAS.md (`metrics.py` item 1) already records BM25 at 0.2393
   against a published 0.236 from two sources, and bge-m3 as a BAND (0.366 to
   0.408) rather than a single number; confirm those sources still say that
   rather than treating the note as the evidence.
   If your numbers are far off, investigate IN THIS ORDER before blaming
   retrieval:
     a. split contamination (queries.parquet holds all splits)
     b. nDCG convention / tie-handling (task 9 is hand-rolled, not pytrec_eval)
     c. chunk->doc aggregation
     d. the BM25 IDF modifier (missing IDF looks plausible but ranks badly)
     e. dense query prompt not applied (the empty-string-prompts bug class)
   Report what you checked and what you concluded. An honest "our BM25 is 0.04
   below published and here is why" is worth far more than a number with no
   provenance.
5. Report the measured empty-title fraction for FiQA and whether title
   concatenation mattered at all.
6. Note anything surprising: degenerate chunks, outlier doc lengths, queries
   with zero retrieved relevant docs, configs that underperform expectation.
   Use the per-query JSONL for this — it exists for failure analysis, one
   object per (config, query), carrying relevant_missed and relevant_ranks.
   Known and NOT surprising, do not spend time on either:
     - queries whose only relevant doc is one of the 38 empty FiQA documents
       can never be satisfied (GOTCHAS.md `chunking.py` item 4). On the test
       split that is ONE query (5206) costing 0.00017 nDCG@10 — it explains
       nothing.
     - hybrid LOSING to dense-only. Already measured and explained (GOTCHAS.md
       `metrics.py` item 10): BM25 is 0.17 nDCG behind the dense branch here,
       and both fusion rules give the weaker branch enough weight to cost more
       than it adds. The leaderboard's hybrid win fused two COMPARABLE
       branches. Report it; do not debug it as a bug.
7. Append anything newly learned to GOTCHAS.md, in that file's own format. It
   survives this doc.

ACCEPTANCE
  - Real console output pasted for: the no-op ingest, and the full sweep
  - Result JSON + JSONL in data/results/, loaded back and asserted against the
    documented schema (tests/test_sweep.py already pins it — reuse that rather
    than eyeballing the files)
  - A short written verdict: does hybrid beat dense-only on FiQA, does RRF beat
    DBSF, and are the absolute numbers credible against published baselines
  - Qdrant collection list, confirming only intended collections exist. As of
    2026-11-30 the only one is the full-ingest collection named above. Any
    `_t8_`/`_t11_` leftovers are leaked test collections worth reporting — the
    fixtures drop their own, so a leak means a crashed run.

DO NOT
  - Re-ingest the full corpus "to be sure". It exists and is verified; a
    rebuild costs ~51 min and needs the user's explicit go-ahead.
  - Quote baseline numbers from memory. Look them up.
  - Claim success on numbers you have not actually produced.
  - Delete any collection or result file without listing it and asking first.
````

---

## Open items deliberately deferred

| Item | When |
|---|---|
| `git init` + first commit | after experiment 01 runs once |
| Reranker (`bge-reranker-v2-m3`) | experiment 02 |
| LLM generation / agentic RAG | experiment 03 |
| Embedder fine-tuning (needs `accelerate`, `datasets`) | later; both deps need approval |
| ~~Streamlit results UI~~ | **DONE** — `results.py` + `ui.py`, read-only over `data/results/*.json`. See `GOTCHAS.md` section `results.py` / `ui.py`. `streamlit` is the `ui` optional extra |
| Semantic chunking | later experiment |
| `pytrec_eval` for official BEIR scoring | only if hand-rolled metrics prove unreliable |
| Qdrant API key / auth | before any non-loopback exposure |

## Things known to be easy to get wrong

Collected so a fresh agent does not rediscover them the hard way.

1. **Empty-string prompts.** bge ships `{'query':'','document':''}` — truthy dict, missing prefix. Check by value. Already fixed in `embedding.py`; do not regress.
2. **BM25 asymmetry.** `query_embed()` for queries, `embed()` for documents. Mixing them is silent quality loss.
3. **IDF modifier.** Required for BM25 (fastembed emits raw TF). Probably wrong for SPLADE, whose weights are already final — task 5 verifies.
4. **FiQA split mixing.** `queries.parquet` holds train+dev+test in one file.
5. **BEIR document construction.** `(title + " " + text).strip()` or your nDCG is not comparable.
6. **`_ID_NAMESPACE`** in `store.py` must never change.
7. **Slashes in collection names** break REST routing — hence `/` → `--`.
8. **Query-time settings must not affect `config_hash`**, or tuning `k` would invalidate a 30-minute ingest.
9. **Tokens, not words.** Silent truncation past `max_seq_length`; word→token ratio is unstable, worse on financial text.
10. **`uv sync` can mask an empty editable install.** If `import` fails after adding a package, `uv sync --reinstall-package <name>`.
11. **A metric cutoff deeper than the retrieval depth.** `recall@100` over a 10-document ranking is `recall@10` with a wrong label, and it reads as poor deep recall. `sweep` clamps and records what it clamped; pass `--k 100` when you want the deep numbers.
12. **Reading raw `recall@k` / `precision@k` against 1.0.** FiQA test queries average 2.63 relevant docs, so perfect retrieval scores recall@1 0.58 and precision@10 0.26. Always print the `perfect retrieval` row next to them.
13. **Library progress bars keyed off the logging level.** sentence-transformers shows one per `encode_query` call when the root logger is at INFO. Pass `show_progress_bar=False` explicitly; the default is not "off".
14. **`--with-splade` is a different collection, not a different query.** It changes `config_hash`, so the symptom of a missing splade ingest is "collection does not exist", not "vector unavailable".
15. **`streamlit run` binds 0.0.0.0 and prints the machine's public URL.** `.streamlit/config.toml` pins it to loopback, and is only read when the command runs from the project root.
