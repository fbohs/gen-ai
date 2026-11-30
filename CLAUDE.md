# gen-ai

Offline RAG experiments: hybrid dense+sparse retrieval over Qdrant, scored with
IR metrics. Experiment 01 (simple RAG over BEIR FiQA) is complete and verified.

## Read first

`GOTCHAS.md` — verified, non-obvious facts about every module, one section each.
Read the section for each module your change touches or depends on **before
writing code**; each entry is a bug if ignored, or something a well-meaning
"simplification" will delete. Append what you learn, in that file's format.

## Layout and imports

Experiments are self-contained directories of flat modules. Modules inside
`experiments/01_simple_rag/` import each other as top-level siblings
(`from config import Settings`) and are run as scripts:

```
uv run python experiments/01_simple_rag/run.py {ingest|sweep|query}
```

This is deliberate and not fixable: `01_simple_rag` starts with a digit, so it
can never be a Python package name and `python -m experiments.01_simple_rag.run`
is impossible. Do not rewrite these as package-relative imports. The convention
is mirrored in `pyproject.toml` three times — ruff `src`, mypy `mypy_path`,
pytest `pythonpath`; a new experiment directory must be added to all three.

Nothing is shared between experiments. They are allowed to diverge by copy — do
not lift a module into a common package to deduplicate it.

## Commands

```
uv run pytest
uv run pytest -m "not integration"       # skip tests needing live Qdrant
uv run ruff check experiments/ tests/
uv run ruff format experiments/ tests/
uv run mypy experiments/01_simple_rag/ tests/
uv run --extra ui streamlit run experiments/01_simple_rag/ui.py
```

ruff and mypy (strict) must pass clean. Their configuration, the dependency
pins, and the reasoning behind both live in `pyproject.toml` — read it there.

If an import fails right after a package was added, `uv sync` can leave an empty
editable install behind and report success. Fix with
`uv sync --reinstall-package <name>` rather than debugging the import.

## Qdrant

```
docker compose up -d     # qdrant/qdrant:v1.20.2, loopback-bound, no auth
```

REST `127.0.0.1:6333` (dashboard at `/dashboard`), gRPC `127.0.0.1:6334`.
Rationale for the binding and the named volume is in `docker-compose.yml`.

`01_simple_rag_fiqa_baai--bge-m3_token512-64-thresh512_e7689a1b` is the full
FiQA ingest: 60,990 points, `status=complete`, bm25 only. It costs ~51 minutes
to rebuild. Never drop it, or the `genai-qdrant-storage` volume, without asking.
Treat every other collection as the user's: never drop, overwrite, or recreate
one you did not create yourself.

## Environment

macOS, Apple M4 Pro, 48GB, 14 cores. MPS available, no CUDA —
`Settings.resolve_device()` handles selection; fastembed sparse models run on
ONNX CPU regardless of that setting.

Python 3.14, uv-managed, venv at `.venv`. Not a git repo yet (intentional).

## Project rules

- Never add a dependency without asking. `pyarrow` and `streamlit` (as the `ui`
  extra) were approved individually; nothing else is pre-approved.
- No LLM or generation dependency on purpose — experiment 01 terminates at
  retrieval plus metrics. Reranking is experiment 02, generation experiment 03.
