"""Central configuration. Every other module reads settings from here.

Deliberately free of qdrant/torch imports so it stays importable (and testable)
without the heavy deps installed.
"""

import hashlib
import json
import os
import re
import tempfile
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT_MARKER = "pyproject.toml"


def _find_project_root(start: Path) -> Path:
    """Nearest ancestor of `start` holding the root marker.

    Anchored on a marker file, not a fixed `parents[N]`: experiments move
    between nesting depths, and a hardcoded index silently redirects .env and
    data_dir to the wrong tree instead of failing. Driven by __file__ rather
    than cwd so it holds regardless of where the process was launched.

    Only the *nearest* marker wins, so a per-experiment pyproject.toml would
    shadow the repo root. Don't add one.
    """
    for candidate in (start, *start.parents):
        if (candidate / _ROOT_MARKER).is_file():
            return candidate
    raise RuntimeError(
        f"no {_ROOT_MARKER} in {start} or any parent; cannot locate the project "
        f"root. config.py must live inside the repo."
    )


PROJECT_ROOT = _find_project_root(Path(__file__).resolve().parent)

# Embedding dim is a property of the model, but a collection must be created
# with the right dim *before* anything gets loaded - and loading bge-m3 just to
# learn "1024" costs 2.3GB and a cold start. So: known dims live here, and the
# validator below refuses a mismatch. Creating a collection with the wrong dim
# is the single most annoying RAG bug to diagnose: ingest appears to work, then
# every search either errors or returns garbage.
KNOWN_DENSE_DIMS: dict[str, int] = {
    "BAAI/bge-m3": 1024,
    "BAAI/bge-large-en-v1.5": 1024,
    "BAAI/bge-base-en-v1.5": 768,
    "BAAI/bge-small-en-v1.5": 384,
    "Qwen/Qwen3-Embedding-0.6B": 1024,
    "Qwen/Qwen3-Embedding-4B": 2560,
    "intfloat/multilingual-e5-large": 1024,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
}

Device = Literal["auto", "mps", "cuda", "cpu"]
Distance = Literal["cosine", "dot", "euclid"]
ChunkStrategy = Literal["token"]

# Settings that existed and were removed. A stale override for one of these is
# someone's real intent, so say what replaced it rather than only rejecting the
# name. Keys are field names, without the env prefix.
RETIRED_SETTINGS: dict[str, str] = {
    "collection": (
        "the collection is now derived: use collection_name (it carries "
        "config_hash, so two configs can never share a collection). To point at "
        "a collection created before this scheme, pass "
        "QdrantStore(collection_name=...)."
    ),
    "sparse_model": "renamed to sparse_models, which takes a list.",
}


def _dotenv_keys(path: Path) -> set[str]:
    """Upper-cased key names assigned in a .env file.

    Deliberately not a dotenv parser: this only needs to spot which names are
    *present*, so values, quoting and interpolation are all irrelevant and
    unparseable lines are skipped rather than guessed at.
    """
    if not path.is_file():
        return set()
    keys: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip().removeprefix("export ").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        keys.add(line.split("=", 1)[0].strip().upper())
    return keys


# Qdrant's own cap. Names also sit in REST URL paths, so the charset is
# restricted to what survives a path segment unescaped.
MAX_COLLECTION_NAME_LEN = 255
_COLLECTION_NAME_OK = re.compile(r"\A[a-z0-9._-]+\Z")

_NOT_ALLOWED = re.compile(r"[^a-z0-9._-]+")
_DASH_RUN = re.compile(r"-{2,}")


def sanitize_name(s: str) -> str:
    """Make `s` safe for a collection name (and therefore a REST path segment).

    "/" becomes "--" rather than "-": a raw "/" in a collection name breaks
    Qdrant's REST routing outright, and mapping it to a plain "-" would make
    "a/b" and "a-b" collide. Split-then-join is used so the "--" survives the
    dash-run collapse that applies *within* each segment.

    No truncation: a shortened name silently aliases two different configs,
    which is the exact failure the name exists to prevent. Length is enforced
    on the assembled collection name instead, where it can fail loudly.
    """
    segments = [
        stripped
        for raw in s.lower().split("/")
        if (stripped := _DASH_RUN.sub("-", _NOT_ALLOWED.sub("-", raw)).strip("-"))
    ]
    if not segments:
        # Would otherwise yield an empty path segment downstream.
        raise ValueError(f"{s!r} has no usable characters for a collection name")
    return "--".join(segments)


def _unknown_settings_message(names: list[str], prefix: str) -> str:
    """One line per rejected name, carrying the migration note when we have
    one. `prefix` is stripped to look the name up as a field."""
    lines = []
    for name in names:
        field = name.upper().removeprefix(prefix.upper()).lower()
        hint = RETIRED_SETTINGS.get(field)
        lines.append(f"  {name}: {hint}" if hint else f"  {name}: not a setting")
    label = "setting" if len(names) == 1 else "settings"
    return (
        f"unknown {label} - refusing to ignore an override that would silently "
        f"do nothing:\n" + "\n".join(lines)
    )


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_prefix="GENAI_",
        # "ignore", not "forbid": .env is shared with docker-compose, which has
        # its own unprefixed vars (QDRANT_LOG_LEVEL) that aren't settings here.
        # _reject_unknown_settings narrows this back down for GENAI_* keys.
        extra="ignore",
        # Required by every field carrying a validation_alias. Without it
        # pydantic accepts ONLY the alias spellings, so Settings(
        # fastembed_cache_dir=...) is silently ignored and the field keeps its
        # default - the exact dropped-override failure the validator below
        # exists to prevent, except invisible because it never reaches a
        # validator at all. Alias resolution is unaffected: a prefixed env var
        # still wins over an unprefixed one.
        validate_by_name=True,
    )

    # --- Qdrant ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = Field(
        default=None,
        # Unprefixed so one value feeds both compose and the client.
        validation_alias=AliasChoices("GENAI_QDRANT_API_KEY", "QDRANT_API_KEY"),
    )
    qdrant_timeout: float = 30.0
    # gRPC is materially faster for batch upserts; REST is easier to debug and
    # is what the dashboard uses.
    qdrant_prefer_grpc: bool = False

    # --- Experiment identity (encoded into collection_name) ---
    experiment: str = "01_simple_rag"
    dataset: str = "fiqa"

    # --- Models (all local, no network after first download) ---
    dense_model: str = "BAAI/bge-m3"
    # The full sparse set for an ingest; splade gets appended when opted in.
    # Single source of truth: MultiSparseEncoder reads this, so there is no
    # scalar that can drift from what the hash accounts for. Each entry must
    # have a vector name in embedding.SPARSE_VECTOR_NAMES - that name is what
    # the collection stores it under.
    sparse_models: list[str] = Field(default_factory=lambda: ["Qdrant/bm25"])
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    device: Device = "auto"
    # Deliberately small: bge-m3 already saturates MPS at tiny batches, so a
    # wider batch only pads more and runs SLOWER (16 costs ~13%, 64 ~28%).
    # Measured, with the mechanism, in GOTCHAS.md embedding.py item 8. Also the
    # sparse sub-batch step, where only the dense leg has been measured.
    embed_batch_size: int = 4
    # Chunk boundaries are token offsets, so the tokenizer is part of the ingest
    # identity. Defaults to the dense model's own tokenizer; override only if
    # chunking is driven by a different one.
    tokenizer_model: str | None = None

    # --- Vectors ---
    dense_dim: int = 1024
    distance: Distance = "cosine"
    # Unit-length vectors make cosine == dot and keep scores comparable across
    # queries. Turning this off with distance="dot" switches ranking to raw
    # magnitude-sensitive inner product - a real choice for some models, but a
    # silent quality loss if it was not deliberate. Read by DenseEncoder.
    normalize_embeddings: bool = True

    # --- Chunking (token counts, not characters) ---
    # Named in the hash even though only one strategy exists: adding the key
    # later would change every existing hash and orphan every collection.
    chunk_strategy: ChunkStrategy = "token"
    chunk_size: int = 512
    chunk_overlap: int = 64
    # Docs at or under this many tokens are stored whole - chunking them only
    # fragments context and inflates the point count.
    chunk_threshold_tokens: int = 512
    # Titles carry retrieval signal that the body often omits, so they are
    # prepended to each chunk. Both the flag and the separator change the stored
    # text, hence both are in the hash.
    concat_title: bool = True
    title_separator: str = " "

    # --- Retrieval: fetch wide, rerank, then cut to final_k ---
    dense_k: int = 50
    sparse_k: int = 50
    rerank_top_n: int = 50
    final_k: int = 5
    use_reranker: bool = True
    # Chunk-level over-retrieval multiplier. Search returns CHUNKS, metrics
    # score DOCUMENTS, and several chunks of one document can collapse into a
    # single document - so retrieving exactly k chunks can yield fewer than k
    # documents and silently truncate the ranking recall@k and nDCG@k are
    # computed over. search.chunk_limit applies it; see its docstring.
    over_retrieval: int = Field(default=4, ge=1)

    # --- Paths ---
    data_dir: Path = PROJECT_ROOT / "data"
    # Where fastembed keeps its ONNX weights. Set explicitly because
    # fastembed's own default is tempfile.gettempdir()/fastembed_cache - macOS
    # purges /var/folders/*/T on reboot and under disk pressure, so the default
    # makes "no network after first download" false for every sparse model,
    # BM25 included. Re-downloading 532MB of SPLADE at the start of a 2.5h
    # ingest, or failing offline, is not a cache miss worth having.
    #
    # Sibling of ~/.cache/huggingface (where the dense model already lives, and
    # which is already durable) rather than inside data_dir: these are weights
    # shared across experiments, not corpus data.
    #
    # FASTEMBED_CACHE_PATH is fastembed's own env var and is honoured here, so
    # an existing override keeps working instead of being silently replaced.
    fastembed_cache_dir: Path = Field(
        default_factory=lambda: Path.home() / ".cache" / "fastembed",
        validation_alias=AliasChoices("GENAI_FASTEMBED_CACHE_DIR", "FASTEMBED_CACHE_PATH"),
    )

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def qrels_dir(self) -> Path:
        """Hand-labeled relevance judgments - the ground truth for IR metrics."""
        return self.data_dir / "qrels"

    @property
    def results_dir(self) -> Path:
        """Sweep output. Defined here because two things now agree on it: the
        sweep that writes the files and the UI that reads them."""
        return self.data_dir / "results"

    # --- Configuration identity ---

    @property
    def tokenizer_id(self) -> str:
        return self.tokenizer_model or self.dense_model

    @property
    def chunker_id(self) -> str:
        """Human-readable chunker summary, e.g. "token512-64-thresh512"."""
        return (
            f"{self.chunk_strategy}{self.chunk_size}"
            f"-{self.chunk_overlap}-thresh{self.chunk_threshold_tokens}"
        )

    def ingest_config(self) -> dict[str, Any]:
        """Every setting that determines what ends up stored in the collection.

        Query-time knobs (dense_k, sparse_k, rerank_top_n, final_k,
        use_reranker, over_retrieval, fusion) are absent deliberately: retuning the funnel must
        not invalidate an ingest, or every sweep over k would mean re-embedding
        the corpus.

        Paths are absent for the same reason and must stay that way:
        data_dir and fastembed_cache_dir say where bytes live, not what gets
        computed from them. Adding either would change config_hash - and so the
        collection name - on a machine that merely caches its weights
        elsewhere, orphaning a perfectly valid collection.

        Does NOT cover model weights changing under a floating HF tag, or the
        corpus content itself - neither is visible from settings.
        """
        return {
            "dataset": self.dataset,
            "dense_model": self.dense_model,
            "dense_dim": self.dense_dim,
            "distance": self.distance,
            "normalize_embeddings": self.normalize_embeddings,
            # Sorted: the same set of sparse models produces the same stored
            # vectors regardless of the order it was listed in.
            "sparse_models": sorted(self.sparse_models),
            "chunk_strategy": self.chunk_strategy,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "chunk_threshold_tokens": self.chunk_threshold_tokens,
            "concat_title": self.concat_title,
            "title_separator": self.title_separator,
            "tokenizer_id": self.tokenizer_id,
        }

    @property
    def config_hash(self) -> str:
        """8 hex chars over ingest_config(). Must be stable across processes, so
        the JSON is canonical (sorted keys, no incidental whitespace) - plain
        hash() would be salted per process and useless here.

        8 chars = 32 bits. Collisions are a birthday risk at ~tens of thousands
        of configs, not at experiment scale; widen if that ever changes.
        """
        payload = json.dumps(self.ingest_config(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:8]

    @property
    def collection_name(self) -> str:
        """Deterministic per-config collection, e.g.
        `01_simple_rag_fiqa_baai--bge-m3_token512-64-thresh512_<hash8>`.

        The readable part is for browsing the dashboard; the hash is what
        actually guarantees two different ingest configs never share a
        collection, since the name cannot encode every field.
        """
        return (
            f"{self.experiment}_{self.dataset}_{sanitize_name(self.dense_model)}"
            f"_{self.chunker_id}_{self.config_hash}"
        )

    # --- Input hygiene ---

    @classmethod
    def _known_env_names(cls) -> set[str]:
        """Every env var name that can legitimately set a field."""
        prefix = str(cls.model_config.get("env_prefix") or "")
        names: set[str] = set()
        for name, field in cls.model_fields.items():
            names.add(f"{prefix}{name}".upper())
            alias = field.validation_alias
            if isinstance(alias, str):
                names.add(alias.upper())
            elif isinstance(alias, AliasChoices):
                names.update(c.upper() for c in alias.choices if isinstance(c, str))
        return names

    @model_validator(mode="before")
    @classmethod
    def _reject_unknown_settings(cls, data: Any) -> Any:
        """Refuse a GENAI_* name that is not a field, and stray init kwargs.

        extra="ignore" has to stay for the shared .env, but it also swallows
        GENAI_COLLECTION (removed), GENAI_DENSE_MODL (typo) and every future
        rename. A dropped override is invisible in the worst way: the run
        silently uses the default, the numbers move, and nothing points at the
        config. Unprefixed keys are left alone - those belong to compose.
        """
        prefix = str(cls.model_config.get("env_prefix") or "").upper()
        env_file = cls.model_config.get("env_file")
        # Env vars are read case-insensitively, so compare upper-cased.
        provided = {k.upper() for k in os.environ}
        if isinstance(env_file, str | Path):
            provided |= _dotenv_keys(Path(env_file))

        known = cls._known_env_names()
        if prefix:
            unknown = sorted(k for k in provided if k.startswith(prefix) and k not in known)
            if unknown:
                raise ValueError(_unknown_settings_message(unknown, prefix))

        # Init kwargs arrive here under field names, indistinguishable from
        # .env extras - so a key is only treated as a stray kwarg when no
        # env var or .env entry could explain it.
        #
        # `known` is in that list because pydantic-settings rekeys a field with
        # a validation_alias to its FIRST alias before validators run: both
        # Settings(qdrant_api_key=...) and an unprefixed QDRANT_API_KEY arrive
        # here as "GENAI_QDRANT_API_KEY", which is not a field name. Without
        # this, every aliased field is unusable - the alias that exists so one
        # value can feed both compose and the client was itself rejected.
        if isinstance(data, dict):
            stray = sorted(
                str(k)
                for k in data
                if k not in cls.model_fields
                and str(k).upper() not in known
                and f"{prefix}{k}".upper() not in provided
                and str(k).upper() not in provided
            )
            if stray:
                raise ValueError(_unknown_settings_message(stray, prefix=""))
        return data

    @model_validator(mode="after")
    def _check_dim_matches_model(self) -> Self:
        expected = KNOWN_DENSE_DIMS.get(self.dense_model)
        if expected is not None and self.dense_dim != expected:
            raise ValueError(
                f"dense_dim={self.dense_dim} contradicts dense_model="
                f"{self.dense_model!r} (expects {expected}). Fix dense_dim, or "
                f"drop the model from KNOWN_DENSE_DIMS if it's configurable."
            )
        return self

    @model_validator(mode="after")
    def _check_chunking(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap={self.chunk_overlap} must be < "
                f"chunk_size={self.chunk_size}; equal or greater means the "
                f"window never advances."
            )
        return self

    @model_validator(mode="after")
    def _check_retrieval_funnel(self) -> Self:
        """Each stage must narrow, not widen. A widening stage silently caps
        recall at the previous stage's output and makes ablations lie."""
        candidates = self.dense_k + self.sparse_k
        if self.use_reranker:
            if self.rerank_top_n > candidates:
                raise ValueError(
                    f"rerank_top_n={self.rerank_top_n} exceeds the "
                    f"{candidates} candidates that dense_k + sparse_k can yield."
                )
            if self.final_k > self.rerank_top_n:
                raise ValueError(
                    f"final_k={self.final_k} exceeds rerank_top_n={self.rerank_top_n}."
                )
        elif self.final_k > candidates:
            raise ValueError(
                f"final_k={self.final_k} exceeds the {candidates} candidates "
                f"available with the reranker disabled."
            )
        return self

    @model_validator(mode="after")
    def _check_sparse_models(self) -> Self:
        if not self.sparse_models:
            raise ValueError(
                "sparse_models is empty; hybrid search needs at least one "
                "sparse encoder. Set it to the models this ingest should write."
            )
        # Duplicates would change config_hash without changing a single stored
        # vector, invalidating an ingest for no reason.
        duplicates = sorted({m for m in self.sparse_models if self.sparse_models.count(m) > 1})
        if duplicates:
            raise ValueError(f"sparse_models has duplicate entries: {duplicates}")
        return self

    @model_validator(mode="after")
    def _check_fastembed_cache_is_durable(self) -> Self:
        """Warn, don't fail, if the sparse weight cache sits in system temp.

        This is the exact default that made "no network after first download"
        untrue, so it must not be reintroducible by an env var nobody reads.
        A warning rather than an error because temp is a legitimate choice in
        CI and throwaway containers - it just must never be an accident.
        """
        tmp = Path(tempfile.gettempdir()).resolve()
        resolved = self.fastembed_cache_dir.expanduser().resolve()
        if resolved == tmp or tmp in resolved.parents:
            warnings.warn(
                f"fastembed_cache_dir={resolved} is inside the system temp "
                f"directory, which the OS evicts on reboot and under disk "
                f"pressure. Sparse model weights (532MB for SPLADE) will be "
                f"re-downloaded, and an offline run will fail. Set "
                f"GENAI_FASTEMBED_CACHE_DIR to a durable path.",
                stacklevel=2,
            )
        return self

    @model_validator(mode="after")
    def _check_collection_name(self) -> Self:
        """Fail at config time, not on the first Qdrant call. `experiment` and
        `dataset` are interpolated raw, so an uppercase or spaced value is
        rejected here rather than silently renamed."""
        name = self.collection_name
        if len(name) > MAX_COLLECTION_NAME_LEN:
            raise ValueError(
                f"collection_name is {len(name)} chars, over the "
                f"{MAX_COLLECTION_NAME_LEN} limit: {name!r}. Shorten experiment "
                f"or dataset - the name is never truncated."
            )
        if not _COLLECTION_NAME_OK.match(name):
            bad = sorted(set(_NOT_ALLOWED.findall(name)))
            raise ValueError(
                f"collection_name {name!r} contains disallowed characters "
                f"{bad}; only [a-z0-9._-] is permitted. Check experiment and "
                f"dataset."
            )
        return self

    def resolve_device(self) -> str:
        """Resolve "auto" against what torch actually sees.

        Imported lazily so config stays usable without torch installed.
        """
        if self.device != "auto":
            return self.device
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings. Cached so .env is read once.

    Call get_settings.cache_clear() in tests that monkeypatch the environment.
    """
    return Settings()
