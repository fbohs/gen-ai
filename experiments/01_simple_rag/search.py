"""One uniform interface over every search configuration.

A sweep has to run dense-only, each sparse index on its own, and every fusion
of the two, and score them all identically. That only works if the configs are
DATA rather than branches at the call site: `SearchConfig` names a
configuration, `search()` dispatches it, and `enumerate_configs()` lists the
whole set. Adding a sparse model adds rows to the sweep, not code to it.

Three things here are quiet-failure guards rather than conveniences:

- Queries go through the QUERY path of both encoders (dense: encode_query,
  which applies the model's query prompt; sparse: fastembed's query_embed,
  which is asymmetric for BM25). The document path raises nothing on a query
  and just loses recall, so this module has no document method at all.
- A hybrid config prefetches `limit` per branch. Fusion can only rank what the
  branches handed it, so leaving the prefetch at settings.dense_k/sparse_k
  would silently cap a wider post-fusion limit.
- Hits come back in a TOTAL order. Fused scores tie (RRF scores by rank, so
  anti-correlated branches tie exactly), and Qdrant's order within a tie is not
  repeatable between identical calls - which would make every metric computed
  over it non-reproducible. See _stable_order().
- `limit` is a CHUNK count and the thing downstream cares about is a DOCUMENT
  count. They are not the same number - see chunk_limit().
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Protocol, get_args

from qdrant_client import models

from embedding import SPARSE_VECTOR_NAMES
from store import FusionMethod, QdrantStore, SearchHit

logger = logging.getLogger(__name__)

# The sparse vector names that can exist at all - the collection schema side of
# embedding.SPARSE_VECTOR_NAMES. A config naming anything else is a typo, and
# catching it here (without a round trip) keeps the live check for the real
# question: was this vector actually ingested.
KNOWN_SPARSE_NAMES: Final = frozenset(SPARSE_VECTOR_NAMES.values())

_FUSION_NAMES: Final = frozenset(get_args(FusionMethod))

# Both fusion methods, in the order a sweep reports them. RRF fuses by rank and
# never has to reconcile the branches' incomparable score scales; DBSF
# normalizes the raw scores instead. Which one wins is a per-corpus fact, which
# is the entire reason both are swept. A new method added to store.FusionMethod
# must be added here too: this tuple, not the Literal, is what the sweep sees.
FUSIONS: Final[tuple[FusionMethod, ...]] = ("rrf", "dbsf")


class InvalidConfigError(ValueError):
    """The config contradicts itself - it cannot describe a real search."""


class UnavailableConfigError(RuntimeError):
    """The config is valid but this collection cannot serve it: it carries no
    such sparse vector. Sparse names are fixed at creation, so the fix is a
    re-ingest, never a retry."""


class MissingEncoderError(RuntimeError):
    """No loaded encoder can produce a vector this config needs."""


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """One search configuration: which branches run, and how they combine.

    Four shapes exist and `__post_init__` admits no others:

        dense=True                          -> dense only
        sparse="bm25"                       -> that sparse index only
        dense=True, sparse="bm25", fusion=  -> both, fused server-side
        (nothing)                           -> rejected

    `fusion` is therefore set if and only if both branches run: one branch has
    nothing to fuse, and two branches cannot be compared without a rule.
    """

    dense: bool
    sparse: str | None = None
    fusion: FusionMethod | None = None
    # Derived, not supplied: leave it blank. It is the id every result file,
    # per-query record and comparison-table row is keyed by, so a name that
    # misdescribes its config is wrong in a place nobody re-reads. Passing one
    # is allowed only if it matches what the fields say.
    name: str = ""

    def __post_init__(self) -> None:
        if not self.dense and self.sparse is None:
            raise InvalidConfigError(
                "a config must search something: set dense=True, sparse=<name>, or both"
            )
        if self.sparse is not None and self.sparse not in KNOWN_SPARSE_NAMES:
            raise InvalidConfigError(
                f"unknown sparse vector name {self.sparse!r}; known: "
                f"{sorted(KNOWN_SPARSE_NAMES)}. The name is collection schema - "
                f"add it to embedding.SPARSE_VECTOR_NAMES before searching it."
            )
        hybrid = self.dense and self.sparse is not None
        if hybrid and self.fusion is None:
            raise InvalidConfigError(
                f"dense+{self.sparse} needs a fusion method "
                f"{sorted(_FUSION_NAMES)}: the two branches' scores are not on a "
                f"comparable scale, so something has to combine the rankings"
            )
        if not hybrid and self.fusion is not None:
            raise InvalidConfigError(
                f"fusion={self.fusion!r} needs both a dense and a sparse branch "
                f"(got dense={self.dense}, sparse={self.sparse!r}); a single "
                f"branch has nothing to fuse"
            )
        if self.fusion is not None and self.fusion not in _FUSION_NAMES:
            raise InvalidConfigError(
                f"unknown fusion method {self.fusion!r}; known: {sorted(_FUSION_NAMES)}"
            )
        canonical = "+".join(
            part
            for part in ("dense" if self.dense else None, self.sparse, self.fusion)
            if part is not None
        )
        if self.name and self.name != canonical:
            raise InvalidConfigError(
                f"name={self.name!r} does not describe this config ({canonical!r}). "
                f"Leave name blank - it is derived, because results are keyed by it."
            )
        object.__setattr__(self, "name", canonical)

    def __str__(self) -> str:
        return self.name

    @property
    def sparse_names(self) -> tuple[str, ...]:
        """Sparse vectors this config reads; empty for dense-only. The unit the
        availability checks work in, so adding a multi-sparse config later
        (dense+bm25+splade) does not change their shape."""
        return () if self.sparse is None else (self.sparse,)


def enumerate_configs(with_splade: bool = False) -> list[SearchConfig]:
    """The sweep's full config set: 4 by default, 7 with SPLADE.

    PURE - it reads no collection, so it is safe for `--help` text and for
    tests. Whether a config can actually RUN is a different question, answered
    by available_configs() against the live collection: splade configs exist in
    this list the moment the flag is set, whether or not splade was ingested.
    """
    configs = [SearchConfig(dense=True)]
    for name in ("bm25", "splade") if with_splade else ("bm25",):
        configs.append(SearchConfig(dense=False, sparse=name))
        configs.extend(SearchConfig(dense=True, sparse=name, fusion=f) for f in FUSIONS)
    return configs


def parse_config(name: str) -> SearchConfig:
    """Look up a config by its canonical id, for a CLI `--config` argument.

    A lookup rather than a parser: the ids are a closed set, and spelling one
    two ways ("bm25+dense+rrf") would key the same measurement under two names.
    """
    catalogue = {cfg.name: cfg for cfg in enumerate_configs(with_splade=True)}
    try:
        return catalogue[name]
    except KeyError:
        raise InvalidConfigError(
            f"unknown search config {name!r}; valid: {sorted(catalogue)}"
        ) from None


# --- availability: what the LIVE collection can actually serve ---


def collection_sparse_names(store: QdrantStore) -> frozenset[str]:
    """Sparse vector names the collection carries, read from the server.

    Never inferred from settings: `sparse_models` can be edited after an
    ingest, and the question here is what was actually ingested. Proves the
    collection has the INDEX, not that every chunk carries a vector for it -
    `store.upsert` warns about the latter and `store.check` owns completeness.

    One round trip. Names are fixed at creation and cannot be added, so a
    caller is free to hold the result for the life of a sweep.
    """
    info = store.client.get_collection(store.collection_name)
    return frozenset(info.config.params.sparse_vectors or {})


def _require_available(cfg: SearchConfig, available: frozenset[str], collection: str) -> None:
    missing = [name for name in cfg.sparse_names if name not in available]
    if missing:
        raise UnavailableConfigError(
            f"config {cfg.name!r} needs sparse vector(s) {missing}, which "
            f"collection {collection!r} does not carry (it has: "
            f"{sorted(available) or 'none'}). Sparse names are fixed at "
            f"creation - re-ingest with that model configured; they cannot be "
            f"added to an existing collection."
        )


def require_available(cfg: SearchConfig, store: QdrantStore) -> None:
    """Raise unless `store`'s collection carries every sparse vector `cfg` reads."""
    _require_available(cfg, collection_sparse_names(store), store.collection_name)


def available_configs(store: QdrantStore, with_splade: bool = False) -> list[SearchConfig]:
    """enumerate_configs(), verified against the collection in ONE round trip.

    Refuses rather than silently dropping the configs it cannot serve: a
    `--with-splade` sweep over a collection that never got splade vectors would
    otherwise print a 4-row table under a 7-config heading, which is a wrong
    answer rather than a smaller one.
    """
    available = collection_sparse_names(store)
    configs = enumerate_configs(with_splade)
    for cfg in configs:
        _require_available(cfg, available, store.collection_name)
    logger.info(
        "%d search config(s) available on %r: %s",
        len(configs),
        store.collection_name,
        ", ".join(cfg.name for cfg in configs),
    )
    return configs


# --- query encoding, once per query rather than once per config ---


class DenseQueryEncoder(Protocol):
    """The query half of embedding.DenseEncoder. Structural on purpose: this
    module needs one method, and a test must be able to count calls to it
    without loading 2.3GB of weights."""

    def encode_query(self, text: str) -> list[float]: ...


class SparseQueryEncoder(Protocol):
    """The query half of embedding.MultiSparseEncoder. `names` is what makes a
    config's sparse vector checkable locally, before any round trip."""

    @property
    def names(self) -> tuple[str, ...]: ...

    def encode_query(self, text: str) -> dict[str, models.SparseVector]: ...


class QueryEncoders:
    """Both encoders' query paths, memoized per query text.

    A sweep is config-major (all queries, per config), so without this the same
    query text is encoded once per config: 648 FiQA test queries x 7 configs is
    a 7x bill for byte-identical vectors. Keyed by text, so a query list with
    duplicates is also paid for once.

    QUERY PATH ONLY, deliberately. Dense goes through `encode_query` - which
    applies the model's query prompt, a prefix bge ships as an empty string and
    silently drops if you check it for truthiness (see embedding.py). Sparse
    goes through fastembed's `query_embed`, where BM25 is strongly asymmetric:
    documents carry TF weights, a query carries term indices at 1.0. Using the
    document path for a query errors nowhere and just costs recall, so there is
    no document method on this class to reach for.

    Either encoder may be absent (a bm25-only sweep need not load a dense
    model); a config that needs a missing one raises MissingEncoderError.

    Memory: the cache is unbounded by design - it has to outlive the whole
    sweep to be worth anything. One dense vector per distinct query, ~25MB of
    Python floats for 648 x 1024. Call clear() between splits. Not
    thread-safe; a sweep is single-process.
    """

    def __init__(
        self,
        dense: DenseQueryEncoder | None = None,
        sparse: SparseQueryEncoder | None = None,
    ) -> None:
        if dense is None and sparse is None:
            raise MissingEncoderError(
                "QueryEncoders needs at least one of dense= or sparse=; with "
                "neither it cannot encode anything"
            )
        self.dense = dense
        self.sparse = sparse
        self._dense_cache: dict[str, list[float]] = {}
        self._sparse_cache: dict[str, dict[str, models.SparseVector]] = {}
        # Real encoder calls, i.e. cache misses. A sweep logs these; the test
        # that pins "once per unique query" asserts on them.
        self.dense_calls = 0
        self.sparse_calls = 0

    @property
    def sparse_names(self) -> frozenset[str]:
        return frozenset(self.sparse.names) if self.sparse is not None else frozenset()

    def dense_vector(self, text: str) -> list[float]:
        """The query's dense vector. Returned from the cache, so treat it as
        read-only - store.dense_search copies it before sending."""
        if self.dense is None:
            raise MissingEncoderError(
                "this config needs a dense query vector but no dense encoder was supplied"
            )
        cached = self._dense_cache.get(text)
        if cached is None:
            self.dense_calls += 1
            cached = self.dense.encode_query(text)
            self._dense_cache[text] = cached
        return cached

    def sparse_vectors(self, text: str) -> Mapping[str, models.SparseVector]:
        """Every loaded sparse model's query vector, in ONE encoder call.

        MultiSparseEncoder.encode_query encodes all of its models together, so
        a bm25-only config on a bm25+splade encoder pays SPLADE's query
        encoding too - ONNX on CPU, the slowest stage in this pipeline. That is
        the right trade for a sweep (the splade configs need it anyway, and it
        is paid once per query instead of once per config) and irrelevant for
        an interactive query. A bm25-only run should simply not load SPLADE.
        """
        if self.sparse is None:
            raise MissingEncoderError(
                "this config needs a sparse query vector but no sparse encoder was supplied"
            )
        cached = self._sparse_cache.get(text)
        if cached is None:
            self.sparse_calls += 1
            cached = self.sparse.encode_query(text)
            self._sparse_cache[text] = cached
        return cached

    def sparse_vector(self, name: str, text: str) -> models.SparseVector:
        vectors = self.sparse_vectors(text)
        try:
            return vectors[name]
        except KeyError:
            raise MissingEncoderError(
                f"no loaded sparse encoder produces vector {name!r} (loaded: "
                f"{sorted(vectors)}); it is configured by settings.sparse_models"
            ) from None

    @property
    def cached_queries(self) -> int:
        """Distinct query texts held, for a sweep's log line."""
        return len(self._dense_cache.keys() | self._sparse_cache.keys())

    def clear(self) -> None:
        self._dense_cache.clear()
        self._sparse_cache.clear()


# --- over-retrieval ---


def chunk_limit(doc_k: int, over_retrieval: int) -> int:
    """How many CHUNKS to retrieve when `doc_k` DOCUMENTS are wanted.

    Search returns chunks; qrels judge documents, and task 9 aggregates a
    document's chunks into one score. Several chunks of the SAME document can
    occupy several of the top slots and then collapse into a single document,
    so asking for k chunks can yield fewer than k documents - which truncates
    the document ranking and under-reports recall@k and nDCG@k with no symptom
    other than a slightly low number.

    Over-fetching k * over_retrieval chunks makes that collapse harmless: it
    costs one wider query and no extra embedding.

    No default on this argument: settings.over_retrieval is the single place
    that multiplier lives, and a caller who forgets it should fail rather than
    quietly measure a different depth.

    On FiQA this will rarely bite - ~95% of documents are a single chunk, so k
    chunks are usually k documents - but "rarely" is not "never", and it has to
    be right for the next corpus.
    """
    if doc_k < 1:
        raise ValueError(f"doc_k={doc_k} must be >= 1")
    if over_retrieval < 1:
        raise ValueError(
            f"over_retrieval={over_retrieval} must be >= 1; fetching fewer "
            f"chunks than documents wanted can only lose documents"
        )
    return doc_k * over_retrieval


# --- dispatch ---


def _stable_order(hits: list[SearchHit]) -> list[SearchHit]:
    """Re-sort hits into a TOTAL order: score descending, then doc_id,
    chunk_index, point id.

    Qdrant's order within a group of equal scores is not repeatable. Measured
    on a 6-document collection whose dense and sparse rankings are exact
    reverses (so RRF, which scores by rank alone, ties every doc with its
    mirror), three identical calls:

        ['doc-5','doc-0','doc-1','doc-4','doc-2','doc-3']  [.6429 .6429 .5 .5 .45 .45]
        ['doc-5','doc-0','doc-1','doc-4','doc-3','doc-2']  <- same scores, pair swapped
        ['doc-5','doc-0','doc-1','doc-4','doc-3','doc-2']

    Left alone, that makes the whole pipeline non-reproducible: a tie
    straddling position k moves recall@k and nDCG@k between two runs of the
    same sweep over the same collection, which is indistinguishable from a real
    difference and impossible to bisect. Ordering ties by an arbitrary but
    FIXED rule loses nothing - the server's order was arbitrary too, just not
    fixed.

    The key is total, not merely stable: (doc_id, chunk_index) identifies a
    chunk uniquely (store.point_id derives the id from exactly that pair), and
    the point id is appended so even a hit whose payload is missing both -
    SearchHit.from_scored_point falls back to "" and -1 - cannot tie with
    another. Nothing here depends on the incoming order, so a caller gets the
    same list whatever the server sent.

    Applied to every config, not just the fusions: ties are rarer in a single
    branch but identical scores are possible there too, and a determinism
    guarantee with an exception in it is not one.
    """
    return sorted(hits, key=lambda h: (-h.score, h.doc_id, h.chunk_index, h.id))


def search(
    store: QdrantStore,
    encoders: QueryEncoders,
    query: str,
    cfg: SearchConfig,
    limit: int,
    query_filter: models.Filter | None = None,
) -> list[SearchHit]:
    """Run `query` under `cfg`, returning CHUNK-level hits in score order.

    The order is TOTAL and does not depend on what the server sent - ties are
    broken by (doc_id, chunk_index, id), so two identical calls return an
    identical list and a metric computed over it is reproducible. See
    _stable_order() for the measurement that makes this necessary.

    `limit` is a chunk count and has no default on purpose: the number
    downstream cares about is a document k, and conflating the two is the
    silent truncation chunk_limit() exists to prevent. A default here would
    quietly decide the depth every metric is computed at.

    cfg's sparse vector is checked against the ENCODER here - free, local, and
    it catches the mistake before a round trip. The authoritative check is
    against the collection and lives in available_configs() /
    require_available(), which a sweep calls once instead of once per query.
    """
    if limit < 1:
        raise ValueError(f"limit={limit} must be >= 1")
    unavailable = [name for name in cfg.sparse_names if name not in encoders.sparse_names]
    if unavailable:
        raise MissingEncoderError(
            f"config {cfg.name!r} needs sparse vector(s) {unavailable}; loaded "
            f"encoders produce {sorted(encoders.sparse_names) or 'none'}"
        )

    # The three shapes __post_init__ admits, in the order that narrows cleanly.
    # One return, so no branch can skip the ordering below.
    if cfg.sparse is None:
        hits = store.dense_search(
            encoders.dense_vector(query), limit=limit, query_filter=query_filter
        )
    else:
        sparse_vector = encoders.sparse_vector(cfg.sparse, query)
        if cfg.fusion is None:
            hits = store.sparse_search(
                cfg.sparse, sparse_vector, limit=limit, query_filter=query_filter
            )
        else:
            hits = store.hybrid_search(
                encoders.dense_vector(query),
                {cfg.sparse: sparse_vector},
                limit=limit,
                # Each branch prefetches `limit` of its own. Fusion can only
                # rank what the branches retrieved, so a prefetch narrower than
                # the post-fusion limit silently caps the candidate pool - and
                # store.hybrid_search would otherwise default these to
                # settings.dense_k/sparse_k, which has nothing to do with the
                # limit asked for here. Equal per-branch depth also keeps the
                # ablation fair: dense-only, sparse-only and the fusions all
                # see the same number of candidates per branch.
                dense_k=limit,
                sparse_k=limit,
                fusion=cfg.fusion,
                query_filter=query_filter,
            )
    return _stable_order(hits)
