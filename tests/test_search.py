"""Search configs and dispatch. Pure checks run anywhere; the rest run against
a LIVE Qdrant on throwaway collections prefixed `_t8_`.

Run with: uv run pytest tests/test_search.py -v
Skip the live half with: uv run pytest -m "not integration"

Same throwaway discipline as tests/test_store_live.py: one collection per test,
named `_t8_<test>_<run>` with a per-run suffix, dropped at teardown, and ONLY
if this process created it. A pre-existing name is a hard failure, never
something to clear - deleting data to make a test pass is how a real collection
gets erased by a mistyped name. KEEP_TEST_COLLECTIONS=1 keeps them.

No model is loaded anywhere here. Dense vectors are 8-dim by hand and sparse
vectors are hand-built term weights, which is what makes the ranking
assertions exact rather than approximate - the point is that the BRANCHES are
distinct and that fusion really fuses, not that bge-m3 is good.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from dataclasses import FrozenInstanceError
from itertools import pairwise
from typing import Any

import pytest
from qdrant_client import QdrantClient, models

from config import Settings
from search import (
    FUSIONS,
    InvalidConfigError,
    MissingEncoderError,
    QueryEncoders,
    SearchConfig,
    UnavailableConfigError,
    _stable_order,
    available_configs,
    chunk_limit,
    collection_sparse_names,
    enumerate_configs,
    parse_config,
    require_available,
    search,
)
from store import ChunkPoint, Manifest, QdrantStore, SearchHit

SPLADE = "prithivida/Splade_PP_en_v1"
PREFIX = "_t8_"
RUN = uuid.uuid4().hex[:8]

DIM = 8
# Six single-chunk documents, so a chunk ranking IS a document ranking here and
# the orderings below are unambiguous.
DOCS = tuple(f"doc-{i}" for i in range(6))

# Query vectors. The dense one points along axis 0; the sparse one carries the
# three terms every document shares, at weight 1.0 - which is exactly what
# fastembed's BM25 query_embed emits (term indices at 1.0, IDF left to Qdrant).
DENSE_QUERY = [1.0] + [0.0] * (DIM - 1)
SPARSE_QUERY = models.SparseVector(indices=[1, 2, 3], values=[1.0, 1.0, 1.0])


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "sparse_models": ["Qdrant/bm25", SPLADE],
        "dense_model": "test/tiny",
        "dense_dim": DIM,
    }
    base.update(overrides)
    return Settings(**base)


def _dense_vector(i: int) -> list[float]:
    """cosine(DENSE_QUERY, v) = 1/sqrt(1 + (0.3i)^2): strictly decreasing in i,
    so the dense ranking is doc-0 .. doc-5."""
    return [1.0, 0.3 * i] + [0.0] * (DIM - 2)


def _sparse_vector(i: int) -> models.SparseVector:
    """Same three terms for every document, weight i+1: the sparse score is
    IDF (uniform, since every document has every term) x weight, so the sparse
    ranking is doc-5 .. doc-0 - the exact reverse of the dense one."""
    return models.SparseVector(indices=[1, 2, 3], values=[float(i + 1)] * 3)


def _points() -> list[ChunkPoint]:
    return [
        ChunkPoint(
            doc_id=doc_id,
            chunk_index=0,
            text=f"{doc_id} chunk 0",
            dense=_dense_vector(i),
            sparse={"bm25": _sparse_vector(i), "splade": _sparse_vector(i)},
        )
        for i, doc_id in enumerate(DOCS)
    ]


def _manifest(settings: Settings | None = None, **overrides: Any) -> Manifest:
    fields: dict[str, Any] = {
        "corpus_fingerprint": "fingerprint-v1",
        "doc_count": len(DOCS),
        "expected_chunks": len(DOCS),
        "dense_revision": "revision-v1",
    }
    fields.update(overrides)
    return Manifest.from_settings(settings or _settings(), **fields)


class FakeDense:
    """One fixed vector, and a record of every call - which is how the cache's
    promise ("once per unique query") becomes testable without a model."""

    def __init__(self, vector: list[float] | None = None) -> None:
        self.vector = list(DENSE_QUERY if vector is None else vector)
        self.calls: list[str] = []

    def encode_query(self, text: str) -> list[float]:
        self.calls.append(text)
        return list(self.vector)


class FakeSparse:
    """Stands in for MultiSparseEncoder: one vector per configured name, and a
    call log. `names` decides which configs are even dispatchable."""

    def __init__(self, names: tuple[str, ...] = ("bm25", "splade")) -> None:
        self.vectors = {name: SPARSE_QUERY for name in names}
        self.calls: list[str] = []

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.vectors)

    def encode_query(self, text: str) -> dict[str, models.SparseVector]:
        self.calls.append(text)
        return dict(self.vectors)


# --- pure: no Qdrant, no models ---


class TestSearchConfig:
    def test_the_name_is_derived_from_the_fields(self) -> None:
        assert SearchConfig(dense=True).name == "dense"
        assert SearchConfig(dense=False, sparse="bm25").name == "bm25"
        assert SearchConfig(dense=True, sparse="bm25", fusion="rrf").name == "dense+bm25+rrf"
        assert SearchConfig(dense=True, sparse="splade", fusion="dbsf").name == "dense+splade+dbsf"

    def test_a_name_that_misdescribes_the_config_is_refused(self) -> None:
        """Results are keyed by the name, so a wrong one is wrong in a file
        nobody re-reads."""
        SearchConfig(dense=True, name="dense")  # matching is fine
        with pytest.raises(InvalidConfigError, match="does not describe"):
            SearchConfig(dense=True, name="dense+bm25+rrf")

    def test_fusion_without_a_sparse_branch_is_rejected(self) -> None:
        with pytest.raises(InvalidConfigError, match="needs both a dense and a sparse"):
            SearchConfig(dense=True, fusion="rrf")

    def test_fusion_without_a_dense_branch_is_rejected(self) -> None:
        with pytest.raises(InvalidConfigError, match="needs both a dense and a sparse"):
            SearchConfig(dense=False, sparse="bm25", fusion="rrf")

    def test_dense_plus_sparse_without_fusion_is_rejected(self) -> None:
        with pytest.raises(InvalidConfigError, match="needs a fusion method"):
            SearchConfig(dense=True, sparse="bm25")

    def test_a_config_must_search_something(self) -> None:
        with pytest.raises(InvalidConfigError, match="must search something"):
            SearchConfig(dense=False)

    def test_an_unknown_sparse_name_is_rejected_without_a_round_trip(self) -> None:
        with pytest.raises(InvalidConfigError, match="unknown sparse vector name"):
            SearchConfig(dense=False, sparse="bm52")

    def test_it_is_frozen(self) -> None:
        cfg = SearchConfig(dense=True)
        with pytest.raises(FrozenInstanceError):
            cfg.dense = False  # type: ignore[misc]


class TestEnumerateConfigs:
    def test_four_by_default(self) -> None:
        names = [cfg.name for cfg in enumerate_configs()]
        assert names == ["dense", "bm25", "dense+bm25+rrf", "dense+bm25+dbsf"]

    def test_seven_with_splade(self) -> None:
        names = [cfg.name for cfg in enumerate_configs(with_splade=True)]
        assert names == [
            "dense",
            "bm25",
            "dense+bm25+rrf",
            "dense+bm25+dbsf",
            "splade",
            "dense+splade+rrf",
            "dense+splade+dbsf",
        ]

    def test_every_fusion_method_is_swept(self) -> None:
        """FUSIONS, not the Literal, is what the sweep sees - a method added to
        store.FusionMethod and not here would never be measured."""
        fused = [cfg.fusion for cfg in enumerate_configs() if cfg.fusion is not None]
        assert sorted(set(fused)) == sorted(FUSIONS)

    def test_names_are_unique(self) -> None:
        names = [cfg.name for cfg in enumerate_configs(with_splade=True)]
        assert len(set(names)) == len(names)

    def test_parse_config_round_trips_every_name(self) -> None:
        for cfg in enumerate_configs(with_splade=True):
            assert parse_config(cfg.name) == cfg

    def test_parse_config_refuses_an_unknown_name(self) -> None:
        with pytest.raises(InvalidConfigError, match="unknown search config"):
            parse_config("bm25+dense+rrf")


class TestChunkLimit:
    def test_it_multiplies_the_document_k(self) -> None:
        assert chunk_limit(10, 4) == 40

    def test_a_multiplier_of_one_is_the_identity(self) -> None:
        assert chunk_limit(10, 1) == 10

    def test_under_fetching_is_refused(self) -> None:
        with pytest.raises(ValueError, match="must be >= 1"):
            chunk_limit(10, 0)
        with pytest.raises(ValueError, match="doc_k=0"):
            chunk_limit(0, 4)

    def test_the_configured_default_stays_in_the_documented_range(self) -> None:
        assert 3 <= Settings().over_retrieval <= 5

    def test_it_is_absent_from_the_ingest_config(self) -> None:
        """A query-time knob in config_hash would mean retuning it invalidates
        a 51-minute ingest."""
        assert "over_retrieval" not in Settings().ingest_config()


class TestQueryEncoderCaching:
    def test_a_repeated_query_is_encoded_once_per_encoder(self) -> None:
        dense, sparse = FakeDense(), FakeSparse()
        encoders = QueryEncoders(dense=dense, sparse=sparse)
        for _ in range(3):
            encoders.dense_vector("what is a 401k")
            encoders.sparse_vector("bm25", "what is a 401k")
            encoders.sparse_vector("splade", "what is a 401k")
        assert dense.calls == ["what is a 401k"]
        assert sparse.calls == ["what is a 401k"]  # both names, one call
        assert (encoders.dense_calls, encoders.sparse_calls) == (1, 1)
        assert encoders.cached_queries == 1

    def test_distinct_queries_are_each_encoded(self) -> None:
        dense = FakeDense()
        encoders = QueryEncoders(dense=dense)
        encoders.dense_vector("a")
        encoders.dense_vector("b")
        assert dense.calls == ["a", "b"]

    def test_clear_releases_the_cache(self) -> None:
        dense = FakeDense()
        encoders = QueryEncoders(dense=dense)
        encoders.dense_vector("a")
        encoders.clear()
        encoders.dense_vector("a")
        assert dense.calls == ["a", "a"]
        assert encoders.cached_queries == 1

    def test_a_missing_encoder_is_named(self) -> None:
        sparse_only = QueryEncoders(sparse=FakeSparse())
        with pytest.raises(MissingEncoderError, match="no dense encoder"):
            sparse_only.dense_vector("a")

        dense_only = QueryEncoders(dense=FakeDense())
        with pytest.raises(MissingEncoderError, match="no sparse encoder"):
            dense_only.sparse_vectors("a")

        bm25_only = QueryEncoders(sparse=FakeSparse(names=("bm25",)))
        with pytest.raises(MissingEncoderError, match="produces vector 'splade'"):
            bm25_only.sparse_vector("splade", "a")

    def test_no_encoders_at_all_is_refused(self) -> None:
        with pytest.raises(MissingEncoderError, match="at least one"):
            QueryEncoders()


class TestStableOrder:
    """The tie-break key has to be TOTAL, not merely stable - a stable sort
    over a non-total key preserves the arrival order, which is the
    nondeterminism being fixed."""

    @staticmethod
    def _hits(rows: list[tuple[float, str, int]]) -> list[SearchHit]:
        return [
            SearchHit(id=f"id-{i}", score=score, text="", doc_id=doc, chunk_index=chunk, payload={})
            for i, (score, doc, chunk) in enumerate(rows)
        ]

    def test_reversing_the_input_does_not_change_the_output(self) -> None:
        # Row 4 carries neither doc_id nor chunk_index, the fallback
        # SearchHit.from_scored_point uses for a payload-less point: it must
        # still land in a fixed place rather than tie with anything.
        hits = self._hits(
            [(1.0, "doc-b", 0), (1.0, "doc-a", 1), (1.0, "doc-a", 0), (0.5, "", -1), (1.0, "", -1)]
        )
        assert _stable_order(hits) == _stable_order(list(reversed(hits)))
        assert [h.id for h in _stable_order(hits)] == ["id-4", "id-2", "id-1", "id-0", "id-3"]

    def test_score_still_dominates(self) -> None:
        hits = self._hits([(0.1, "doc-a", 0), (0.9, "doc-z", 0), (0.5, "doc-m", 0)])
        assert [h.score for h in _stable_order(hits)] == [0.9, 0.5, 0.1]

    def test_chunks_of_one_document_order_by_chunk_index(self) -> None:
        hits = self._hits([(1.0, "doc-a", 7), (1.0, "doc-a", 2)])
        assert [h.chunk_index for h in _stable_order(hits)] == [2, 7]

    def test_it_reorders_rather_than_filters(self) -> None:
        hits = self._hits([(1.0, "doc-a", 0), (1.0, "doc-a", 0), (1.0, "doc-b", 0)])
        assert len(_stable_order(hits)) == 3


# --- live: against a real collection ---


@pytest.fixture(scope="module")
def client() -> QdrantClient:
    settings = Settings()
    client = QdrantClient(url=settings.qdrant_url, timeout=int(settings.qdrant_timeout))
    try:
        client.get_collections()
    except Exception as exc:  # pragma: no cover - the whole class is skipped
        pytest.skip(f"no live Qdrant at {settings.qdrant_url}: {exc}")
    return client


@pytest.mark.integration
class TestLive:
    @pytest.fixture
    def store(self, request: pytest.FixtureRequest, client: QdrantClient) -> Iterator[QdrantStore]:
        name = f"{PREFIX}{request.node.name[5:][:28]}_{RUN}".lower()
        store = QdrantStore(settings=_settings(), client=client, collection_name=name)
        if store.exists():
            pytest.fail(f"{name!r} already exists; drop it by hand before re-running")

        yield store

        if not store.exists():
            return
        if os.environ.get("KEEP_TEST_COLLECTIONS"):
            print(f"\n[kept] {store.collection_name} ({store.count()} points)")
            return
        assert store.collection_name.startswith(PREFIX)  # belt and braces
        store.drop_collection()

    @pytest.fixture
    def populated(self, store: QdrantStore) -> QdrantStore:
        store.ensure_collection(_manifest())
        store.upsert(_points())
        store.mark_complete()
        return store

    @pytest.fixture
    def encoders(self) -> QueryEncoders:
        return QueryEncoders(dense=FakeDense(), sparse=FakeSparse())

    def test_every_config_returns_hits(
        self, populated: QdrantStore, encoders: QueryEncoders
    ) -> None:
        configs = available_configs(populated, with_splade=True)
        assert len(configs) == 7
        for cfg in configs:
            hits = search(populated, encoders, "a query", cfg, limit=3)
            assert len(hits) == 3, cfg.name
            assert all(h.doc_id for h in hits), cfg.name
            assert all(h.text for h in hits), cfg.name

    def test_dense_and_bm25_rank_differently(
        self, populated: QdrantStore, encoders: QueryEncoders
    ) -> None:
        """The branches are really distinct, not one path with a flag: the
        fixtures are built so the two orderings are exact reverses."""
        dense = [h.doc_id for h in search(populated, encoders, "q", parse_config("dense"), 6)]
        bm25 = [h.doc_id for h in search(populated, encoders, "q", parse_config("bm25"), 6)]
        assert dense == list(DOCS)
        assert bm25 == list(reversed(DOCS))

    def test_fused_ties_come_back_in_a_fixed_order(
        self, populated: QdrantStore, encoders: QueryEncoders
    ) -> None:
        """RRF scores by rank alone, so the reversed branches tie every
        document with its mirror (three pairs here). Qdrant's order inside a
        tie is not repeatable between identical calls, which would make every
        metric computed over it non-reproducible - search() therefore imposes a
        total order.

        Pins the INVARIANT, not Qdrant's RRF constants: equal scores come back
        with doc_ids ascending, and repeated calls agree.
        """
        cfg = parse_config("dense+bm25+rrf")
        runs = [search(populated, encoders, "q", cfg, limit=6) for _ in range(5)]
        orders = {tuple(h.doc_id for h in hits) for hits in runs}
        assert len(orders) == 1, f"order varies between identical calls: {orders}"

        hits = runs[0]
        # The fixture must actually produce ties, or this proves nothing.
        assert len({h.score for h in hits}) < len(hits)
        for earlier, later in pairwise(hits):
            assert (-earlier.score, earlier.doc_id) < (-later.score, later.doc_id)

    def test_rrf_and_dbsf_order_the_same_candidates_differently(
        self, populated: QdrantStore, encoders: QueryEncoders
    ) -> None:
        """Both fuse the identical two branches over the identical six
        candidates, so any difference is the fusion rule itself: RRF sees only
        ranks (and with exactly reversed branches it favours the extremes),
        DBSF normalizes the raw scores and sees the margins."""
        rrf = [
            h.doc_id for h in search(populated, encoders, "q", parse_config("dense+bm25+rrf"), 6)
        ]
        dbsf = [
            h.doc_id for h in search(populated, encoders, "q", parse_config("dense+bm25+dbsf"), 6)
        ]
        assert set(rrf) == set(dbsf) == set(DOCS)
        assert rrf != dbsf

    def test_hybrid_prefetch_is_not_capped_by_the_configured_k(
        self, client: QdrantClient, store: QdrantStore, encoders: QueryEncoders
    ) -> None:
        """Fusion can only rank what the branches retrieved. With dense_k and
        sparse_k at 2, a prefetch left to settings would hand fusion 2
        candidates and return 2 hits for a limit of 6."""
        narrow = _settings(dense_k=2, sparse_k=2, rerank_top_n=4, final_k=2)
        store.ensure_collection(_manifest())
        store.upsert(_points())
        tight = QdrantStore(settings=narrow, client=client, collection_name=store.collection_name)
        hits = search(tight, encoders, "q", parse_config("dense+bm25+rrf"), limit=6)
        assert len(hits) == 6

    def test_limit_is_honoured_by_every_branch(
        self, populated: QdrantStore, encoders: QueryEncoders
    ) -> None:
        for cfg in enumerate_configs(with_splade=True):
            assert len(search(populated, encoders, "q", cfg, limit=2)) == 2, cfg.name
        with pytest.raises(ValueError, match="limit=0"):
            search(populated, encoders, "q", parse_config("dense"), limit=0)

    def test_splade_configs_are_refused_when_splade_was_not_ingested(
        self, client: QdrantClient, store: QdrantStore
    ) -> None:
        """The collection is the authority, not settings: sparse names are
        fixed at creation, so a bm25-only ingest can never serve splade."""
        bm25_only = QdrantStore(
            settings=_settings(sparse_models=["Qdrant/bm25"]),
            client=client,
            collection_name=store.collection_name,
        )
        bm25_only.ensure_collection(_manifest(bm25_only.settings))

        assert collection_sparse_names(bm25_only) == frozenset({"bm25"})
        assert len(available_configs(bm25_only)) == 4
        with pytest.raises(UnavailableConfigError, match=r"\['splade'\]"):
            available_configs(bm25_only, with_splade=True)
        with pytest.raises(UnavailableConfigError, match="fixed at creation"):
            require_available(parse_config("splade"), bm25_only)

    def test_a_config_the_encoder_cannot_serve_is_refused_before_the_query(
        self, populated: QdrantStore
    ) -> None:
        bm25_only = QueryEncoders(dense=FakeDense(), sparse=FakeSparse(names=("bm25",)))
        with pytest.raises(MissingEncoderError, match=r"needs sparse vector\(s\) \['splade'\]"):
            search(populated, bm25_only, "q", parse_config("splade"), limit=3)

    def test_query_embeddings_are_encoded_once_per_query_across_configs(
        self, populated: QdrantStore
    ) -> None:
        """The sweep payoff: 648 queries x 7 configs must cost 648 encodings
        per encoder, not 4,536."""
        dense, sparse = FakeDense(), FakeSparse()
        encoders = QueryEncoders(dense=dense, sparse=sparse)
        queries = ["what is a 401k", "how do bonds work", "what is a 401k"]
        configs = available_configs(populated, with_splade=True)
        for cfg in configs:
            for query in queries:
                search(populated, encoders, query, cfg, limit=3)

        unique = len(set(queries))
        assert (encoders.dense_calls, encoders.sparse_calls) == (unique, unique)
        assert len(dense.calls) == unique
        assert len(sparse.calls) == unique
        assert encoders.cached_queries == unique

    def test_a_filter_narrows_every_config(
        self, populated: QdrantStore, encoders: QueryEncoders
    ) -> None:
        only = models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value="doc-3"))]
        )
        for cfg in enumerate_configs(with_splade=True):
            hits = search(populated, encoders, "q", cfg, limit=6, query_filter=only)
            assert {h.doc_id for h in hits} == {"doc-3"}, cfg.name
