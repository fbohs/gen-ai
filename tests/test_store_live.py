"""Store against a LIVE Qdrant, on throwaway collections prefixed `_t6_`.

Run with: uv run pytest tests/test_store_live.py -v
Skip with: uv run pytest -m "not integration"

Each test gets its own collection, named `_t6_<test>_<run>` with a per-run
suffix, so a re-run never collides with - or silently reuses - a previous run's
leftovers. Each is dropped at teardown, and ONLY the one that test created in
this process: nothing here deletes a collection it did not make, and a
pre-existing name is a hard failure rather than something to clear.

Set KEEP_TEST_COLLECTIONS=1 to keep them for inspection after a failure. The
name is deliberately unprefixed - a GENAI_* var that is not a Settings field is
rejected by config._reject_unknown_settings and would fail every test.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from qdrant_client import QdrantClient, models

from config import Settings
from store import (
    CheckState,
    ChunkPoint,
    CollectionMismatchError,
    IncompleteIngestError,
    Manifest,
    ManifestError,
    ManifestMismatchError,
    QdrantStore,
    sparse_model_ids,
)

pytestmark = pytest.mark.integration

SPLADE = "prithivida/Splade_PP_en_v1"
PREFIX = "_t6_"
# One suffix per pytest process, shared by every collection the run creates.
RUN = uuid.uuid4().hex[:8]

DIM = 8
DOCS = ("doc-a", "doc-b", "doc-c")
CHUNKS_PER_DOC = 2
EXPECTED_CHUNKS = len(DOCS) * CHUNKS_PER_DOC


def _settings(**overrides: Any) -> Settings:
    """Two sparse models and a tiny dense dim, so the schema under test is the
    multi-sparse one and no real model has to be loaded."""
    base: dict[str, Any] = {
        "sparse_models": ["Qdrant/bm25", SPLADE],
        "dense_model": "test/tiny",
        "dense_dim": DIM,
    }
    base.update(overrides)
    return Settings(**base)


@pytest.fixture(scope="module")
def client() -> QdrantClient:
    settings = Settings()
    client = QdrantClient(url=settings.qdrant_url, timeout=int(settings.qdrant_timeout))
    try:
        client.get_collections()
    except Exception as exc:  # pragma: no cover - the whole module is skipped
        pytest.skip(f"no live Qdrant at {settings.qdrant_url}: {exc}")
    return client


@pytest.fixture
def store(request: pytest.FixtureRequest, client: QdrantClient) -> Iterator[QdrantStore]:
    """A store bound to a fresh `_t6_<test>_<run>` collection, dropped after.

    Refuses to run against a pre-existing collection rather than clearing it:
    deleting data to make a test pass is how a real collection gets erased by
    a mistyped name. Teardown therefore only ever drops what this fixture
    itself created, in this process, under the throwaway prefix.
    """
    name = f"{PREFIX}{request.node.name[5:][:28]}_{RUN}".lower()
    store = QdrantStore(settings=_settings(), client=client, collection_name=name)
    if store.exists():
        pytest.fail(f"{name!r} already exists; drop it by hand before re-running")

    yield store

    if not store.exists():
        return  # the test never got as far as creating it
    if os.environ.get("KEEP_TEST_COLLECTIONS"):
        print(f"\n[kept] {store.collection_name} ({store.count()} points)")
        return
    assert store.collection_name.startswith(PREFIX)  # belt and braces
    store.drop_collection()


def _manifest(settings: Settings | None = None, **overrides: Any) -> Manifest:
    fields: dict[str, Any] = {
        "corpus_fingerprint": "fingerprint-v1",
        "doc_count": len(DOCS),
        "expected_chunks": EXPECTED_CHUNKS,
        # Pinned: the real value depends on what this machine has cached, and
        # these collections hold no real vectors anyway.
        "dense_revision": "revision-v1",
    }
    fields.update(overrides)
    return Manifest.from_settings(settings or _settings(), **fields)


def _points(docs: tuple[str, ...] = DOCS) -> list[ChunkPoint]:
    sparse = models.SparseVector(indices=[1, 7], values=[0.5, 1.5])
    return [
        ChunkPoint(
            doc_id=doc_id,
            chunk_index=i,
            text=f"{doc_id} chunk {i}",
            dense=[0.1 * (i + 1)] * DIM,
            sparse={"bm25": sparse, "splade": sparse},
        )
        for doc_id in docs
        for i in range(CHUNKS_PER_DOC)
    ]


class TestCollectionSchema:
    def test_dense_plus_two_named_sparse_vectors(self, store: QdrantStore) -> None:
        assert store.ensure_collection(_manifest()) is True
        info = store.client.get_collection(store.collection_name)

        vectors = info.config.params.vectors
        assert isinstance(vectors, dict)
        assert vectors["dense"].size == DIM
        assert vectors["dense"].distance == models.Distance.COSINE

        sparse = info.config.params.sparse_vectors or {}
        assert sorted(sparse) == ["bm25", "splade"]
        # The finding this task consumes from task 5: the two models need
        # DIFFERENT modifiers, and copying bm25's to splade is silently wrong.
        assert sparse["bm25"].modifier == models.Modifier.IDF
        assert sparse["splade"].modifier == models.Modifier.NONE

        indexes = info.payload_schema
        assert indexes["doc_id"].data_type == models.PayloadSchemaType.KEYWORD
        assert indexes["chunk_index"].data_type == models.PayloadSchemaType.INTEGER

    def test_second_call_verifies_instead_of_recreating(self, store: QdrantStore) -> None:
        store.ensure_collection(_manifest())
        assert store.ensure_collection() is False

    def test_dim_mismatch_is_refused(self, store: QdrantStore) -> None:
        store.ensure_collection(_manifest())
        lying = QdrantStore(
            settings=_settings(dense_dim=DIM * 2),
            client=store.client,
            collection_name=store.collection_name,
        )
        with pytest.raises(CollectionMismatchError, match="has dim"):
            lying.ensure_collection()

    def test_a_missing_sparse_vector_is_refused(self, store: QdrantStore) -> None:
        """A collection created bm25-only cannot serve a splade config: the
        name is schema and cannot be added after creation."""
        bm25_only = QdrantStore(
            settings=_settings(sparse_models=["Qdrant/bm25"]),
            client=store.client,
            collection_name=store.collection_name,
        )
        bm25_only.ensure_collection(_manifest(bm25_only.settings))
        with pytest.raises(CollectionMismatchError, match=r"no sparse vector\(s\) \['splade'\]"):
            store.ensure_collection()


class TestManifestStorage:
    def test_round_trips_through_collection_metadata(self, store: QdrantStore) -> None:
        written = _manifest()
        store.ensure_collection(written)
        read = store.read_manifest()
        assert read is not None
        # updated_at is stamped on write; everything else must survive verbatim.
        assert read.comparable() == written.comparable()
        assert read.status == "ingesting"
        assert read.sparse_models == sparse_model_ids(store.settings)
        assert read.chunker.size == store.settings.chunk_size
        assert read.chunker.impl

    def test_written_at_creation_so_no_window_without_one(self, store: QdrantStore) -> None:
        store.ensure_collection(_manifest())
        assert store.read_manifest() is not None

    def test_status_flips_to_complete_only_once_the_chunks_are_there(
        self, store: QdrantStore
    ) -> None:
        store.ensure_collection(_manifest())
        with pytest.raises(IncompleteIngestError, match="refusing to mark"):
            store.mark_complete()
        assert store.read_manifest() is not None
        assert store.read_manifest().status == "ingesting"  # type: ignore[union-attr]

        store.upsert(_points())
        completed = store.mark_complete()
        assert completed.status == "complete"
        assert store.read_manifest().status == "complete"  # type: ignore[union-attr]

    def test_a_write_replaces_rather_than_merges(self, store: QdrantStore) -> None:
        """One metadata key holds the whole manifest, so a field that a schema
        change drops cannot survive as a stale leftover."""
        store.ensure_collection(_manifest())
        store.client.update_collection(
            collection_name=store.collection_name,
            metadata={"manifest": {**_manifest().model_dump(), "obsolete_field": "x"}},
        )
        raw: dict[str, Any] = store._metadata()["manifest"]
        assert "obsolete_field" in raw  # the stale state we must be able to clear

        store.write_manifest(_manifest())
        assert "obsolete_field" not in store._metadata()["manifest"]

    def test_an_unreadable_manifest_fails_loudly(self, store: QdrantStore) -> None:
        store.ensure_collection(_manifest())
        store.client.update_collection(
            collection_name=store.collection_name,
            metadata={"manifest": {"schema_version": 99}},
        )
        with pytest.raises(ManifestError, match="schema version 99"):
            store.read_manifest()


class TestCheck:
    def test_missing_when_the_collection_does_not_exist(self, store: QdrantStore) -> None:
        result = store.check(_manifest())
        assert result.state is CheckState.MISSING
        assert result.points == 0
        assert result.manifest is None

    def test_incomplete_while_status_says_ingesting(self, store: QdrantStore) -> None:
        store.ensure_collection(_manifest())
        store.upsert(_points(DOCS[:1]))
        result = store.check(_manifest())
        assert result.state is CheckState.INCOMPLETE
        assert result.points == CHUNKS_PER_DOC  # n_done, for the resume

    def test_incomplete_even_with_every_chunk_until_status_flips(self, store: QdrantStore) -> None:
        """A killed process provably leaves "ingesting", so status is the
        primary signal - not the count."""
        store.ensure_collection(_manifest())
        store.upsert(_points())
        assert store.count() == EXPECTED_CHUNKS
        assert store.check(_manifest()).state is CheckState.INCOMPLETE

    def test_complete_after_the_flip(self, store: QdrantStore) -> None:
        store.ensure_collection(_manifest())
        store.upsert(_points())
        store.mark_complete()
        result = store.check(_manifest())
        assert result.state is CheckState.COMPLETE
        assert result.points == EXPECTED_CHUNKS
        assert result.corpus_verified is True

    def test_complete_but_short_reads_as_incomplete(self, store: QdrantStore) -> None:
        """Belt and braces: status can lie if points were deleted underneath
        it, or if something wrote "complete" early."""
        store.ensure_collection(_manifest())
        store.upsert(_points())
        store.mark_complete()
        store.delete_doc(DOCS[0])
        result = store.check(_manifest())
        assert result.state is CheckState.INCOMPLETE
        assert result.points == EXPECTED_CHUNKS - CHUNKS_PER_DOC

    def test_mismatch_raises_naming_the_changed_field(self, store: QdrantStore) -> None:
        store.ensure_collection(_manifest())
        changed = _settings(chunk_size=256)
        with pytest.raises(ManifestMismatchError) as exc_info:
            store.check(_manifest(changed))
        diff = exc_info.value.diff
        assert diff["chunker.size"] == (512, 256)
        assert "config_hash" in diff
        assert "chunker.size" in str(exc_info.value)

    def test_a_swapped_corpus_raises(self, store: QdrantStore) -> None:
        store.ensure_collection(_manifest())
        with pytest.raises(ManifestMismatchError, match="corpus_fingerprint"):
            store.check(_manifest(corpus_fingerprint="a-different-corpus"))

    def test_check_config_runs_without_a_corpus(self, store: QdrantStore) -> None:
        store.ensure_collection(_manifest())
        store.upsert(_points())
        store.mark_complete()
        result = store.check_config()
        assert result.state is CheckState.COMPLETE
        assert result.corpus_verified is False

    def test_check_config_still_catches_a_config_change(self, store: QdrantStore) -> None:
        store.ensure_collection(_manifest())
        stale = QdrantStore(
            settings=_settings(chunk_overlap=128),
            client=store.client,
            collection_name=store.collection_name,
        )
        with pytest.raises(ManifestMismatchError, match=r"chunker\.overlap"):
            stale.check_config()

    def test_a_manifestless_collection_is_refused(self, store: QdrantStore) -> None:
        store.ensure_collection()  # no manifest: the pre-manifest shape
        with pytest.raises(ManifestError, match="carries no manifest"):
            store.check(_manifest())


class TestResumeAndIdempotency:
    def test_existing_doc_ids_returns_exactly_what_was_written(self, store: QdrantStore) -> None:
        store.ensure_collection(_manifest())
        store.upsert(_points(DOCS[:2]))
        assert store.existing_doc_ids() == {"doc-a", "doc-b"}

    def test_existing_doc_ids_pages_through_everything(self, store: QdrantStore) -> None:
        # Forces several scroll pages, so a missing offset loop shows up as a
        # short set rather than passing by luck.
        store.ensure_collection(_manifest())
        store.upsert(_points())
        assert store.existing_doc_ids(batch_size=2) == set(DOCS)

    def test_re_upsert_keeps_the_count_stable(self, store: QdrantStore) -> None:
        store.ensure_collection(_manifest())
        store.upsert(_points())
        before = store.count()
        store.upsert(_points())
        assert store.count() == before == EXPECTED_CHUNKS

    def test_an_unknown_sparse_name_is_refused_before_the_write(self, store: QdrantStore) -> None:
        store.ensure_collection(_manifest())
        bad = _points(DOCS[:1])[0]
        bad.sparse = {"nope": models.SparseVector(indices=[1], values=[1.0])}
        with pytest.raises(ValueError, match="no name for"):
            store.upsert([bad])
        assert store.count() == 0


class TestSearch:
    """The verified search surface, re-checked against the multi-sparse schema."""

    @pytest.fixture
    def populated(self, store: QdrantStore) -> QdrantStore:
        store.ensure_collection(_manifest())
        store.upsert(_points())
        store.mark_complete()
        return store

    def test_dense_sparse_and_hybrid_all_return_hits(self, populated: QdrantStore) -> None:
        query = models.SparseVector(indices=[1, 7], values=[1.0, 1.0])
        dense = [0.1] * DIM
        assert populated.dense_search(dense, limit=3)
        assert populated.sparse_search("bm25", query, limit=3)
        assert populated.sparse_search("splade", query, limit=3)
        for fusion in ("rrf", "dbsf"):
            hits = populated.hybrid_search(
                dense, {"bm25": query, "splade": query}, limit=3, fusion=fusion
            )
            assert hits and all(h.doc_id for h in hits)

    def test_hybrid_takes_any_subset_of_the_sparse_vectors(self, populated: QdrantStore) -> None:
        # The payoff of one collection: every permutation over one ingest.
        query = models.SparseVector(indices=[1, 7], values=[1.0, 1.0])
        for subset in ({"bm25": query}, {"splade": query}, {"bm25": query, "splade": query}):
            assert populated.hybrid_search([0.1] * DIM, subset, limit=3)

    def test_hybrid_without_a_sparse_branch_is_rejected(self, populated: QdrantStore) -> None:
        with pytest.raises(ValueError, match="at least one sparse branch"):
            populated.hybrid_search([0.1] * DIM, {})

    def test_filtered_search_still_works(self, populated: QdrantStore) -> None:
        hits = populated.dense_search(
            [0.1] * DIM,
            limit=10,
            query_filter=models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value="doc-b"))]
            ),
        )
        assert hits and {h.doc_id for h in hits} == {"doc-b"}
