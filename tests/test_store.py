"""Collection binding, sparse schema, manifest and diff.

No Qdrant required: the client is never called here. The state machine and the
collection it runs against live in test_store_live.py.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from qdrant_client import QdrantClient, models

from config import Settings
from embedding import MultiSparseEncoder
from store import (
    MANIFEST_SCHEMA_VERSION,
    ChunkerSpec,
    ChunkPoint,
    Manifest,
    QdrantStore,
    manifest_diff,
    sparse_model_ids,
    sparse_schema,
)

SPLADE = "prithivida/Splade_PP_en_v1"


def _store(settings: Settings, collection_name: str | None = None) -> QdrantStore:
    # __init__ only stores the client, so a bare stand-in is enough.
    return QdrantStore(
        settings=settings,
        client=cast(QdrantClient, object()),
        collection_name=collection_name,
    )


def _manifest(settings: Settings | None = None, **overrides: Any) -> Manifest:
    """A manifest over fixed corpus facts, so only what a test changes differs.

    `dense_revision=None` is applied AFTER construction: from_settings treats
    None as "resolve it from the local HF cache", which on this machine finds
    the real bge-m3 sha. Forcing an unknown revision needs the override.
    """
    fields: dict[str, Any] = {
        "corpus_fingerprint": "abc123",
        "doc_count": 57638,
        "expected_chunks": 60990,
        "dense_revision": "5617a9f6",
    }
    fields.update(overrides)
    manifest = Manifest.from_settings(settings or Settings(), **fields)
    if overrides.get("dense_revision", "") is None:
        manifest = manifest.model_copy(update={"dense_revision": None})
    return manifest


class TestCollectionBinding:
    def test_binds_to_derived_collection_name(self) -> None:
        settings = Settings()
        assert _store(settings).collection_name == settings.collection_name

    def test_collection_tracks_config_changes(self) -> None:
        # The whole point: a changed ingest param must not write into the old
        # collection. chunk_size moves both chunker_id and the hash.
        assert (
            _store(Settings(chunk_size=256)).collection_name != _store(Settings()).collection_name
        )

    def test_query_time_settings_do_not_change_collection(self) -> None:
        # Retuning the funnel must keep pointing at the same ingested collection.
        assert _store(Settings(dense_k=25)).collection_name == _store(Settings()).collection_name

    def test_explicit_override_wins(self) -> None:
        # Escape hatch for a throwaway collection, or one created before this
        # naming scheme.
        assert _store(Settings(), collection_name="legacy_docs").collection_name == "legacy_docs"


class TestSparseSchema:
    def test_default_is_bm25_only(self) -> None:
        assert sparse_model_ids(Settings()) == {"bm25": "Qdrant/bm25"}

    def test_splade_adds_its_own_name(self) -> None:
        settings = Settings(sparse_models=["Qdrant/bm25", SPLADE])
        assert sparse_model_ids(settings) == {"bm25": "Qdrant/bm25", "splade": SPLADE}

    def test_order_is_independent_of_settings_order(self) -> None:
        # sparse_models order must never reach the collection schema: it does
        # not change a single stored vector, and config_hash sorts the list.
        a = sparse_model_ids(Settings(sparse_models=["Qdrant/bm25", SPLADE]))
        b = sparse_model_ids(Settings(sparse_models=[SPLADE, "Qdrant/bm25"]))
        assert list(a) == list(b) == ["bm25", "splade"]

    def test_agrees_with_the_encoder_that_produces_the_vectors(self) -> None:
        """store and embedding must not drift: the schema is created from one
        and written by the other."""
        settings = Settings(sparse_models=["Qdrant/bm25", SPLADE])
        stub = cast(Any, object())
        encoder = MultiSparseEncoder(
            settings=settings, models_by_name={"bm25": stub, "splade": stub}
        )
        assert sparse_model_ids(settings) == encoder.model_ids
        schema = sparse_schema(settings)
        assert {n: p.modifier for n, p in schema.items()} == encoder.modifiers

    def test_each_name_gets_its_own_modifier(self) -> None:
        # The silent-wrong-ranking case: one modifier applied collection-wide.
        schema = sparse_schema(Settings(sparse_models=["Qdrant/bm25", SPLADE]))
        assert schema["bm25"].modifier == models.Modifier.IDF
        assert schema["splade"].modifier == models.Modifier.NONE


class TestChunkPoint:
    def test_carries_every_sparse_vector_under_its_name(self) -> None:
        vector = models.SparseVector(indices=[1], values=[1.0])
        point = ChunkPoint(
            doc_id="d1",
            chunk_index=0,
            text="hello",
            dense=[0.1, 0.2],
            sparse={"bm25": vector, "splade": vector},
        ).to_point()
        assert isinstance(point.vector, dict)
        assert set(point.vector) == {"dense", "bm25", "splade"}

    def test_dense_only_is_allowed(self) -> None:
        point = ChunkPoint(doc_id="d1", chunk_index=0, text="hi", dense=[0.1]).to_point()
        assert isinstance(point.vector, dict)
        assert set(point.vector) == {"dense"}

    def test_id_is_deterministic_per_doc_and_chunk(self) -> None:
        kwargs: dict[str, Any] = {"doc_id": "d1", "text": "hi", "dense": [0.1]}
        first = ChunkPoint(chunk_index=0, **kwargs).to_point()
        again = ChunkPoint(chunk_index=0, **kwargs).to_point()
        other = ChunkPoint(chunk_index=1, **kwargs).to_point()
        assert first.id == again.id != other.id


class TestManifest:
    def test_records_the_chunker_implementation_not_just_its_settings(self) -> None:
        """config_hash covers settings only, so the impl marker is the only
        thing that can tell two ingests apart when chunk text changes but every
        setting stays put."""
        assert _manifest().chunker.impl == ChunkerSpec.from_settings(Settings()).impl
        assert _manifest().chunker.impl

    def test_starts_ingesting(self) -> None:
        # A manifest written at creation must never claim completeness.
        assert _manifest().status == "ingesting"

    def test_expected_chunks_is_not_the_doc_count(self) -> None:
        manifest = _manifest()
        assert manifest.expected_chunks != manifest.doc_count

    def test_round_trips_through_a_plain_dict(self) -> None:
        # The on-wire form: collection metadata is JSON-ish primitives only.
        manifest = _manifest()
        assert Manifest.model_validate(manifest.model_dump()) == manifest

    def test_none_valued_fields_survive_being_dropped(self) -> None:
        """Qdrant drops None-valued metadata keys entirely (verified), so a
        manifest read back is missing them - it must parse as None, not fail."""
        raw = {
            k: v
            for k, v in _manifest(limit=None, dense_revision=None).model_dump().items()
            if v is not None
        }
        assert "limit" not in raw and "dense_revision" not in raw
        parsed = Manifest.model_validate(raw)
        assert parsed.limit is None
        assert parsed.dense_revision is None

    def test_comparable_drops_run_fields_only(self) -> None:
        comparable = _manifest().comparable()
        assert not {"status", "created_at", "updated_at"} & set(comparable)
        assert comparable["config_hash"] == Settings().config_hash
        assert comparable["schema_version"] == MANIFEST_SCHEMA_VERSION


class TestManifestDiff:
    def test_identical_config_has_no_diff(self) -> None:
        manifest = _manifest()
        assert manifest_diff(manifest, manifest.comparable()) == {}

    def test_a_later_run_is_not_a_mismatch(self) -> None:
        # Same config, new timestamps and a different status: not a mismatch.
        assert manifest_diff(_manifest(), _manifest(status="complete").comparable()) == {}

    def test_chunk_size_change_names_the_field(self) -> None:
        stored = _manifest()
        current = _manifest(Settings(chunk_size=256))
        diff = manifest_diff(stored, current.comparable())
        assert diff["chunker.size"] == (512, 256)
        # chunk_size is in the hash too, so both must show up.
        assert "config_hash" in diff

    def test_chunker_impl_change_is_caught_without_a_settings_change(self) -> None:
        """The gap GOTCHAS.md item 3 names: stored text changes, config_hash
        does not."""
        stored = _manifest()
        current = stored.model_copy(
            update={"chunker": stored.chunker.model_copy(update={"impl": "offset-slice-v2"})}
        )
        diff = manifest_diff(stored, current.comparable())
        assert set(diff) == {"chunker.impl"}

    def test_a_swapped_corpus_is_caught(self) -> None:
        diff = manifest_diff(_manifest(), _manifest(corpus_fingerprint="deadbeef").comparable())
        assert set(diff) == {"corpus_fingerprint"}

    def test_a_limited_ingest_is_not_a_full_one(self) -> None:
        diff = manifest_diff(_manifest(limit=10, doc_count=10), _manifest().comparable())
        assert set(diff) == {"limit", "doc_count"}

    def test_an_added_sparse_model_names_the_vector(self) -> None:
        stored = _manifest()
        current = _manifest(Settings(sparse_models=["Qdrant/bm25", SPLADE]))
        diff = manifest_diff(stored, current.comparable())
        assert repr(diff["sparse_models.splade"][0]) == "<absent>"
        assert "config_hash" in diff

    def test_omitted_fields_are_not_asserted(self) -> None:
        """How check_config() works: a caller with no corpus omits the corpus
        fields instead of asserting a placeholder."""
        stored = _manifest()
        expected = {
            k: v
            for k, v in _manifest(corpus_fingerprint="other").comparable().items()
            if k != "corpus_fingerprint"
        }
        assert manifest_diff(stored, expected) == {}

    @pytest.mark.parametrize(
        ("stored_rev", "current_rev"),
        [(None, "abc"), ("abc", None), (None, None)],
    )
    def test_an_unknown_dense_revision_does_not_invalidate_an_ingest(
        self, stored_rev: str | None, current_rev: str | None
    ) -> None:
        # Offline, or a model loaded from a local path: unresolvable. Must not
        # cost someone a 51-minute re-ingest over a missing label.
        stored = _manifest(dense_revision=stored_rev)
        assert manifest_diff(stored, _manifest(dense_revision=current_rev).comparable()) == {}

    def test_two_known_and_different_revisions_are_a_mismatch(self) -> None:
        # The case the field exists for: weights moved under a floating tag.
        stored = _manifest(dense_revision="aaaa")
        diff = manifest_diff(stored, _manifest(dense_revision="bbbb").comparable())
        assert diff == {"dense_revision": ("aaaa", "bbbb")}
