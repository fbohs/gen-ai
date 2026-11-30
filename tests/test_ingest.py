"""Ingest accounting and batching, without Qdrant or a real model.

What is pinned here is the arithmetic and the batch boundaries - the two things
whose failure is silent. Chunking itself is covered against a real tokenizer in
test_chunking.py, and the store's side of resume in test_store_live.py; the
full wiring is exercised by the task's acceptance runs.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from qdrant_client import models

from chunking import Chunk, estimate_chunk_count
from config import Settings
from dataset import Doc
from embedding import SPLADE_MODEL, DenseEncoder, MultiSparseEncoder
from ingest import (
    DuplicateDocIdError,
    IngestReport,
    _BatchWriter,
    ingest,
    resolve_settings,
    survey_corpus,
)
from store import CheckState, ChunkPoint, QdrantStore


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {"dense_model": "test/tiny", "dense_dim": 8}
    return Settings(**(base | overrides))


class _WordChunker:
    """Deterministic stand-in for TokenChunker: one chunk per `per` words.

    A real tokenizer is not needed to test accounting, and a stub keeps the
    expected numbers obvious. Crucially it yields NOTHING for blank text, which
    is the case the whole chunks-vs-docs distinction exists for.
    """

    def __init__(self, per: int = 5) -> None:
        self.per = per

    def chunk(self, doc_id: str, text: str) -> list[Chunk]:
        words = text.split()
        return [
            Chunk(
                doc_id=doc_id,
                chunk_index=i,
                text=" ".join(words[start : start + self.per]),
                token_count=len(words[start : start + self.per]),
            )
            for i, start in enumerate(range(0, len(words), self.per))
        ]


def _docs(n: int, words: int = 12) -> list[Doc]:
    return [
        Doc(doc_id=f"d{i}", title=f"title {i}", text=" ".join(f"w{i}-{w}" for w in range(words)))
        for i in range(n)
    ]


class TestSurvey:
    def test_agrees_with_estimate_chunk_count(self) -> None:
        """Both must go through doc_chunks(), so both must produce the same
        number. A survey that diverged would hand resume a completeness target
        the real ingest can never reach (GOTCHAS.md chunking #5)."""
        settings = _settings()
        chunker = _WordChunker()
        docs = _docs(20)
        assert survey_corpus(docs, chunker, settings, show_progress=False).expected_chunks == (
            estimate_chunk_count(docs, chunker, settings)
        )

    def test_counts_title_in_the_target(self) -> None:
        """concat_title shifts every chunk boundary, so the target depends on
        it. Same corpus, two settings, two different numbers."""
        docs = _docs(5, words=5)
        with_title = survey_corpus(
            docs, _WordChunker(), _settings(concat_title=True), show_progress=False
        )
        without = survey_corpus(
            docs, _WordChunker(), _settings(concat_title=False), show_progress=False
        )
        # "title N" adds 2 words to each 5-word doc: 7 words -> 2 chunks, not 1.
        assert with_title.expected_chunks == 10
        assert without.expected_chunks == 5

    def test_empty_docs_are_counted_and_named(self) -> None:
        """38 FiQA docs are empty. They must be reported, not inferred from a
        count mismatch - expected_chunks already excludes them, so nothing
        downstream would ever notice."""
        docs = [*_docs(3), Doc(doc_id="blank", title="", text=""), Doc("ws", "", "   \n ")]
        survey = survey_corpus(docs, _WordChunker(), _settings(), show_progress=False)
        assert survey.doc_count == 5
        assert survey.empty_docs == 2
        assert survey.empty_doc_ids == ("blank", "ws")
        # The target counts chunks, never docs: a `== doc_count` test could not
        # pass on this corpus.
        assert survey.expected_chunks != survey.doc_count

    def test_duplicate_doc_id_is_fatal(self) -> None:
        """Point ids derive from doc_id, so a duplicate overwrites the first
        copy's chunks while expected_chunks counts both - the collection could
        then never reach its target and never be marked complete."""
        docs = [*_docs(2), Doc(doc_id="d0", title="again", text="other text here")]
        with pytest.raises(DuplicateDocIdError, match="d0"):
            survey_corpus(docs, _WordChunker(), _settings(), show_progress=False)

    def test_doc_ids_are_collected_for_resume(self) -> None:
        survey = survey_corpus(_docs(4), _WordChunker(), _settings(), show_progress=False)
        assert survey.doc_ids == {"d0", "d1", "d2", "d3"}


# --- batch writer ---


class _FakeStore:
    def __init__(self) -> None:
        self.calls: list[tuple[list[ChunkPoint], int]] = []

    def upsert(self, points: list[ChunkPoint], batch_size: int = 128) -> int:
        self.calls.append((list(points), batch_size))
        return len(points)


def _checksum(text: str) -> float:
    return float(sum(map(ord, text)))


class _FakeDense:
    """Vectors derived from the text, so a misaligned zip is detectable."""

    def encode_documents(self, texts: list[str], **_: Any) -> list[list[float]]:
        return [[_checksum(t)] for t in texts]


class _FakeSparse:
    def encode_documents(
        self, texts: list[str], progress: Any = None
    ) -> list[dict[str, models.SparseVector]]:
        if progress is not None:
            progress(len(texts))
        return [{"bm25": models.SparseVector(indices=[len(t)], values=[1.0])} for t in texts]


def _writer(target: int) -> tuple[_BatchWriter, _FakeStore]:
    store = _FakeStore()
    return (
        _BatchWriter(
            cast(QdrantStore, store),
            cast(DenseEncoder, _FakeDense()),
            cast(MultiSparseEncoder, _FakeSparse()),
            target=target,
        ),
        store,
    )


class TestBatchWriter:
    def test_a_document_is_never_split_across_upserts(self) -> None:
        """THE invariant. existing_doc_ids() reports a doc as present when ANY
        of its chunks landed, so a doc straddling two requests - killed in
        between - would be skipped by the next resume and lose the rest of its
        chunks silently (GOTCHAS.md store #5)."""
        writer, store = _writer(target=4)
        chunker = _WordChunker(per=2)
        for doc in _docs(9, words=7):  # 4 chunks per doc against a target of 4
            writer.add(chunker.chunk(doc.doc_id, doc.content()))
        writer.flush()

        seen: set[str] = set()
        for points, _ in store.calls:
            ids = {p.doc_id for p in points}
            assert not (ids & seen), f"doc(s) {ids & seen} span two upserts"
            seen |= ids
        assert len(store.calls) > 1, "fixture must produce several batches to mean anything"
        assert seen == {f"d{i}" for i in range(9)}

    def test_each_batch_is_one_request(self) -> None:
        """store.upsert re-splits by batch_size; letting it would undo the
        document boundaries above."""
        writer, store = _writer(target=3)
        chunker = _WordChunker(per=2)
        for doc in _docs(5, words=9):
            writer.add(chunker.chunk(doc.doc_id, doc.content()))
        writer.flush()
        for points, batch_size in store.calls:
            assert batch_size >= len(points)

    def test_every_chunk_keeps_its_own_vectors(self) -> None:
        """An off-by-one in the zip pairs text N with text M's vector: wrong
        results, no error."""
        writer, store = _writer(target=4)
        chunker = _WordChunker(per=2)
        for doc in _docs(6, words=5):
            writer.add(chunker.chunk(doc.doc_id, doc.content()))
        writer.flush()
        points = [p for batch, _ in store.calls for p in batch]
        assert points
        for p in points:
            assert list(p.dense) == [_checksum(p.text)]
            assert p.sparse["bm25"].indices == [len(p.text)]
            # _WordChunker counts words, so the payload must describe THIS text.
            assert p.metadata["token_count"] == len(p.text.split())

    def test_empty_chunk_list_commits_nothing(self) -> None:
        """An empty doc must not count as a pending document, or the batch
        would carry a doc with no chunks and the doc tally would drift."""
        writer, store = _writer(target=2)
        assert writer.add([]) == 0
        assert writer.flush() == 0
        assert store.calls == []
        assert writer.docs_written == 0

    def test_counts_docs_and_chunks_written(self) -> None:
        writer, _ = _writer(target=3)
        chunker = _WordChunker(per=2)
        docs = _docs(4, words=5)  # "title N" + 5 words = 7 -> 4 chunks each
        for doc in docs:
            writer.add(chunker.chunk(doc.doc_id, doc.content()))
        writer.flush()
        assert writer.docs_written == 4
        assert writer.chunks_written == 16


class TestResolveSettings:
    def test_splade_changes_the_collection(self) -> None:
        """sparse_models feeds config_hash, so --with-splade is a DIFFERENT
        collection and a full dense re-embed - not an addition to an existing
        one (GOTCHAS.md store #7)."""
        base = _settings()
        with_splade = resolve_settings(base, with_splade=True)
        assert SPLADE_MODEL in with_splade.sparse_models
        assert with_splade.config_hash != base.config_hash
        assert with_splade.collection_name != base.collection_name

    def test_off_is_a_no_op(self) -> None:
        base = _settings()
        assert resolve_settings(base, with_splade=False) is base

    def test_idempotent_when_already_configured(self) -> None:
        """--with-splade on a config that already lists it must not duplicate
        the entry: a duplicate changes config_hash without changing a single
        stored vector."""
        base = _settings(sparse_models=["Qdrant/bm25", SPLADE_MODEL])
        resolved = resolve_settings(base, with_splade=True)
        assert resolved.sparse_models == ["Qdrant/bm25", SPLADE_MODEL]
        assert resolved.config_hash == base.config_hash


class TestLimitGuard:
    @pytest.mark.parametrize("limit", [0, -1])
    def test_rejects_a_useless_limit(self, limit: int) -> None:
        """limit=0 would create an empty collection and mark it complete, which
        every later run then reads as a finished ingest."""
        with pytest.raises(ValueError, match="limit must be >= 1"):
            ingest(_settings(), limit=limit)


class TestReport:
    def test_rate_excludes_the_fixed_startup_cost(self) -> None:
        """Model load and the survey pass do not scale with the corpus; folding
        them into docs/sec makes a short run look far slower than it is."""
        report = IngestReport(
            collection="c",
            config_hash="h",
            state=CheckState.MISSING,
            skipped=False,
            doc_count=100,
            expected_chunks=110,
            limit=None,
            docs_already_stored=0,
            docs_embedded=100,
            chunks_written=110,
            empty_docs=0,
            empty_doc_ids=(),
            points_before=0,
            points_after=110,
            elapsed_s=30.0,
            embed_s=10.0,
            manifest=None,
        )
        assert report.docs_per_sec == 10.0
        assert not report.complete
