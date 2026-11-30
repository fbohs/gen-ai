"""Ingest: dataset -> chunking -> embedding -> Qdrant, idempotent and resumable.

THE ONE INVARIANT THAT MAKES THIS SAFE: point IDs are deterministic
(uuid5 over "doc_id:chunk_index"), so writing a chunk twice overwrites rather
than duplicates. There is no transaction across batches - Qdrant has none - so
a run killed half way leaves earlier batches committed, the manifest still
saying "ingesting", and the next run picks up the documents that are missing.
Nothing here pretends otherwise, and nothing here deletes anything.

Three facts decide the shape of the code, all of them measured (GOTCHAS.md):

- Completeness is counted in CHUNKS, never documents. 38 FiQA documents are
  genuinely empty and produce zero chunks, while 2,769 split into several, so
  `points == doc_count` can never be true and a run that compared them would
  look partial forever. `expected_chunks` from the survey pass is the target,
  and the documents that yielded nothing are REPORTED - they are unretrievable
  by construction, and some of them are in the qrels.

- Documents are never split across two upserts. `existing_doc_ids()` reports a
  document as present when ANY of its chunks landed, so a document straddling
  two requests, killed in between, would be skipped by the next resume and lose
  the rest of its chunks silently - with a point count that still looks
  plausible.

- Chunking goes through `chunking.doc_chunks()`, here and in the survey.
  That function is where `doc.content()` (title + text) is applied; a survey
  built from `doc.text` while the ingest chunked `doc.content()` would hand
  resume a target the real run can never reach.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from tqdm import tqdm

from chunking import Chunk, Chunker, TokenChunker, doc_chunks
from config import Settings, get_settings
from dataset import Doc, corpus_fingerprint, download_fiqa, load_corpus
from embedding import SPLADE_MODEL, DenseEncoder, MultiSparseEncoder
from store import (
    CheckState,
    ChunkPoint,
    CollectionMismatchError,
    Manifest,
    QdrantStore,
    resolve_dense_revision,
)

logger = logging.getLogger(__name__)

# Chunks accumulated before a batch is encoded and committed. Bigger batches
# give the dense model a wider pool to length-sort over and amortize the round
# trip; smaller ones move the progress bar more often and lose less work to a
# retry. 256 chunks is ~13s of bge-m3 on MPS, which is a sane refresh interval.
#
# Not a correctness knob: the batch is only ever cut on a DOCUMENT boundary, so
# raising it cannot split a document across two upserts.
CHUNK_BATCH: Final = 256

# Encode progress callback: (chunks encoded, chunks in this batch).
EncodeProgress = Callable[[int, int], None]


class DuplicateDocIdError(RuntimeError):
    """The corpus carries the same doc_id twice.

    Fatal rather than tolerated: point IDs are derived from the doc_id, so the
    second document would overwrite the first's chunks, while `expected_chunks`
    counted both - leaving a collection that can never reach its target and an
    ingest that can never be marked complete. Better to fail in the survey pass
    than 51 minutes later.
    """


# --- survey: the completeness target, measured rather than estimated ---


@dataclass(frozen=True, slots=True)
class CorpusSurvey:
    """What one full chunking pass over the corpus establishes.

    Exact, not approximate, and it costs a second pass (~16s for FiQA). That is
    deliberate: `expected_chunks` is the completeness target a resume compares
    against, so an approximation would make a finished run look partial.

    `doc_ids` is held in memory - ~57k short strings, a few MB - because resume
    needs the intersection with what is already stored. The documents' TEXT is
    never held; the corpus stays streamed.
    """

    doc_count: int
    expected_chunks: int
    doc_ids: frozenset[str]
    # Documents that produced nothing. Kept as ids, not just a count: a dropped
    # document is unretrievable, and "which ones" is the first question.
    empty_doc_ids: tuple[str, ...]

    @property
    def empty_docs(self) -> int:
        return len(self.empty_doc_ids)


def survey_corpus(
    docs: Iterable[Doc],
    chunker: Chunker,
    settings: Settings | None = None,
    show_progress: bool = True,
) -> CorpusSurvey:
    """Run the real chunker over the real documents, counting but storing nothing.

    Agrees with `chunking.estimate_chunk_count` by construction - both delegate
    to `doc_chunks()`, which is the single path from a document to its chunks.
    Pinned by a test; do not reimplement the content -> chunk step here.
    """
    resolved = settings or get_settings()
    doc_ids: set[str] = set()
    empty: list[str] = []
    chunks = 0
    bar = tqdm(desc="survey", unit="doc", disable=not show_progress)
    try:
        for doc in docs:
            if doc.doc_id in doc_ids:
                raise DuplicateDocIdError(
                    f"corpus contains doc_id {doc.doc_id!r} more than once. Its "
                    f"chunks share deterministic point ids, so the second copy "
                    f"would overwrite the first while expected_chunks counted "
                    f"both - the collection could never reach its target."
                )
            doc_ids.add(doc.doc_id)
            n = len(doc_chunks(doc, chunker, resolved))
            if n == 0:
                empty.append(doc.doc_id)
            chunks += n
            bar.update(1)
            if len(doc_ids) % 2048 == 0:
                bar.set_postfix_str(f"chunks={chunks:,} empty={len(empty)}")
        bar.set_postfix_str(f"chunks={chunks:,} empty={len(empty)}")
    finally:
        bar.close()
    return CorpusSurvey(
        doc_count=len(doc_ids),
        expected_chunks=chunks,
        doc_ids=frozenset(doc_ids),
        empty_doc_ids=tuple(empty),
    )


# --- report ---


@dataclass(frozen=True, slots=True)
class IngestReport:
    """What a run did. Returned rather than printed, so a caller can assert on it."""

    collection: str
    config_hash: str
    # The state check() reported BEFORE this run touched anything.
    state: CheckState
    # True when the collection was already complete and nothing was embedded.
    skipped: bool

    doc_count: int
    expected_chunks: int
    limit: int | None

    docs_already_stored: int
    docs_embedded: int
    chunks_written: int
    # Documents that produced no chunks. Surfaced because it can never be
    # inferred from a count mismatch - expected_chunks already accounts for it.
    empty_docs: int
    empty_doc_ids: tuple[str, ...]

    points_before: int
    points_after: int
    elapsed_s: float
    # Phase 3 only. Kept apart from elapsed_s because the model load and the
    # survey pass are fixed costs that do not scale with the corpus - folding
    # them in makes a short run's throughput look far worse than it is.
    embed_s: float
    manifest: Manifest | None

    @property
    def complete(self) -> bool:
        return self.manifest is not None and self.manifest.status == "complete"

    @property
    def docs_per_sec(self) -> float:
        return self.docs_embedded / self.embed_s if self.embed_s > 0 else 0.0

    def summary(self) -> str:
        lines = [
            f"collection       : {self.collection}",
            f"config_hash      : {self.config_hash}",
            f"state at start   : {self.state.value}"
            f"{' (skipped, nothing embedded)' if self.skipped else ''}",
            f"corpus           : {self.doc_count:,} docs"
            f"{f' (limit={self.limit})' if self.limit is not None else ''}",
            f"expected chunks  : {self.expected_chunks:,}",
            f"docs already in  : {self.docs_already_stored:,}",
            f"docs embedded    : {self.docs_embedded:,}",
            f"chunks written   : {self.chunks_written:,}",
            f"docs with 0 chunks: {self.empty_docs:,}"
            f"{' - UNRETRIEVABLE' if self.empty_docs else ''}",
            f"points           : {self.points_before:,} -> {self.points_after:,}"
            f" (expected {self.expected_chunks:,})",
            f"status           : {self.manifest.status if self.manifest else 'unknown'}",
            f"elapsed          : {self.elapsed_s:.1f}s total"
            + (
                f", {self.embed_s:.1f}s embedding ({self.docs_per_sec:.1f} docs/sec)"
                if self.docs_embedded
                else ""
            ),
        ]
        return "\n".join(lines)


# --- batch writer ---


class _BatchWriter:
    """Encodes and commits chunks in batches, never splitting a document.

    `add()` takes one document's chunks whole and commits once the pending
    batch reaches the target, so a batch boundary is always a document
    boundary. That is the constraint `existing_doc_ids()` imposes: it proves a
    document has SOME chunk stored, so a half-written document would be skipped
    by the next resume and lose the rest of its chunks permanently.

    No try/except around the commit. A failing batch must propagate with the
    earlier batches still committed and the manifest still "ingesting" -
    deterministic point ids are what make the re-run safe, so swallowing the
    error would only hide which run to blame.
    """

    def __init__(
        self,
        store: QdrantStore,
        dense: DenseEncoder,
        sparse: MultiSparseEncoder,
        target: int = CHUNK_BATCH,
        progress: EncodeProgress | None = None,
    ) -> None:
        self._store = store
        self._dense = dense
        self._sparse = sparse
        self._target = target
        # Public and settable after construction: the progress callback usually
        # wants to render this writer's own counters, which is a cycle at
        # construction time.
        self.progress = progress
        self._pending: list[Chunk] = []
        self._pending_docs = 0
        self.chunks_written = 0
        self.docs_written = 0

    def add(self, chunks: Sequence[Chunk]) -> int:
        """Queue one document's chunks. Returns chunks committed by this call."""
        if not chunks:
            return 0
        self._pending.extend(chunks)
        self._pending_docs += 1
        return self.flush() if len(self._pending) >= self._target else 0

    def flush(self) -> int:
        if not self._pending:
            return 0
        texts = [c.text for c in self._pending]
        encoded = 0

        def on_sparse(n: int) -> None:
            nonlocal encoded
            encoded += n
            if self.progress is not None:
                self.progress(encoded, len(texts))

        # No progress callback on the dense side: one call lets
        # sentence-transformers length-sort the whole batch, and sub-batching to
        # report progress costs half the throughput (GOTCHAS.md embedding #5).
        # The sparse side has no such cost, and with SPLADE it is the slow leg,
        # so that is where the in-flight counter comes from.
        dense_vectors = self._dense.encode_documents(texts)
        sparse_vectors = self._sparse.encode_documents(texts, progress=on_sparse)

        points = [
            ChunkPoint(
                doc_id=chunk.doc_id,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                dense=vector,
                sparse=sparse,
                metadata={"token_count": chunk.token_count},
            )
            for chunk, vector, sparse in zip(
                self._pending, dense_vectors, sparse_vectors, strict=True
            )
        ]
        # batch_size >= len(points) so store.upsert issues exactly ONE request:
        # letting it re-split would put a document's chunks in two requests,
        # which is the half-written-document hazard above.
        written = self._store.upsert(points, batch_size=max(len(points), 1))
        self.chunks_written += written
        self.docs_written += self._pending_docs
        self._pending.clear()
        self._pending_docs = 0
        return written


# --- the ingest ---


def ingest(
    settings: Settings | None = None,
    limit: int | None = None,
    with_splade: bool = False,
    *,
    store: QdrantStore | None = None,
    chunk_batch: int = CHUNK_BATCH,
    show_progress: bool = True,
) -> IngestReport:
    """Download, chunk, embed and store the corpus. Safe to re-run.

    `limit` is for DEBUGGING ONLY. It is recorded in the manifest, because a
    200-doc collection is not the same dataset as a 57k one and both carry the
    same config_hash - so a limited ingest can never be mistaken for a full one.

    `with_splade` changes sparse_models, which feeds config_hash, which means a
    DIFFERENT collection and a full re-embed of the dense side. It is a ~4x
    wall-clock decision, not a flag to flip afterwards.

    `store` is an injection seam for tests and for pointing at a collection
    whose name predates the current naming scheme; normal callers leave it None.

    Raises store.CollectionMismatchError (naming every differing field) when an
    existing collection disagrees with this config. Nothing is written in that
    case and nothing is deleted - the fix is a human restoring the old config,
    choosing a config that resolves to a different collection name, or dropping
    the stale collection by hand.
    """
    started = time.monotonic()
    resolved = resolve_settings(settings or get_settings(), with_splade)
    if limit is not None and limit < 1:
        # limit=0 would create an empty collection and mark it complete, which
        # then looks like a finished ingest to every later run.
        raise ValueError(f"limit must be >= 1 or None, got {limit}")

    # --- phase 1: corpus ---
    logger.info("phase 1/3: corpus download + fingerprint")
    paths = download_fiqa(resolved.raw_dir / "fiqa")
    fingerprint = corpus_fingerprint(paths.corpus)

    st = store or QdrantStore(resolved)
    if st.settings.config_hash != resolved.config_hash:
        # An injected store carries its own settings, and they drive the sparse
        # schema at creation and the coverage check on every upsert. Two
        # different configs here would create a collection whose geometry
        # describes one of them and fill it from the other.
        raise ValueError(
            f"injected store was built with config_hash "
            f"{st.settings.config_hash!r} but this ingest runs "
            f"{resolved.config_hash!r}; pass the same Settings to both."
        )
    # Cheap pre-flight. Asserts everything settings can prove - geometry,
    # config_hash, dense_revision, chunker.impl - without loading 2.3GB of
    # model weights or paying a chunking pass, so a stale collection fails in a
    # second instead of a minute. The full check still runs below; this only
    # moves the loud failures earlier.
    st.check_config()

    # --- phase 2: encoders + survey ---
    logger.info("phase 2/3: encoders + chunk-count survey")
    dense = DenseEncoder(resolved)
    sparse = MultiSparseEncoder(resolved)
    # The chunker MUST be built from the tokenizer of the model that will embed
    # the text: chunk boundaries are token offsets, and a different tokenizer
    # produces windows this model would silently truncate.
    chunker = TokenChunker(dense.tokenizer, resolved)

    survey = survey_corpus(load_corpus(paths.corpus, limit), chunker, resolved, show_progress)

    expected = Manifest.from_settings(
        resolved,
        corpus_fingerprint=fingerprint,
        doc_count=survey.doc_count,
        expected_chunks=survey.expected_chunks,
        limit=limit,
        # Resolved once and passed in, so the manifest we compare against and
        # the one we would write cannot disagree about the revision.
        dense_revision=resolve_dense_revision(resolved.dense_model),
    )
    _log_plan(resolved, st, dense, expected, survey)

    # Raises on a mismatch, naming every differing field. Never auto-recovers.
    result = st.check(expected)
    logger.info("collection state: %s", result)

    def report(
        state: CheckState,
        *,
        skipped: bool,
        already: int,
        writer: _BatchWriter | None,
        points_before: int,
        manifest: Manifest | None,
        embed_s: float = 0.0,
    ) -> IngestReport:
        return IngestReport(
            collection=st.collection_name,
            config_hash=resolved.config_hash,
            state=state,
            skipped=skipped,
            doc_count=survey.doc_count,
            expected_chunks=survey.expected_chunks,
            limit=limit,
            docs_already_stored=already,
            docs_embedded=writer.docs_written if writer else 0,
            chunks_written=writer.chunks_written if writer else 0,
            empty_docs=survey.empty_docs,
            empty_doc_ids=survey.empty_doc_ids,
            points_before=points_before,
            points_after=st.count() if st.exists() else 0,
            elapsed_s=time.monotonic() - started,
            embed_s=embed_s,
            manifest=manifest,
        )

    # --- branch on state ---
    if result.state is CheckState.COMPLETE:
        logger.info(
            "collection %r is already complete: %d chunks from %d docs. Embedding nothing.",
            st.collection_name,
            result.points,
            survey.doc_count,
        )
        return report(
            result.state,
            skipped=True,
            already=survey.doc_count,
            writer=None,
            points_before=result.points,
            manifest=result.manifest,
        )

    existing: set[str] = set()
    if result.state is CheckState.MISSING:
        # Manifest written as part of the create call, so the collection never
        # exists without one.
        st.ensure_collection(expected)
    else:
        existing = st.existing_doc_ids()
        stored = result.manifest
        if stored is not None and stored.status != "ingesting":
            # check() can report INCOMPLETE on a collection whose manifest says
            # "complete" (points deleted underneath it). Put the status back to
            # what is true before writing, so a kill during this resume is not
            # misread next time.
            logger.warning(
                "collection %r is marked %r but holds fewer chunks than expected; "
                "resetting status to 'ingesting' for this resume",
                st.collection_name,
                stored.status,
            )
            st.write_manifest(stored.model_copy(update={"status": "ingesting"}))

    points_before = st.count()
    already = len(survey.doc_ids & existing)
    remaining = survey.doc_count - already
    if result.state is CheckState.INCOMPLETE:
        logger.info(
            "RESUMING %r: %d of %d docs already stored (%d chunks in), %d docs "
            "remain. Only the missing docs are embedded.",
            st.collection_name,
            already,
            survey.doc_count,
            points_before,
            remaining,
        )
        orphans = len(existing) - already
        if orphans:
            # Stored docs the corpus no longer has. Not deleted - that is a
            # human's call - but they inflate the point count against
            # expected_chunks, which is worth saying out loud.
            logger.warning(
                "%d stored doc_id(s) are not in the corpus being ingested; they "
                "are left untouched and still counted in the collection total",
                orphans,
            )

    # --- phase 3: embed + upsert ---
    logger.info("phase 3/3: embed + upsert (%d docs to process)", remaining)
    bar = tqdm(
        total=survey.doc_count,
        desc="embed+upsert",
        unit="doc",
        disable=not show_progress,
        smoothing=0.05,
    )
    writer = _BatchWriter(st, dense, sparse, target=chunk_batch)

    def postfix(in_flight: str = "") -> None:
        bar.set_postfix_str(
            f"chunks={writer.chunks_written:,}/{survey.expected_chunks:,} "
            f"empty={survey.empty_docs}{in_flight}",
            refresh=True,
        )

    writer.progress = lambda done, total: postfix(f" encoding {done}/{total}")
    postfix()

    # The bar counts docs that are SETTLED, not docs read. A doc read into the
    # pending batch is not done until that batch commits, so advancing on read
    # would race ~chunk_batch docs ahead of the embedding and make both the
    # rate and the ETA fiction. Resumed and empty docs settle immediately -
    # there is nothing to wait for.
    embed_started = time.monotonic()
    marked = 0
    try:
        for doc in load_corpus(paths.corpus, limit):
            if doc.doc_id in existing:
                bar.update(1)
                continue
            chunks = doc_chunks(doc, chunker, resolved)
            if not chunks:
                bar.update(1)
                continue
            if writer.add(chunks) > 0:
                bar.update(writer.docs_written - marked)
                marked = writer.docs_written
                postfix()
        writer.flush()
        bar.update(writer.docs_written - marked)
        postfix()
    finally:
        bar.close()
    embed_s = time.monotonic() - embed_started

    # Only now, with every batch committed and durable, is "complete" true.
    # mark_complete() refuses while the count is short of expected_chunks, so a
    # silently-short ingest cannot bless itself.
    manifest = st.mark_complete()

    if survey.empty_docs:
        logger.warning(
            "%d of %d documents produced NO chunks and are unretrievable "
            "(expected 38 on full FiQA - they are empty in BEIR, and judged in "
            "the qrels, so they cap recall): %s%s",
            survey.empty_docs,
            survey.doc_count,
            ", ".join(survey.empty_doc_ids[:10]),
            " ..." if survey.empty_docs > 10 else "",
        )

    return report(
        result.state,
        skipped=False,
        already=already,
        writer=writer,
        points_before=points_before,
        manifest=manifest,
        embed_s=embed_s,
    )


def resolve_settings(settings: Settings, with_splade: bool) -> Settings:
    """Settings as this run will actually use them, SPLADE folded in if opted in.

    sparse_models is the single source of truth for the sparse side and it feeds
    config_hash, so this changes the collection NAME: --with-splade is a new
    collection and a full dense re-embed, not an addition to an existing one.

    model_copy skips validation, so the duplicate guard is applied here - the
    only validator this update could trip.
    """
    if not with_splade or SPLADE_MODEL in settings.sparse_models:
        return settings
    return settings.model_copy(update={"sparse_models": [*settings.sparse_models, SPLADE_MODEL]})


def _log_plan(
    settings: Settings,
    store: QdrantStore,
    dense: DenseEncoder,
    manifest: Manifest,
    survey: CorpusSurvey,
) -> None:
    """Everything needed to tell two runs apart, in one block.

    A stale collection or a swapped model otherwise shows up much later as an
    unexplained quality drop, and this is the cheapest place to make it obvious.
    """
    logger.info(
        "ingest plan\n"
        "  collection      : %s\n"
        "  config_hash     : %s\n"
        "  dense           : %s on %s (dim=%d, normalize=%s, revision=%s)\n"
        "  sparse          : %s\n"
        "  chunker         : %s tokenizer=%s impl=%s\n"
        "  corpus          : %d docs (limit=%s) fingerprint=%s\n"
        "  expected chunks : %d (docs yielding none: %d)",
        store.collection_name,
        settings.config_hash,
        settings.dense_model,
        dense.device,
        dense.dim,
        settings.normalize_embeddings,
        manifest.dense_revision or "unknown",
        ", ".join(f"{name}={model}" for name, model in manifest.sparse_models.items()),
        settings.chunker_id,
        settings.tokenizer_id,
        manifest.chunker.impl,
        survey.doc_count,
        manifest.limit,
        manifest.corpus_fingerprint[:16],
        survey.expected_chunks,
        survey.empty_docs,
    )


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Ingest the corpus into Qdrant. Idempotent and resumable."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="DEBUG ONLY: ingest at most N docs. Recorded in the manifest, so a "
        "limited collection can never pass as a full one.",
    )
    parser.add_argument(
        "--with-splade",
        action="store_true",
        help="also write SPLADE sparse vectors. Changes config_hash, so this is "
        "a different collection and ~4x the wall clock.",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="override the derived collection name. For a collection created "
        "before the current naming scheme, or a throwaway.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # One INFO line per Qdrant request buries the ingest's own log and the
    # progress bar under thousands of upsert URLs. Warnings still get through.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    settings = resolve_settings(get_settings(), args.with_splade)
    store = QdrantStore(settings, collection_name=args.collection) if args.collection else None

    try:
        report = ingest(settings, limit=args.limit, with_splade=args.with_splade, store=store)
    except CollectionMismatchError as exc:
        # Expected and actionable: the message already names every differing
        # field and the options. A traceback on top of it only buries the part
        # the user has to read.
        print(f"\nREFUSED: {exc}")
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        # Committed batches stay valid and the manifest stays "ingesting", so
        # the next run resumes from here. Deterministic point ids are what make
        # that safe.
        print("\nInterrupted. Committed batches are kept - re-run to resume.")
        raise SystemExit(130) from None

    print("\n=== ingest report ===")
    print(report.summary())


if __name__ == "__main__":
    _main()
