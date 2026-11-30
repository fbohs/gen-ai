"""Qdrant storage, retrieval, and the ingest manifest.

ONE collection holds the dense vector plus a named sparse vector per configured
sparse model ("bm25", "splade"). One collection rather than one per sparse
model, deliberately: the dense side is then embedded exactly once and the
retrieval permutations (dense / each sparse / each fusion) become nearly free
to sweep. Sparse vector names are fixed at creation and not retrofittable.

Separate search methods (dense / sparse / hybrid) exist on purpose: ablating
one stage at a time is how you find out whether hybrid fusion and reranking
actually earn their cost on your corpus, instead of assuming they do.

The MANIFEST is what makes an ingest verifiable. settings.config_hash already
guarantees two different ingest configs cannot share a collection, but it is
computed from settings, so on its own it cannot answer: is this the same
corpus, did it finish, and was the stored text built the same way. The manifest
carries exactly those facts, and check() turns them into one of four states.
"""

from __future__ import annotations

import logging
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, ValidationError
from qdrant_client import QdrantClient, models

from chunking import CHUNK_TEXT_IMPL
from config import Settings, get_settings
from embedding import sparse_modifier, sparse_vector_name

logger = logging.getLogger(__name__)

# The dense vector's name. Sparse names are not constants here - they come from
# the configured model set (see sparse_model_ids), because which sparse vectors
# exist is a config decision, while there is always exactly one dense vector.
DENSE: Final = "dense"

# Stable namespace for deterministic point IDs. Changing this orphans every
# previously written point (new IDs => inserts instead of overwrites).
_ID_NAMESPACE = uuid.UUID("6f9b1c2e-5a4d-4f8b-9c3a-1d2e3f4a5b6c")

# Bump when the manifest's shape changes incompatibly. A stored manifest with a
# different version is refused rather than reinterpreted - guessing at an old
# layout is how a stale ingest gets silently blessed as current.
MANIFEST_SCHEMA_VERSION: Final = 1

# The manifest lives under ONE key of the collection's metadata map. That is
# load-bearing: Qdrant merges a metadata update at the TOP LEVEL only, so
# writing this single key replaces the whole manifest wholesale and a field
# dropped by a schema change cannot survive as a stale leftover. Verified
# against v1.20.2 - see GOTCHAS.md.
_MANIFEST_KEY: Final = "manifest"

_DISTANCE_MAP: dict[str, models.Distance] = {
    "cosine": models.Distance.COSINE,
    "dot": models.Distance.DOT,
    "euclid": models.Distance.EUCLID,
}

FusionMethod = Literal["rrf", "dbsf"]

_FUSION_MAP: dict[FusionMethod, models.Fusion] = {
    "rrf": models.Fusion.RRF,
    "dbsf": models.Fusion.DBSF,
}

IngestStatus = Literal["ingesting", "complete"]

# Manifest fields that describe the RUN, not what is stored. Excluded from
# every comparison: a re-run at a different time with an unfinished status is
# not a config mismatch.
_RUN_FIELDS: Final = frozenset({"status", "created_at", "updated_at"})


def point_id(doc_id: str, chunk_index: int) -> str:
    """Deterministic ID so re-ingesting a document overwrites its chunks
    instead of duplicating them. Makes ingest idempotent and safely retryable.
    """
    return str(uuid.uuid5(_ID_NAMESPACE, f"{doc_id}:{chunk_index}"))


def _utcnow() -> str:
    """Timezone-aware ISO-8601, UTC. A naive timestamp in a manifest is not
    comparable to anything, and these get read on other machines."""
    return datetime.now(UTC).isoformat(timespec="seconds")


# --- sparse schema: names and modifiers come from config, never hardcoded ---


def sparse_model_ids(settings: Settings) -> dict[str, str]:
    """vector name -> sparse model id, sorted by name.

    The same mapping MultiSparseEncoder.model_ids builds (pinned by a test),
    derived without loading a single byte of model weights so that creating or
    verifying a collection never depends on a 532MB download.

    Sorted by name so settings.sparse_models ORDER never reaches the collection
    schema or the manifest - matching config_hash, which sorts the list too.
    """
    return dict(sorted((sparse_vector_name(m), m) for m in settings.sparse_models))


def sparse_schema(settings: Settings) -> dict[str, models.SparseVectorParams]:
    """sparse_vectors_config: one entry per configured name, each with ITS OWN
    modifier.

    The modifier is per-model and the two configured models genuinely differ -
    bm25 needs IDF (fastembed emits term frequencies only and leaves IDF to
    Qdrant), splade must NOT have it (its weights are learned and final, so IDF
    would count term rarity twice). Both resolutions are read off fastembed's
    own model description by embedding.sparse_modifier rather than assumed
    here. Applying one modifier collection-wide is the silent-wrong-ranking bug
    this function exists to prevent.
    """
    return {
        name: models.SparseVectorParams(modifier=sparse_modifier(model_id))
        for name, model_id in sparse_model_ids(settings).items()
    }


def resolve_dense_revision(model_id: str) -> str | None:
    """Commit sha of the locally cached dense model, or None if unresolvable.

    Answers the one staleness question settings cannot: a floating HF tag can
    be re-pointed at new weights, which changes every vector in the collection
    while config_hash - computed from settings - stays identical.

    Reads the local HF cache only (local_files_only=True), so it never touches
    the network and never triggers a download. None is a normal outcome (model
    loaded from a path outside the hub cache, or not cached yet) and must stay
    non-fatal: see the asymmetry in manifest_diff, where an unknown revision is
    skipped rather than treated as a mismatch.
    """
    try:
        from huggingface_hub import snapshot_download

        # In the hub cache layout the snapshot directory IS named for the commit.
        return Path(snapshot_download(model_id, local_files_only=True)).name
    # Broad: a cache miss, an offline hub, a local path and a bad id all surface
    # differently here, and none of them should fail an ingest over a label.
    except Exception as exc:
        logger.debug("dense revision for %r unresolved: %s", model_id, exc)
        return None


# --- manifest ---


class ChunkerSpec(BaseModel):
    """How the corpus was cut, plus how chunk text was BUILT.

    `impl` is not a setting, and that is the point. config_hash covers settings
    only, so a change to the way chunk text is produced (chunking.py's pending
    switch to slicing the original text by character offsets instead of
    decoding tokens back) rewrites every split chunk while leaving every
    setting - and the collection name - untouched. `impl` is what makes those
    two ingests distinguishable; chunking.CHUNK_TEXT_IMPL is its source.

    Deliberately NOT folded into config_hash: that would change the collection
    name on every implementation tweak and orphan valid collections. A manifest
    field fails loudly in check() instead, which is the behaviour we want.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    strategy: str
    size: int
    overlap: int
    threshold: int
    tokenizer_id: str
    impl: str

    @classmethod
    def from_settings(cls, settings: Settings) -> ChunkerSpec:
        return cls(
            strategy=settings.chunk_strategy,
            size=settings.chunk_size,
            overlap=settings.chunk_overlap,
            threshold=settings.chunk_threshold_tokens,
            tokenizer_id=settings.tokenizer_id,
            impl=CHUNK_TEXT_IMPL,
        )


class Manifest(BaseModel):
    """What a collection holds, and whether it finished.

    Stored in the collection's own metadata, so it cannot be separated from the
    data it describes. Every field is either settings-derived (and therefore
    reproducible from a config) or a measured fact about the corpus that
    settings cannot express.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    schema_version: int = MANIFEST_SCHEMA_VERSION

    experiment: str
    dataset: str

    # The corpus itself: settings describe how documents are processed, never
    # what they contain, so a swapped or re-downloaded corpus is otherwise
    # invisible.
    corpus_fingerprint: str
    doc_count: int
    # From chunking.estimate_chunk_count, which runs the real chunker over the
    # real documents. It is NOT doc_count: 38 FiQA documents are empty and
    # produce zero chunks while 2,769 split into several, so a
    # count == doc_count completeness test can never pass.
    expected_chunks: int
    # --limit is debugging-only, but a 10-doc collection is not the same
    # dataset as a 57k one, and both carry the same config_hash. Recorded so a
    # limited ingest can never be mistaken for a full one.
    limit: int | None = None

    dense_model: str
    dense_revision: str | None = None
    dense_dim: int
    distance: str
    normalized: bool

    # vector name -> model id. The NAME is collection schema; recording the id
    # it was written by is what catches a name quietly re-pointed at a
    # different model.
    sparse_models: dict[str, str]

    chunker: ChunkerSpec
    concat_title: bool
    title_separator: str

    config_hash: str

    # The primary completeness signal. "complete" is written only after the
    # final batch commits, so a killed process provably leaves "ingesting".
    status: IngestStatus = "ingesting"
    created_at: str
    updated_at: str

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        corpus_fingerprint: str,
        doc_count: int,
        expected_chunks: int,
        limit: int | None = None,
        dense_revision: str | None = None,
        status: IngestStatus = "ingesting",
        created_at: str | None = None,
    ) -> Manifest:
        """The manifest an ingest with these settings should write.

        `dense_revision` defaults to whatever the local HF cache resolves; pass
        it explicitly only if the caller already knows it.
        """
        now = _utcnow()
        return cls(
            **_settings_fields(settings, dense_revision=dense_revision),
            corpus_fingerprint=corpus_fingerprint,
            doc_count=doc_count,
            expected_chunks=expected_chunks,
            limit=limit,
            status=status,
            created_at=created_at or now,
            updated_at=now,
        )

    def comparable(self) -> dict[str, Any]:
        """Every field that must agree between a stored ingest and the current
        one - i.e. all of them except the run fields."""
        return {k: v for k, v in self.model_dump().items() if k not in _RUN_FIELDS}


def _settings_fields(settings: Settings, dense_revision: str | None = None) -> dict[str, Any]:
    """Manifest fields that settings (plus the installed dense weights) decide.

    Split out from the corpus fields so check_config() can assert exactly these
    without a corpus at hand - no placeholder values, and nothing asserted that
    the caller could not know.
    """
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "experiment": settings.experiment,
        "dataset": settings.dataset,
        "dense_model": settings.dense_model,
        "dense_revision": (
            dense_revision
            if dense_revision is not None
            else resolve_dense_revision(settings.dense_model)
        ),
        "dense_dim": settings.dense_dim,
        "distance": settings.distance,
        "normalized": settings.normalize_embeddings,
        "sparse_models": sparse_model_ids(settings),
        "chunker": ChunkerSpec.from_settings(settings).model_dump(),
        "concat_title": settings.concat_title,
        "title_separator": settings.title_separator,
        "config_hash": settings.config_hash,
    }


class _Absent:
    """Marker for a field one side does not have, so a diff line reads
    `chunker.impl: stored=<absent>` instead of claiming a None value."""

    def __repr__(self) -> str:
        return "<absent>"


_ABSENT: Final = _Absent()


def _flatten(fields: Mapping[str, Any]) -> dict[str, Any]:
    """Dotted keys for one level of nesting, so a diff can name `chunker.size`
    or `sparse_models.splade` instead of dumping two whole dicts at the user.
    """
    flat: dict[str, Any] = {}
    for key, value in fields.items():
        if isinstance(value, Mapping):
            flat.update({f"{key}.{inner}": v for inner, v in value.items()})
        else:
            flat[key] = value
    return flat


def manifest_diff(stored: Manifest, expected: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """{field: (stored value, expected value)} for every disagreement.

    Scope is driven by the keys `expected` carries: a caller that cannot supply
    the corpus fields simply omits them, rather than asserting a placeholder
    that would have to be remembered as "not really checked".

    dense_revision is compared only when BOTH sides know it. An unresolvable
    revision (offline, or a model loaded from a local path) must not invalidate
    a perfectly good ingest - but two KNOWN and different revisions mean the
    weights moved under the tag, which is exactly what the field is for.
    """
    scope = set(expected)
    have = _flatten({k: v for k, v in stored.model_dump().items() if k in scope})
    want = _flatten(expected)

    diff: dict[str, tuple[Any, Any]] = {}
    for key in sorted(set(have) | set(want)):
        got = have.get(key, _ABSENT)
        wanted = want.get(key, _ABSENT)
        if key == "dense_revision" and (got is None or wanted is None):
            continue
        if got != wanted:
            diff[key] = (got, wanted)
    return diff


# --- points ---


@dataclass(slots=True)
class ChunkPoint:
    """A chunk ready to write: text, its vectors, and provenance."""

    doc_id: str
    chunk_index: int
    text: str
    dense: Sequence[float]
    # vector name -> sparse vector, as MultiSparseEncoder.encode_documents
    # yields it. Qdrant permits a point to omit a named vector, so an empty or
    # partial dict is accepted by the server and silently excludes the chunk
    # from that sparse index - upsert() reports it rather than let it pass.
    sparse: Mapping[str, models.SparseVector] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_point(self) -> models.PointStruct:
        vector: dict[str, Any] = {DENSE: list(self.dense), **self.sparse}
        return models.PointStruct(
            id=point_id(self.doc_id, self.chunk_index),
            vector=vector,
            payload={
                "doc_id": self.doc_id,
                "chunk_index": self.chunk_index,
                "text": self.text,
                **self.metadata,
            },
        )


@dataclass(slots=True, frozen=True)
class SearchHit:
    id: str
    score: float
    text: str
    doc_id: str
    chunk_index: int
    payload: dict[str, Any]

    @classmethod
    def from_scored_point(cls, p: models.ScoredPoint) -> SearchHit:
        payload = p.payload or {}
        return cls(
            id=str(p.id),
            score=p.score,
            text=payload.get("text", ""),
            doc_id=payload.get("doc_id", ""),
            chunk_index=payload.get("chunk_index", -1),
            payload=payload,
        )


# --- state machine ---


class CheckState(StrEnum):
    MISSING = "missing"
    INCOMPLETE = "incomplete"
    COMPLETE = "complete"


@dataclass(frozen=True, slots=True)
class CheckResult:
    """Outcome of check(). A MISMATCH is not a state here - it raises, because
    silently continuing against a stale collection is the failure the manifest
    exists to prevent."""

    state: CheckState
    # Points already stored: the n_done a resume needs. Zero for MISSING.
    points: int = 0
    manifest: Manifest | None = None
    # False when the corpus fields (fingerprint, doc_count, expected_chunks,
    # limit) were not asserted because the caller had no corpus - a COMPLETE
    # from check_config() proves the config matches, not that the corpus does.
    corpus_verified: bool = True

    def __str__(self) -> str:
        expected = self.manifest.expected_chunks if self.manifest else 0
        return (
            f"{self.state.value} ({self.points}/{expected} chunks"
            f"{'' if self.corpus_verified else ', corpus unverified'})"
        )


class CollectionMismatchError(RuntimeError):
    """Existing collection contradicts current settings. Never recovered from
    automatically: the fix is a human changing the config back, choosing a
    config that yields a different collection name, or dropping the collection
    by hand."""


class ManifestError(CollectionMismatchError):
    """The collection exists but its manifest is absent, unreadable, or written
    by a different schema version."""


class ManifestMismatchError(CollectionMismatchError):
    """Stored manifest disagrees with the current config, field by field."""

    def __init__(self, collection_name: str, diff: Mapping[str, tuple[Any, Any]]) -> None:
        self.collection_name = collection_name
        self.diff = dict(diff)
        lines = "\n".join(
            f"  {key}: stored={stored!r} current={current!r}"
            for key, (stored, current) in sorted(self.diff.items())
        )
        super().__init__(
            f"collection {collection_name!r} was ingested with a different "
            f"config:\n{lines}\n"
            f"Nothing has been written. Either restore the config that produced "
            f"it, or change the config so it resolves to a different collection "
            f"name; if this collection is genuinely stale, drop it by hand."
        )


class IncompleteIngestError(RuntimeError):
    """Refused to mark an ingest complete while chunks are missing."""


class QdrantStore:
    def __init__(
        self,
        settings: Settings | None = None,
        client: QdrantClient | None = None,
        collection_name: str | None = None,
    ):
        self.settings = settings or get_settings()
        key = self.settings.qdrant_api_key
        self.client = client or QdrantClient(
            url=self.settings.qdrant_url,
            api_key=key.get_secret_value() if key else None,
            prefer_grpc=self.settings.qdrant_prefer_grpc,
            timeout=int(self.settings.qdrant_timeout),  # client wants int seconds
        )
        # Derived from the ingest config, not a free-form setting: the name
        # carries config_hash, so two incompatible configs can never land in the
        # same collection. The argument overrides it only for a throwaway test
        # collection, or to read one whose name predates this scheme.
        self.collection_name = collection_name or self.settings.collection_name
        # Logged once here so every run makes it obvious which collection it is
        # touching - a stale collection otherwise looks like a quality drop.
        logger.info("store bound to collection %r", self.collection_name)

    # --- lifecycle ---

    def exists(self) -> bool:
        return self.client.collection_exists(self.collection_name)

    def ensure_collection(self, manifest: Manifest | None = None) -> bool:
        """Create the collection if absent; otherwise verify it matches settings.

        Returns True if created. Raises CollectionMismatchError rather than
        writing into a collection whose geometry disagrees with the config - a
        dim, distance or sparse-modifier mismatch produces silently wrong
        rankings, which is far harder to notice than an exception.

        `manifest` is written as PART of the create call, so the collection
        never exists without one: a crash in between would otherwise leave a
        manifest-less collection that check() can only refuse. It is ignored
        when the collection already exists - write_manifest() and
        mark_complete() own it from then on.
        """
        if self.exists():
            self._verify_compatible()
            return False

        sparse = sparse_schema(self.settings)
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                DENSE: models.VectorParams(
                    size=self.settings.dense_dim,
                    distance=_DISTANCE_MAP[self.settings.distance],
                )
            },
            sparse_vectors_config=sparse,
            metadata={_MANIFEST_KEY: manifest.model_dump()} if manifest else None,
        )
        # Payload filters do a full scan without an index. Cheap to add now,
        # annoying to discover as a latency cliff later.
        for payload_field, schema in (
            ("doc_id", models.PayloadSchemaType.KEYWORD),
            ("chunk_index", models.PayloadSchemaType.INTEGER),
        ):
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=payload_field,
                field_schema=schema,
            )
        logger.info(
            "created collection %r (dim=%d, distance=%s, sparse=%s, manifest=%s)",
            self.collection_name,
            self.settings.dense_dim,
            self.settings.distance,
            ", ".join(
                f"{n}:{p.modifier.value if p.modifier else 'none'}" for n, p in sparse.items()
            ),
            "yes" if manifest else "NO",
        )
        return True

    def _verify_compatible(self) -> None:
        """Geometry check, independent of the manifest: what the server says it
        stores versus what settings say it should."""
        info = self.client.get_collection(self.collection_name)
        vectors = info.config.params.vectors
        if not isinstance(vectors, dict) or DENSE not in vectors:
            raise CollectionMismatchError(
                f"collection {self.collection_name!r} has no named vector "
                f"{DENSE!r}; it was likely created with an unnamed vector. "
                f"Hybrid search needs named vectors - recreate the collection."
            )
        actual = vectors[DENSE]
        expected_distance = _DISTANCE_MAP[self.settings.distance]
        if actual.size != self.settings.dense_dim:
            raise CollectionMismatchError(
                f"collection {self.collection_name!r} has dim {actual.size}, "
                f"settings say {self.settings.dense_dim} (dense_model="
                f"{self.settings.dense_model!r}). Recreate the collection or fix "
                f"the model."
            )
        if actual.distance != expected_distance:
            raise CollectionMismatchError(
                f"collection {self.collection_name!r} uses {actual.distance}, "
                f"settings say {expected_distance}."
            )

        stored = info.config.params.sparse_vectors or {}
        wanted = sparse_schema(self.settings)
        missing = sorted(set(wanted) - set(stored))
        if missing:
            # An error, not a warning: sparse names are fixed at creation, so
            # every upsert carrying one of these would be rejected and sparse
            # or hybrid search over them is impossible. Nothing downstream can
            # recover, so there is no value in proceeding.
            raise CollectionMismatchError(
                f"collection {self.collection_name!r} has no sparse vector(s) "
                f"{missing} (present: {sorted(stored)}). Sparse vector names are "
                f"fixed at creation and cannot be added - recreate the collection."
            )
        wrong = {
            name: (_modifier_of(stored[name]), _modifier_of(params))
            for name, params in wanted.items()
            if _modifier_of(stored[name]) != _modifier_of(params)
        }
        if wrong:
            # Also an error. A wrong modifier changes nothing structurally and
            # breaks nothing visibly - it just scores every query wrong: bm25
            # without IDF degenerates to a TF dot product, splade with IDF
            # counts term rarity twice. That is the worst failure mode here.
            raise CollectionMismatchError(
                f"collection {self.collection_name!r} scores sparse vectors with "
                f"the wrong modifier: "
                + ", ".join(
                    f"{name} is {have.value}, should be {want.value}"
                    for name, (have, want) in sorted(wrong.items())
                )
                + ". Rankings would be silently wrong - recreate the collection."
            )
        extra = sorted(set(stored) - set(wanted))
        if extra:
            # Harmless (nothing writes or reads them) but it means the
            # collection was built from a different sparse_models list than the
            # one in play, which config_hash should have made impossible.
            logger.warning(
                "collection %r carries sparse vector(s) %s that settings do not "
                "configure; they will be neither written nor searched",
                self.collection_name,
                extra,
            )

    def drop_collection(self) -> bool:
        """Delete the collection and every vector in it. Irreversible -
        re-embedding the corpus is the only way back. Callers should confirm
        with a human first; nothing in this codebase calls it automatically.
        """
        logger.warning("dropping collection %r and all its points", self.collection_name)
        return self.client.delete_collection(self.collection_name)

    # --- manifest ---

    def read_manifest(self) -> Manifest | None:
        """The stored manifest, or None if the collection carries none.

        Raises ManifestError when one is present but cannot be trusted - wrong
        schema version, or unparseable. Reinterpreting either would bless a
        stale ingest as current, which is the one outcome worth failing for.
        """
        raw = self._metadata().get(_MANIFEST_KEY)
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ManifestError(
                f"collection {self.collection_name!r} has a {type(raw).__name__} "
                f"under metadata[{_MANIFEST_KEY!r}], not a manifest object."
            )
        # Checked before validation: a future schema may rename or drop fields,
        # and a ValidationError would hide the real reason behind field noise.
        version = raw.get("schema_version")
        if version != MANIFEST_SCHEMA_VERSION:
            raise ManifestError(
                f"collection {self.collection_name!r} has a manifest at schema "
                f"version {version!r}; this code reads {MANIFEST_SCHEMA_VERSION}. "
                f"Refusing to guess at the older layout."
            )
        try:
            return Manifest.model_validate(raw)
        except ValidationError as exc:
            raise ManifestError(
                f"collection {self.collection_name!r} has an unreadable manifest: {exc}"
            ) from exc

    def write_manifest(self, manifest: Manifest) -> Manifest:
        """Replace the stored manifest, stamping updated_at. Returns what was
        written.

        A metadata update merges at the top level, and the manifest occupies a
        single key, so this is a whole-document replace: no field from a
        previous write survives.
        """
        written = manifest.model_copy(update={"updated_at": _utcnow()})
        self.client.update_collection(
            collection_name=self.collection_name,
            metadata={_MANIFEST_KEY: written.model_dump()},
        )
        return written

    def mark_complete(self) -> Manifest:
        """Flip status to "complete". Call ONLY after the final batch commits.

        status is the primary resume signal, so a process killed mid-ingest must
        provably leave "ingesting" behind - which only holds if nothing writes
        "complete" early.

        Refuses while chunks are missing: writing "complete" over a short
        collection is precisely the lie check() then has to defend against.

        Read-modify-write, because Qdrant has no compare-and-set on collection
        metadata. Two ingests racing on one collection can lose one another's
        fields - they are already incoherent, and this does not make them safe.
        """
        stored = self.read_manifest()
        if stored is None:
            raise ManifestError(
                f"collection {self.collection_name!r} has no manifest to "
                f"complete; it was not created by this code path."
            )
        points = self.count()
        if points < stored.expected_chunks:
            raise IncompleteIngestError(
                f"refusing to mark {self.collection_name!r} complete: {points} "
                f"chunks stored, manifest expects {stored.expected_chunks}. "
                f"status stays {stored.status!r} so the next run resumes."
            )
        written = self.write_manifest(stored.model_copy(update={"status": "complete"}))
        logger.info("collection %r marked complete (%d chunks)", self.collection_name, points)
        return written

    def check(self, expected: Manifest) -> CheckResult:
        """Full check against a manifest the caller built from settings AND the
        corpus it is about to ingest.

        MISSING    -> caller does a full ingest
        INCOMPLETE -> caller resumes (result.points is how much is already in)
        COMPLETE   -> caller skips to retrieval
        and a mismatch RAISES, naming every field that differs.
        """
        return self._check(expected.comparable())

    def check_config(self) -> CheckResult:
        """The same state machine, asserting only what settings can prove.

        For callers that must not pay for a corpus download and a full
        chunking pass just to run a query - the corpus fields are left
        unasserted (result.corpus_verified is False) and everything settings
        determine, config_hash included, is still checked.
        """
        return self._check(_settings_fields(self.settings), corpus_verified=False)

    def _check(self, expected: Mapping[str, Any], corpus_verified: bool = True) -> CheckResult:
        if not self.exists():
            return CheckResult(CheckState.MISSING, corpus_verified=corpus_verified)

        # Geometry first: it is a structural truth independent of any manifest,
        # and a dim or modifier mismatch is the louder, less recoverable error.
        self._verify_compatible()

        stored = self.read_manifest()
        if stored is None:
            raise ManifestError(
                f"collection {self.collection_name!r} exists but carries no "
                f"manifest, so neither its corpus nor its completeness can be "
                f"established. It predates manifests or was written by "
                f"something else; drop it by hand or point elsewhere."
            )
        diff = manifest_diff(stored, expected)
        if diff:
            raise ManifestMismatchError(self.collection_name, diff)

        points = self.count()
        if stored.status != "complete":
            return CheckResult(CheckState.INCOMPLETE, points, stored, corpus_verified)
        if points < stored.expected_chunks:
            # Belt and braces. status says the ingest finished, the point count
            # says otherwise - points were deleted, or something wrote
            # "complete" early. Resume is the safe reading of that.
            logger.warning(
                "collection %r is marked complete but holds %d of %d expected "
                "chunks; treating it as incomplete",
                self.collection_name,
                points,
                stored.expected_chunks,
            )
            return CheckResult(CheckState.INCOMPLETE, points, stored, corpus_verified)
        return CheckResult(CheckState.COMPLETE, points, stored, corpus_verified)

    def _metadata(self) -> dict[str, Any]:
        meta = self.client.get_collection(self.collection_name).config.metadata
        return dict(meta) if meta else {}

    # --- writes ---

    def upsert(self, points: Sequence[ChunkPoint], batch_size: int = 128) -> int:
        """Write chunks in batches. Idempotent: deterministic IDs mean a repeat
        run overwrites rather than duplicates.

        Not atomic across batches - a mid-run failure leaves earlier batches
        committed. That's recoverable precisely because IDs are deterministic:
        just re-run.

        Sparse coverage is checked here because Qdrant will not do it. An
        unknown vector name is rejected outright (it would fail the whole batch
        server-side with a worse message); a MISSING one is accepted by the
        server and silently drops that chunk out of the sparse index, so it is
        counted and reported once per call.
        """
        names = set(sparse_model_ids(self.settings))
        absent: Counter[str] = Counter()
        written = 0
        for batch in _batched(points, batch_size):
            structs = []
            for p in batch:
                unknown = sorted(set(p.sparse) - names)
                if unknown:
                    raise ValueError(
                        f"chunk {p.doc_id}:{p.chunk_index} carries sparse vector(s) "
                        f"{unknown}, which this collection has no name for "
                        f"(configured: {sorted(names)})"
                    )
                absent.update(names - set(p.sparse))
                structs.append(p.to_point())
            self.client.upsert(
                collection_name=self.collection_name,
                points=structs,
                wait=True,  # don't report success before it's durable
            )
            written += len(batch)
            logger.debug("upserted %d/%d", written, len(points))
        if absent:
            logger.warning(
                "wrote chunks missing a configured sparse vector (%s of %d); those "
                "chunks are unreachable by that sparse index and by any hybrid "
                "search using it",
                ", ".join(f"{name}: {n}" for name, n in sorted(absent.items())),
                len(points),
            )
        return written

    def delete_doc(self, doc_id: str) -> None:
        """Remove every chunk of one document. Used when re-ingesting a
        document whose chunk count shrank - stale tail chunks would otherwise
        survive under their old deterministic IDs.
        """
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))
                    ]
                )
            ),
            wait=True,
        )

    def count(self) -> int:
        return self.client.count(self.collection_name, exact=True).count

    def existing_doc_ids(self, batch_size: int = 4096) -> set[str]:
        """Every doc_id with at least one chunk stored, for resume.

        CAVEAT the caller must honour: this proves a document has SOME chunk
        stored, not all of them. A process killed mid-document leaves a partial
        document that this reports as done, and a resume that skips it would
        drop those chunks permanently. The fix belongs to ingest: upsert a
        document's chunks within a single call, never split across batches.

        Payload is narrowed to doc_id and vectors are excluded, so this moves
        ids rather than 1024-float vectors - cheap enough at ~57k docs.
        """
        seen: set[str] = set()
        unidentified = 0
        # Any: the client returns int | str | UUID | grpc PointId | None here,
        # and it is only ever handed straight back to scroll().
        offset: Any = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=batch_size,
                offset=offset,
                with_payload=["doc_id"],
                with_vectors=False,
            )
            for record in records:
                value = (record.payload or {}).get("doc_id")
                if isinstance(value, str) and value:
                    seen.add(value)
                else:
                    unidentified += 1
            if offset is None:
                break
        if unidentified:
            logger.warning(
                "%d point(s) in %r carry no doc_id and cannot be matched to the "
                "corpus; resume will treat their documents as missing",
                unidentified,
                self.collection_name,
            )
        return seen

    # --- reads ---

    def dense_search(
        self,
        vector: Sequence[float],
        limit: int | None = None,
        query_filter: models.Filter | None = None,
    ) -> list[SearchHit]:
        res = self.client.query_points(
            collection_name=self.collection_name,
            query=list(vector),
            using=DENSE,
            limit=limit or self.settings.dense_k,
            query_filter=query_filter,
            with_payload=True,
        )
        return [SearchHit.from_scored_point(p) for p in res.points]

    def sparse_search(
        self,
        name: str,
        vector: models.SparseVector,
        limit: int | None = None,
        query_filter: models.Filter | None = None,
    ) -> list[SearchHit]:
        """`name` is required and has no default: with several sparse vectors in
        one collection, a default would quietly pick which index gets measured.
        """
        res = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            using=name,
            limit=limit or self.settings.sparse_k,
            query_filter=query_filter,
            with_payload=True,
        )
        return [SearchHit.from_scored_point(p) for p in res.points]

    def hybrid_search(
        self,
        dense_vector: Sequence[float],
        sparse: Mapping[str, models.SparseVector],
        limit: int | None = None,
        dense_k: int | None = None,
        sparse_k: int | None = None,
        fusion: FusionMethod = "rrf",
        query_filter: models.Filter | None = None,
    ) -> list[SearchHit]:
        """Dense and every supplied sparse branch, fused server-side in one
        round trip.

        `sparse` is a mapping so one call covers dense+bm25, dense+splade and
        dense+bm25+splade - which is the whole reason the sparse vectors share
        a collection. Each name becomes its own prefetch with its own index;
        pass just the ones a config is meant to measure.

        RRF fuses by rank, so the branches' incomparable score scales never
        have to be reconciled; DBSF normalizes raw scores instead and can beat
        RRF when every branch is well calibrated. Worth measuring both.

        `limit` is the post-fusion cut. Keep it wide (rerank_top_n) when a
        reranker runs downstream - the reranker can only reorder what fusion
        hands it, so a tight limit here permanently caps final quality.
        """
        if not sparse:
            raise ValueError(
                "hybrid_search needs at least one sparse branch; use "
                "dense_search for a dense-only query"
            )
        prefetch = [
            models.Prefetch(
                query=list(dense_vector),
                using=DENSE,
                limit=dense_k or self.settings.dense_k,
                filter=query_filter,
            )
        ]
        # Sorted so the prefetch order - and therefore RRF's tie-breaking - does
        # not depend on dict insertion order at the call site.
        prefetch += [
            models.Prefetch(
                query=sparse[name],
                using=name,
                limit=sparse_k or self.settings.sparse_k,
                filter=query_filter,
            )
            for name in sorted(sparse)
        ]
        res = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=_FUSION_MAP[fusion]),
            limit=limit or self.settings.rerank_top_n,
            with_payload=True,
        )
        return [SearchHit.from_scored_point(p) for p in res.points]


def _modifier_of(params: models.SparseVectorParams) -> models.Modifier:
    """Qdrant reports an explicit "none" today, but an older collection (or a
    client default) can leave the field unset - which means the same thing.
    Normalized here so the comparison is never a false mismatch."""
    return params.modifier or models.Modifier.NONE


def _batched(seq: Sequence[ChunkPoint], n: int) -> Iterator[Sequence[ChunkPoint]]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]
