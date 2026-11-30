"""Dense and sparse encoders.

Both are asymmetric: a query is encoded differently from a document. Getting
that wrong degrades retrieval quietly - nothing errors, recall just drops - so
the asymmetry is explicit in the method names here rather than left to a flag.

Sparse is plural. One collection carries a named sparse vector per model
("bm25", "splade"), so the dense side is embedded once and the retrieval
permutations become nearly free. The names are the collection's schema: they
are fixed at creation and not retrofittable.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from qdrant_client import models

from config import Settings, get_settings

if TYPE_CHECKING:
    from fastembed import SparseTextEmbedding
    from sentence_transformers import SentenceTransformer

    # Structural, TYPE_CHECKING-only: the chunker defines the tokenizer contract
    # (see chunking.Tokenizer) and `DenseEncoder.tokenizer` exists to satisfy it.
    # No runtime import, so there is no dependency cycle.
    from chunking import Tokenizer

logger = logging.getLogger(__name__)

# Called with the number of texts finished, after each internal batch.
ProgressCallback = Callable[[int], None]

# Prompts for models that need an instruction prefix but don't always ship one
# in their ST config. Only applied when the loaded model has none of its own -
# applying both would double-prefix and corrupt the embedding.
#
# bge-m3 is deliberately absent: it is trained WITHOUT instructions, so adding
# one makes it worse. Prefix requirements are per-model facts, not conventions.
FALLBACK_PROMPTS: dict[str, dict[str, str]] = {
    "intfloat/multilingual-e5-large": {"query": "query: ", "document": "passage: "},
    "intfloat/e5-large-v2": {"query": "query: ", "document": "passage: "},
    "BAAI/bge-large-en-v1.5": {
        "query": "Represent this sentence for searching relevant passages: ",
        "document": "",
    },
    "BAAI/bge-base-en-v1.5": {
        "query": "Represent this sentence for searching relevant passages: ",
        "document": "",
    },
    "BAAI/bge-small-en-v1.5": {
        "query": "Represent this sentence for searching relevant passages: ",
        "document": "",
    },
}

BM25_MODEL = "Qdrant/bm25"
SPLADE_MODEL = "prithivida/Splade_PP_en_v1"

# fastembed model id -> the sparse vector name it is stored under. The NAME is
# part of the collection schema, so re-pointing one of these at a different
# model silently changes what a stored vector means while the collection (and
# its config_hash) claims otherwise. Add names; don't repoint them.
#
# SPLADE is opt-in, not default: 532MB of ONNX running on CPU in fastembed (no
# MPS backend), against BM25's Rust stemmer which is effectively instant.
SPARSE_VECTOR_NAMES: dict[str, str] = {
    BM25_MODEL: "bm25",
    SPLADE_MODEL: "splade",
}


class DimMismatchError(RuntimeError):
    """Loaded model's real dim contradicts settings.dense_dim."""


class UnknownSparseModelError(RuntimeError):
    """A configured sparse model has no vector name, so nothing can store it."""


class DenseEncoder:
    """Wraps a SentenceTransformer, pinned to the configured device and dim."""

    def __init__(self, settings: Settings | None = None, model: SentenceTransformer | None = None):
        from sentence_transformers import SentenceTransformer

        self.settings = settings or get_settings()
        self.device = self.settings.resolve_device()

        if model is not None:
            self.model = model
        else:
            name = self.settings.dense_model
            self.model = SentenceTransformer(name, device=self.device)
            self._apply_fallback_prompts(name)

        self._verify_dim()
        logger.info(
            "dense encoder ready: %s on %s (dim=%d, prompts=%s)",
            self.settings.dense_model,
            self.device,
            self.dim,
            sorted(self.model.prompts) or "none",
        )

    def _apply_fallback_prompts(self, name: str) -> None:
        """Fill in instruction prefixes the model needs but doesn't supply.

        Checked per-key by VALUE, not by whether `prompts` exists. bge models
        ship `{"query": "", "document": ""}` - the keys are present but empty,
        so a truthiness check on the dict passes while the actual prefix is
        missing, and the model silently loses its query instruction. That costs
        real recall and raises no error.
        """
        wanted = FALLBACK_PROMPTS.get(name)
        if not wanted:
            return  # e.g. bge-m3: trained without instructions, correctly absent
        # ST types prompts as str | None, so match that rather than narrowing.
        own: dict[str, str | None] = dict(self.model.prompts or {})
        merged: dict[str, str | None] = dict(own)
        for role, prefix in wanted.items():
            if not own.get(role):  # absent OR empty string
                merged[role] = prefix
        if merged != own:
            filled = sorted(r for r in merged if merged[r] != own.get(r))
            logger.info("model %r: applied fallback prompt(s) for %s", name, filled)
            self.model.prompts = merged

    @property
    def dim(self) -> int:
        # Renamed in sentence-transformers 6.x; keep the old name as fallback
        # so this doesn't break on either side of the rename.
        getter = getattr(self.model, "get_embedding_dimension", None) or (
            self.model.get_sentence_embedding_dimension
        )
        d: int | None = getter()
        if d is None:  # pragma: no cover - only for exotic pooling configs
            raise DimMismatchError(f"{self.settings.dense_model!r} reports no embedding dim")
        return d

    @property
    def tokenizer(self) -> Tokenizer:
        """This model's own tokenizer - the only correct one to chunk with.

        Chunk boundaries are token offsets, and the only count that describes
        what this model will actually process is its own tokenizer's. A generic
        one agrees closely enough to look right and disagrees exactly on the
        long documents near the limit, where the model truncates silently.
        Exposed here so the call site cannot reach for anything else:

            chunker = TokenChunker(dense.tokenizer, settings)

        ST types this as Any; the annotation narrows it to the slice chunking
        actually uses.
        """
        tok: Tokenizer = self.model.tokenizer
        return tok

    def _verify_dim(self) -> None:
        """Catch a config/model disagreement here, before any vector is written.

        config.KNOWN_DENSE_DIMS is a hardcoded table and can go stale; this is
        the authoritative check against the actual loaded weights.
        """
        if self.dim != self.settings.dense_dim:
            raise DimMismatchError(
                f"{self.settings.dense_model!r} produces {self.dim}-dim vectors "
                f"but settings.dense_dim={self.settings.dense_dim}. Fix the "
                f"setting (and recreate the collection) before ingesting."
            )

    def encode_documents(
        self,
        texts: Sequence[str],
        show_progress: bool = False,
        progress: ProgressCallback | None = None,
    ) -> list[list[float]]:
        """Embed documents, in input order.

        `progress` is for driving one bar across a whole ingest: it is called
        with the number of texts finished after each sub-batch of
        embed_batch_size.

        Sub-batching has to preserve ST's length sorting to be affordable. ST
        sorts its whole input by length so each batch pads to a similar
        maximum; handing it pre-cut slices of the caller's arbitrary order
        throws that away and costs HALF the throughput (measured, bge-m3/MPS,
        512 real FiQA chunks: 17.2 docs/sec one call vs 8.5 naively
        sub-batched). So the sub-batches are cut in length order here and the
        vectors scattered back into input order - which takes the cost of
        progress reporting to nothing: 20.0 vs 20.0 docs/sec over 1024 chunks.
        """
        items = list(texts)
        if not items:
            return []
        if progress is None:
            return self._encode_documents(items, show_progress)

        # len(text) is ST's own proxy for sequence length, and it only has to
        # group similar lengths together - ST re-sorts within each sub-batch.
        order = sorted(range(len(items)), key=lambda i: -len(items[i]))
        step = self.settings.embed_batch_size
        # Keyed by input index rather than appended: the sub-batches are
        # encoded out of order. `order` is a permutation, so every index is
        # written exactly once and the final lookup cannot miss.
        scattered: dict[int, list[float]] = {}
        for start in range(0, len(order), step):
            idx = order[start : start + step]
            vectors = self._encode_documents([items[i] for i in idx], show_progress=False)
            for i, vector in zip(idx, vectors, strict=True):
                scattered[i] = vector
            progress(len(idx))
        return [scattered[i] for i in range(len(items))]

    def _encode_documents(self, texts: list[str], show_progress: bool) -> list[list[float]]:
        out: Any = self.model.encode_document(
            texts,
            batch_size=self.settings.embed_batch_size,
            # Must match what encode_query does, and what the collection was
            # ingested with - settings.config_hash is what enforces the latter.
            normalize_embeddings=self.settings.normalize_embeddings,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return [v.tolist() for v in out]

    def encode_query(self, text: str) -> list[float]:
        out: Any = self.model.encode_query(
            text,
            normalize_embeddings=self.settings.normalize_embeddings,
            # Explicitly off. Left unset, ST shows a bar whenever the root
            # logger is at INFO - which every entry point here sets - so a
            # sweep's 648 query encodings print 648 one-batch progress bars
            # interleaved with the sweep's own. One query has no progress to
            # report in the first place.
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return list(out.tolist())


def sparse_vector_name(model_id: str) -> str:
    """The sparse vector name `model_id` is stored under.

    Raises rather than deriving a name from the model id: the name is the
    collection's schema, and a generated one would change with any upstream
    model rename and orphan every vector already written under the old spelling.
    """
    try:
        return SPARSE_VECTOR_NAMES[model_id]
    except KeyError:
        raise UnknownSparseModelError(
            f"sparse model {model_id!r} has no vector name. Known: "
            f"{sorted(SPARSE_VECTOR_NAMES)}. Add it to SPARSE_VECTOR_NAMES "
            f"(and verify its Qdrant modifier - see sparse_modifier) before "
            f"configuring it."
        ) from None


def sparse_modifier(model_id: str) -> models.Modifier:
    """The Qdrant sparse-index modifier `model_id`'s vectors must be scored with.

    VERIFIED, and the two models genuinely differ - copying BM25's config to
    SPLADE degrades ranking silently:

      Qdrant/bm25               -> Modifier.IDF
        fastembed emits the term-frequency half of BM25 only and leaves IDF to
        Qdrant, which computes it per shard at query time. Declared upstream as
        `requires_idf=True`, and bm25.py's own docstring says "expected to be
        used with modifier='idf'". Without it the sparse leg is a plain TF dot
        product: common and rare terms weigh the same.

      prithivida/Splade_PP_en_v1 -> Modifier.NONE
        SPLADE emits LEARNED FINAL weights - log1p(relu(logits)) max-pooled over
        the sequence - which already encode corpus-level term importance. Adding
        IDF on top counts rarity twice. Declared upstream with `requires_idf`
        unset.

    Read off fastembed's own model description rather than hardcoded, since
    fastembed is what produces the vectors; tests pin the two resolutions above
    so an upstream flag change fails loudly instead of changing a collection's
    geometry.
    """
    from fastembed import SparseTextEmbedding

    for desc in SparseTextEmbedding.list_supported_models():
        if desc.get("model") == model_id:
            return models.Modifier.IDF if desc.get("requires_idf") else models.Modifier.NONE
    raise UnknownSparseModelError(
        f"fastembed does not list sparse model {model_id!r}, so its IDF "
        f"requirement cannot be verified. Refusing to guess a modifier."
    )


class MultiSparseEncoder:
    """One sparse encoder per configured model, keyed by vector name.

    Models come from settings.sparse_models and nowhere else, so there is no
    second place a sparse model id can be configured - settings.config_hash
    covers that list, and a scalar override would let this write vectors the
    hash (and therefore the collection name) does not describe.

    BM25 is strongly asymmetric: documents carry TF-weighted values, queries
    carry term indices only. SPLADE is symmetric - it expands both sides the
    same way. Rather than special-case either, both go through fastembed's
    `query_embed`, which is where each model declares its own query path: BM25
    overrides it, SPLADE deliberately does not.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        models_by_name: dict[str, SparseTextEmbedding] | None = None,
    ):
        self.settings = settings or get_settings()
        # Sorted by vector name so iteration order (and therefore log output
        # and batch zipping) is independent of how sparse_models was listed.
        self.model_ids: dict[str, str] = dict(
            sorted((sparse_vector_name(m), m) for m in self.settings.sparse_models)
        )

        if models_by_name is not None:
            missing = sorted(set(self.model_ids) - set(models_by_name))
            if missing:
                raise UnknownSparseModelError(
                    f"no model supplied for configured sparse vector(s) {missing}"
                )
            self.models = {name: models_by_name[name] for name in self.model_ids}
        else:
            from fastembed import SparseTextEmbedding

            # cache_dir is passed explicitly, never left to fastembed: its
            # default is tempfile.gettempdir()/fastembed_cache, which the OS
            # evicts. See settings.fastembed_cache_dir.
            cache_dir = str(self.settings.fastembed_cache_dir.expanduser())
            self.models = {
                name: SparseTextEmbedding(model_name=model_id, cache_dir=cache_dir)
                for name, model_id in self.model_ids.items()
            }

        # Logged at startup because which sparse models are loaded decides what
        # the collection can be searched with, SPLADE's cost is not subtle, and
        # the cache path is the difference between a warm start and a 532MB
        # download - all three are things you want in the ingest log.
        logger.info(
            "sparse encoders ready (cache=%s): %s",
            self.settings.fastembed_cache_dir,
            ", ".join(
                f"{name}={model_id} (modifier={sparse_modifier(model_id).value})"
                for name, model_id in self.model_ids.items()
            ),
        )

    @property
    def names(self) -> tuple[str, ...]:
        """Vector names this encoder emits - exactly the collection's sparse schema."""
        return tuple(self.model_ids)

    @property
    def modifiers(self) -> dict[str, models.Modifier]:
        """name -> modifier, for sparse_vectors_config at collection creation."""
        return {name: sparse_modifier(model_id) for name, model_id in self.model_ids.items()}

    @staticmethod
    def _to_qdrant(emb: Any) -> models.SparseVector:
        return models.SparseVector(
            indices=emb.indices.tolist(),
            values=emb.values.tolist(),
        )

    def encode_documents(
        self, texts: Sequence[str], progress: ProgressCallback | None = None
    ) -> list[dict[str, models.SparseVector]]:
        """One dict of {vector name: sparse vector} per input text, in order.

        `progress` is called with the number of texts finished after each
        sub-batch; unlike the dense path there is no cost to it, so ingest can
        use it freely. It matters most with SPLADE, which is slow enough on CPU
        that a whole-corpus call would look hung.
        """
        items = list(texts)
        if not items:
            return []
        out: list[dict[str, models.SparseVector]] = []
        step = self.settings.embed_batch_size
        for start in range(0, len(items), step):
            batch = items[start : start + step]
            out.extend(self._encode_batch(batch))
            if progress is not None:
                progress(len(batch))
        return out

    def _encode_batch(self, batch: list[str]) -> list[dict[str, models.SparseVector]]:
        """Transpose per-model results into per-text dicts.

        strict=True on the zip: fastembed yields one embedding per input, and a
        model that yielded fewer would otherwise shift every subsequent text's
        vectors onto the wrong text - wrong results, no error.
        """
        per_model: list[list[models.SparseVector]] = []
        for name, model in self.models.items():
            vectors = [self._to_qdrant(e) for e in model.embed(batch)]
            if len(vectors) != len(batch):
                raise RuntimeError(
                    f"sparse model {name!r} returned {len(vectors)} vectors for "
                    f"{len(batch)} texts; cannot align them"
                )
            per_model.append(vectors)
        return [dict(zip(self.models, row, strict=True)) for row in zip(*per_model, strict=True)]

    def encode_query(self, text: str) -> dict[str, models.SparseVector]:
        """Uses query_embed, NOT embed, for every model.

        For BM25 that is the asymmetric path - document TF weighting applied to
        a query skews scoring, and IDF is Qdrant's job, server-side. For SPLADE
        query_embed falls through to embed by design, because SPLADE is
        symmetric. Deferring to the model keeps that a per-model fact.
        """
        out: dict[str, models.SparseVector] = {}
        for name, model in self.models.items():
            embs = list(model.query_embed(text))
            if not embs:  # pragma: no cover - fastembed always yields one per input
                raise RuntimeError(f"sparse model {name!r} returned nothing for {text!r}")
            out[name] = self._to_qdrant(embs[0])
        return out
