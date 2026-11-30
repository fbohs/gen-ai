"""Encoder wiring, and the handful of facts that are only true at runtime.

Two layers. Most tests inject stand-ins and download nothing - what they cover
is the plumbing, which is exactly where a silent retrieval-quality bug hides: a
normalization flag that never reaches encode(), a sparse model id read from
somewhere config_hash does not cover, or a batching reorder that hands text N
the vector for text M.

The `slow` layer loads bge-small (130MB) because three of the claims this module
makes cannot be checked against a stub: that the query prompt actually changes
the embedding, that vectors come back unit-length, and that BM25 weights
documents and queries differently. bge-small, not bge-m3 - same code paths, 1/16
the download.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import models as qmodels

from config import Settings
from embedding import (
    BM25_MODEL,
    SPLADE_MODEL,
    DenseEncoder,
    DimMismatchError,
    MultiSparseEncoder,
    UnknownSparseModelError,
    sparse_modifier,
    sparse_vector_name,
)

DIM = 1024
SMALL = "BAAI/bge-small-en-v1.5"
SMALL_DIM = 384


class _FakeVector:
    """Stands in for a numpy row; the encoders only ever call .tolist()."""

    def __init__(self, values: list[float] | None = None) -> None:
        self._values = values if values is not None else [0.0] * DIM

    def tolist(self) -> list[float]:
        return self._values


class _StubDenseModel:
    """Records the kwargs sentence-transformers would have received.

    Vectors encode the text's length, so a batching bug that pairs a vector
    with the wrong text is visible rather than invisible.
    """

    def __init__(self, dim: int = DIM) -> None:
        self.prompts: dict[str, str] = {}
        self.tokenizer = object()
        self._dim = dim
        self.doc_calls: list[dict[str, Any]] = []
        self.query_calls: list[dict[str, Any]] = []
        self.doc_batches: list[list[str]] = []

    def get_embedding_dimension(self) -> int:
        return self._dim

    def encode_document(self, texts: list[str], **kwargs: Any) -> list[_FakeVector]:
        self.doc_calls.append(kwargs)
        self.doc_batches.append(list(texts))
        return [_FakeVector([float(len(t))] * self._dim) for t in texts]

    def encode_query(self, text: str, **kwargs: Any) -> _FakeVector:
        self.query_calls.append(kwargs)
        return _FakeVector()


def _dense(**overrides: Any) -> tuple[DenseEncoder, _StubDenseModel]:
    stub = _StubDenseModel()
    settings = Settings(device="cpu", **overrides)
    return DenseEncoder(settings=settings, model=stub), stub  # type: ignore[arg-type]


class _StubSparseModel:
    """fastembed's two-method contract, with deliberately different weights.

    embed() returns per-text values; query_embed() returns 1.0s, mirroring
    BM25. A wiring bug that routes a query through embed() therefore shows up
    as the wrong values, not just a different code path.
    """

    def __init__(self, offset: int = 0) -> None:
        self.offset = offset

    def embed(self, texts: list[str]) -> list[Any]:
        return [_SparseEmb([len(t) + self.offset], [float(len(t))]) for t in texts]

    def query_embed(self, query: str) -> list[Any]:
        return [_SparseEmb([len(query) + self.offset], [1.0])]


class _SparseEmb:
    def __init__(self, indices: list[int], values: list[float]) -> None:
        self.indices = _Arr(indices)
        self.values = _Arr(values)


class _Arr(list[Any]):
    def tolist(self) -> list[Any]:
        return list(self)


def _sparse(models_by_name: dict[str, Any] | None = None, **overrides: Any) -> MultiSparseEncoder:
    settings = Settings(**overrides)
    supplied = models_by_name or {
        name: _StubSparseModel(offset=i)
        for i, name in enumerate(sparse_vector_name(m) for m in settings.sparse_models)
    }
    return MultiSparseEncoder(settings=settings, models_by_name=supplied)


# --- dense wiring -----------------------------------------------------------


class TestDenseNormalization:
    @pytest.mark.parametrize("normalize", [True, False])
    def test_setting_reaches_both_encode_paths(self, normalize: bool) -> None:
        enc, stub = _dense(normalize_embeddings=normalize)
        enc.encode_documents(["a", "b"])
        enc.encode_query("q")
        assert stub.doc_calls[0]["normalize_embeddings"] is normalize
        assert stub.query_calls[0]["normalize_embeddings"] is normalize

    def test_documents_and_queries_agree(self) -> None:
        # Normalizing one side but not the other makes every score incomparable.
        enc, stub = _dense()
        enc.encode_documents(["a"])
        enc.encode_query("q")
        assert (
            stub.doc_calls[0]["normalize_embeddings"] == stub.query_calls[0]["normalize_embeddings"]
        )

    def test_batch_size_from_settings(self) -> None:
        enc, stub = _dense(embed_batch_size=4)
        enc.encode_documents(["a"])
        assert stub.doc_calls[0]["batch_size"] == 4


class TestDenseDimGuard:
    def test_raises_when_settings_lie_about_dim(self) -> None:
        # The whole point of the guard: a collection created at the wrong dim
        # ingests happily and then returns garbage.
        stub = _StubDenseModel(dim=SMALL_DIM)
        settings = Settings(device="cpu")  # bge-m3 => dense_dim 1024
        with pytest.raises(DimMismatchError, match="384-dim"):
            DenseEncoder(settings=settings, model=stub)  # type: ignore[arg-type]

    def test_accepts_a_matching_dim(self) -> None:
        enc, _ = _dense()
        assert enc.dim == DIM


class TestDenseTokenizer:
    def test_exposes_the_models_own_tokenizer(self) -> None:
        # The chunker must be built from the tokenizer that will embed the
        # text; anything else puts token boundaries the model does not share
        # into a collection whose name claims otherwise.
        enc, stub = _dense()
        assert enc.tokenizer is stub.tokenizer


class TestDenseProgress:
    def test_callback_totals_the_input(self) -> None:
        enc, _ = _dense(embed_batch_size=4)
        seen: list[int] = []
        enc.encode_documents(["x" * n for n in range(1, 11)], progress=seen.append)
        assert sum(seen) == 10
        assert len(seen) == 3  # 4 + 4 + 2

    def test_order_survives_length_sorted_subbatching(self) -> None:
        # Sub-batches are cut in length order to keep ST's padding advantage,
        # so the vectors come back out of order and are scattered into place.
        # Off-by-one there pairs text N with text M's vector: wrong results,
        # no error. The stub encodes len(text), so this pins the pairing.
        enc, _ = _dense(embed_batch_size=3)
        texts = ["x" * n for n in (5, 1, 9, 3, 7, 2, 8)]
        out = enc.encode_documents(texts, progress=lambda _: None)
        assert [v[0] for v in out] == [float(len(t)) for t in texts]

    def test_matches_the_single_call_path(self) -> None:
        enc, _ = _dense(embed_batch_size=2)
        texts = ["x" * n for n in (4, 11, 2, 7)]
        assert enc.encode_documents(texts) == enc.encode_documents(texts, progress=lambda _: None)

    def test_subbatches_are_length_ordered(self) -> None:
        _, stub = _dense(embed_batch_size=2)
        enc = DenseEncoder(settings=Settings(device="cpu", embed_batch_size=2), model=stub)  # type: ignore[arg-type]
        stub.doc_batches.clear()
        enc.encode_documents(["x" * n for n in (1, 9, 3, 7)], progress=lambda _: None)
        assert [[len(t) for t in b] for b in stub.doc_batches] == [[9, 7], [3, 1]]

    def test_empty_input_is_not_an_error(self) -> None:
        enc, stub = _dense()
        assert enc.encode_documents([]) == []
        assert enc.encode_documents([], progress=lambda _: None) == []
        assert stub.doc_calls == []  # and does not round-trip to the model


# --- sparse naming and modifiers -------------------------------------------


class TestSparseModifiers:
    """Pinned, because these two differ and the difference is silent.

    sparse_modifier reads fastembed's own `requires_idf` declaration. If an
    upstream release flips one of these, that must fail here rather than change
    a new collection's geometry without anyone noticing.
    """

    def test_bm25_needs_server_side_idf(self) -> None:
        # fastembed emits the term-frequency half of BM25 only. Without the
        # modifier the sparse leg is a plain TF dot product.
        assert sparse_modifier(BM25_MODEL) == qmodels.Modifier.IDF

    def test_splade_must_not_get_idf(self) -> None:
        # SPLADE's weights are learned and final - log1p(relu(logits)) pooled -
        # and already carry corpus-level term importance. IDF on top counts
        # rarity twice and degrades ranking.
        assert sparse_modifier(SPLADE_MODEL) == qmodels.Modifier.NONE

    def test_unknown_model_refuses_to_guess(self) -> None:
        with pytest.raises(UnknownSparseModelError, match="does not list"):
            sparse_modifier("not-a-real/model")


class TestSparseVectorNames:
    def test_names_are_fixed_not_derived(self) -> None:
        assert sparse_vector_name(BM25_MODEL) == "bm25"
        assert sparse_vector_name(SPLADE_MODEL) == "splade"

    def test_unknown_model_is_rejected(self) -> None:
        # A generated name would move with any upstream model rename and orphan
        # every vector written under the old spelling.
        with pytest.raises(UnknownSparseModelError, match="no vector name"):
            sparse_vector_name("not-a-real/model")

    def test_configuring_an_unnameable_model_fails_at_construction(self) -> None:
        with pytest.raises(UnknownSparseModelError, match="no vector name"):
            MultiSparseEncoder(settings=Settings(sparse_models=["not-a-real/model"]))


class TestMultiSparseNames:
    def test_default_is_bm25_only(self) -> None:
        # SPLADE is 532MB of CPU-bound ONNX; it must never load by accident.
        enc = _sparse()
        assert enc.names == ("bm25",)
        assert enc.modifiers == {"bm25": qmodels.Modifier.IDF}

    def test_splade_opt_in_adds_exactly_one_name(self) -> None:
        enc = _sparse(sparse_models=[BM25_MODEL, SPLADE_MODEL])
        assert enc.names == ("bm25", "splade")
        assert enc.modifiers == {
            "bm25": qmodels.Modifier.IDF,
            "splade": qmodels.Modifier.NONE,
        }

    def test_name_order_is_independent_of_settings_order(self) -> None:
        # config_hash sorts sparse_models, so list order must not reach the
        # collection schema either.
        a = _sparse(sparse_models=[BM25_MODEL, SPLADE_MODEL])
        b = _sparse(sparse_models=[SPLADE_MODEL, BM25_MODEL])
        assert a.names == b.names

    def test_missing_model_for_a_configured_name_is_refused(self) -> None:
        settings = Settings(sparse_models=[BM25_MODEL, SPLADE_MODEL])
        with pytest.raises(UnknownSparseModelError, match=r"\['splade'\]"):
            MultiSparseEncoder(settings=settings, models_by_name={"bm25": _StubSparseModel()})  # type: ignore[dict-item]


def _record_sparse_ctor(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Patch fastembed's constructor, recording its kwargs, without downloading.

    The replacement keeps the real `list_supported_models` because
    sparse_modifier() reads it off the same class to resolve each vector's IDF
    setting - a bare function stand-in breaks the encoder's startup log.
    """
    import fastembed

    seen: list[dict[str, Any]] = []

    class Fake:
        list_supported_models = fastembed.SparseTextEmbedding.list_supported_models

        def __init__(self, **kwargs: Any) -> None:
            seen.append(kwargs)

    monkeypatch.setattr(fastembed, "SparseTextEmbedding", Fake)
    return seen


class TestSparseCacheDir:
    # Literal paths, not tmp_path: pytest puts that under system temp, which
    # trips the durability guard in Settings and is not what these test.
    CACHE = Path("/opt/weights")

    def test_cache_dir_reaches_fastembed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Left to fastembed, cache_dir defaults to the system temp directory,
        which the OS evicts - so an offline run re-downloads 532MB of SPLADE or
        fails outright. The setting only helps if it is actually passed.
        """
        seen = _record_sparse_ctor(monkeypatch)
        MultiSparseEncoder(Settings(fastembed_cache_dir=self.CACHE))
        assert seen == [{"model_name": BM25_MODEL, "cache_dir": str(self.CACHE)}]

    def test_every_model_gets_the_cache_dir(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen = _record_sparse_ctor(monkeypatch)
        MultiSparseEncoder(
            Settings(sparse_models=[BM25_MODEL, SPLADE_MODEL], fastembed_cache_dir=self.CACHE)
        )
        assert [c["cache_dir"] for c in seen] == [str(self.CACHE)] * 2

    def test_cache_dir_is_expanded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # fastembed takes a str and does no ~ expansion of its own, so a
        # literal "~" would create a directory named "~" in the cwd.
        seen = _record_sparse_ctor(monkeypatch)
        MultiSparseEncoder(Settings(fastembed_cache_dir=Path("~/weights")))
        assert seen[0]["cache_dir"] == str(Path.home() / "weights")
        assert "~" not in seen[0]["cache_dir"]


class TestMultiSparseEncoding:
    def test_documents_are_keyed_by_vector_name(self) -> None:
        enc = _sparse(sparse_models=[BM25_MODEL, SPLADE_MODEL])
        out = enc.encode_documents(["aa", "bbbb"])
        assert [sorted(d) for d in out] == [["bm25", "splade"], ["bm25", "splade"]]
        assert all(isinstance(v, qmodels.SparseVector) for d in out for v in d.values())

    def test_queries_are_keyed_by_vector_name(self) -> None:
        enc = _sparse(sparse_models=[BM25_MODEL, SPLADE_MODEL])
        assert sorted(enc.encode_query("q")) == ["bm25", "splade"]

    def test_each_text_keeps_its_own_vectors(self) -> None:
        # Transposing per-model results into per-text dicts is where an
        # alignment bug would shift every vector onto the wrong text.
        enc = _sparse(sparse_models=[BM25_MODEL, SPLADE_MODEL])
        texts = ["a", "bb", "ccc"]
        out = enc.encode_documents(texts)
        for text, vectors in zip(texts, out, strict=True):
            assert vectors["bm25"].values == [float(len(text))]
            assert vectors["splade"].values == [float(len(text))]
            # offsets differ per stub model, so a swap between the two shows up
            assert vectors["bm25"].indices != vectors["splade"].indices

    def test_query_path_is_not_the_document_path(self) -> None:
        # BM25 asymmetry: documents carry TF weights, queries term indices only.
        enc = _sparse()
        doc = enc.encode_documents(["hello"])[0]["bm25"]
        query = enc.encode_query("hello")["bm25"]
        assert doc.values == [5.0]
        assert query.values == [1.0]

    def test_progress_totals_the_input(self) -> None:
        enc = _sparse(embed_batch_size=2)
        seen: list[int] = []
        enc.encode_documents(["a", "bb", "ccc", "dddd", "e"], progress=seen.append)
        assert sum(seen) == 5
        assert len(seen) == 3

    def test_empty_input_is_not_an_error(self) -> None:
        assert _sparse().encode_documents([]) == []


# --- the facts that need real weights --------------------------------------


@pytest.fixture(scope="module")
def small_dense() -> DenseEncoder:
    return DenseEncoder(Settings(dense_model=SMALL, dense_dim=SMALL_DIM, device="cpu"))


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


@pytest.mark.slow
class TestRealDenseModel:
    def test_query_prompt_actually_changes_the_embedding(self, small_dense: DenseEncoder) -> None:
        """bge ships prompts={'query': '', 'document': ''} - keys present,
        values EMPTY. A truthiness check on the dict passes while the prefix is
        missing, and the only symptom is lost recall. So assert the prefix had
        an effect, not that the dict is populated.
        """
        text = "How do I roll a 401k into a Roth IRA?"
        q = small_dense.encode_query(text)
        d = small_dense.encode_documents([text])[0]
        assert _cosine(q, d) < 0.999, "query and document embeddings are identical"

    def test_bge_documents_take_no_prefix(self, small_dense: DenseEncoder) -> None:
        # Only the query side is prefixed for bge; the document path must be a
        # plain encode, or every stored vector is shifted off the model's
        # training distribution.
        text = "Dividends are taxed as ordinary income."
        batched = small_dense.encode_documents([text])[0]
        raw: Any = small_dense.model.encode(text, normalize_embeddings=True, convert_to_numpy=True)
        assert _cosine(batched, list(raw.tolist())) > 0.9999

    def test_vectors_are_unit_length(self, small_dense: DenseEncoder) -> None:
        # distance=cosine assumes this; losing it silently switches ranking to
        # a magnitude-sensitive inner product.
        vectors = small_dense.encode_documents(["one", "two words here"])
        vectors.append(small_dense.encode_query("a query"))
        for v in vectors:
            assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, abs_tol=1e-5)

    def test_dim_matches_the_loaded_weights(self, small_dense: DenseEncoder) -> None:
        assert small_dense.dim == SMALL_DIM
        assert len(small_dense.encode_query("q")) == SMALL_DIM

    def test_tokenizer_is_the_models_own(self, small_dense: DenseEncoder) -> None:
        assert small_dense.tokenizer.name_or_path == SMALL  # type: ignore[attr-defined]

    def test_dim_guard_fires_on_the_real_model(self, small_dense: DenseEncoder) -> None:
        # Settings rejects a bad dense_dim for a known model, so the lie has to
        # be introduced after validation - which is also how it would happen in
        # practice, via a model swapped under a fixed config.
        lying = Settings(dense_model=SMALL, dense_dim=SMALL_DIM, device="cpu")
        lying.dense_dim = 1024
        with pytest.raises(DimMismatchError, match="384-dim"):
            DenseEncoder(settings=lying, model=small_dense.model)

    def test_progress_path_gives_the_same_vectors(self, small_dense: DenseEncoder) -> None:
        texts = [
            "short",
            "a considerably longer sentence about index funds and expense ratios",
            "mid length text here",
            "x",
        ]
        plain = small_dense.encode_documents(texts)
        reported = small_dense.encode_documents(texts, progress=lambda _: None)
        for a, b in zip(plain, reported, strict=True):
            assert _cosine(a, b) > 0.9999


@pytest.fixture(scope="module")
def bm25() -> MultiSparseEncoder:
    return MultiSparseEncoder(Settings())


@pytest.mark.slow
class TestRealBm25:
    def test_document_and_query_weighting_differ(self, bm25: MultiSparseEncoder) -> None:
        """Documents carry TF-weighted values; queries carry 1.0 per term.

        encode_query must use fastembed's query_embed, not embed. Using embed
        applies document term-frequency weighting to the query and skews
        ranking - results still look plausible, which is what makes it bad.
        """
        text = "interest interest interest rates on savings accounts"
        doc = bm25.encode_documents([text])[0]["bm25"]
        query = bm25.encode_query(text)["bm25"]
        assert set(query.values) == {1.0}
        assert set(doc.values) != {1.0}
        # "interest" appears 3x, so at least one document weight is > 1
        assert max(doc.values) > 1.0

    def test_names_are_exactly_what_was_configured(self, bm25: MultiSparseEncoder) -> None:
        assert bm25.names == ("bm25",)
        assert bm25.modifiers == {"bm25": qmodels.Modifier.IDF}
