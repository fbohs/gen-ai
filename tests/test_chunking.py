"""Token chunking, against a real tokenizer.

bge-small rather than the configured bge-m3: ~700KB of tokenizer JSON instead
of 2.1GB of weights, and it is the harsher of the two - it is BERT WordPiece,
whose decode leaves a "##" artefact on any window starting mid-word, and whose
512-token limit is small enough to exercise the budget warning. bge-m3's
SentencePiece has neither property. Both are verified in the task report.

No stubs: the whole point of the module is that counts come from the tokenizer
that will embed the text, and a fake tokenizer cannot test that.
"""

from __future__ import annotations

import logging
from itertools import pairwise

import pytest
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from chunking import (
    Chunk,
    TokenChunker,
    _continuation_marker,
    doc_chunks,
    estimate_chunk_count,
)
from config import Settings
from dataset import Doc

TOKENIZER_ID = "BAAI/bge-small-en-v1.5"

# Small windows keep the fixtures short while still exercising the real
# arithmetic; stride is 32-8 = 24.
SIZE = 32
OVERLAP = 8

# Realistic in the way that matters here: currency, a ticker, an acronym and a
# URL all cost several tokens while counting as one word.
FINANCIAL = (
    "Analysts expect EBITDA of $1,234.56 for AAPL in Q3, up 12.5% YoY; see "
    "https://example.com/report?id=42 for the full reconciliation of GAAP to "
    "non-GAAP measures and the deferred revenue schedule."
)


@pytest.fixture(scope="session")
def tokenizer() -> PreTrainedTokenizerBase:
    try:
        return AutoTokenizer.from_pretrained(TOKENIZER_ID)
    # Broad: no network and no cache surface differently, and neither is a
    # chunking bug. Skipping beats a red test that says nothing about the code.
    except Exception as exc:  # pragma: no cover - environment, not logic
        pytest.skip(f"tokenizer {TOKENIZER_ID} unavailable: {exc}")


def settings(
    *,
    chunk_size: int = SIZE,
    chunk_threshold_tokens: int = SIZE,
    concat_title: bool = True,
) -> Settings:
    """Settings whose tokenizer_id matches the tokenizer actually used, so the
    chunker's mismatch warning stays quiet unless a test is asking for it."""
    return Settings(
        tokenizer_model=TOKENIZER_ID,
        chunk_size=chunk_size,
        chunk_overlap=OVERLAP,
        chunk_threshold_tokens=chunk_threshold_tokens,
        concat_title=concat_title,
    )


@pytest.fixture
def chunker(tokenizer: PreTrainedTokenizerBase) -> TokenChunker:
    return TokenChunker(tokenizer, settings())


def n_tokens(tokenizer: PreTrainedTokenizerBase, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


@pytest.fixture(scope="session")
def aligned_words(tokenizer: PreTrainedTokenizerBase) -> list[str]:
    """Distinct words that are one token each.

    A document built from these tokenizes one token per word, so windows land
    on word boundaries and the decode round trip is exact - which is what makes
    an exact overlap assertion possible. Distinct, because a repeating document
    lets the longest-common-run search match a periodic coincidence instead of
    the real overlap.
    """
    vocab = sorted(t for t in tokenizer.get_vocab() if t.isalpha() and len(t) > 3)
    words = [w for w in vocab if n_tokens(tokenizer, w) == 1]
    if len(words) < 200:  # pragma: no cover - BERT vocab has thousands
        pytest.skip(f"only {len(words)} single-token words in the vocab")
    return words[:200]


def shared_run(tokenizer: PreTrainedTokenizerBase, left: Chunk, right: Chunk) -> int:
    """Longest token run that is a suffix of `left` and a prefix of `right`."""
    a = tokenizer.encode(left.text, add_special_tokens=False)
    b = tokenizer.encode(right.text, add_special_tokens=False)
    return max(
        (k for k in range(1, min(len(a), len(b)) + 1) if a[-k:] == b[:k]),
        default=0,
    )


class TestShortDoc:
    def test_single_chunk_with_text_unmodified(
        self, chunker: TokenChunker, tokenizer: PreTrainedTokenizerBase
    ) -> None:
        # Deliberately ugly whitespace: the sub-threshold path must be lossless,
        # not normalized, so a re-ingest of the same doc stores the same bytes.
        text = "  Cash flow   matters more than earnings.\n"
        assert n_tokens(tokenizer, text) <= SIZE

        chunks = chunker.chunk("d1", text)

        assert len(chunks) == 1
        assert chunks[0] == Chunk(
            doc_id="d1", chunk_index=0, text=text, token_count=n_tokens(tokenizer, text)
        )

    def test_doc_exactly_at_threshold_is_not_split(
        self, chunker: TokenChunker, aligned_words: list[str]
    ) -> None:
        text = " ".join(aligned_words[:SIZE])  # one token per word
        assert chunker.chunk("d1", text) == [
            Chunk(doc_id="d1", chunk_index=0, text=text, token_count=SIZE)
        ]

    def test_one_token_over_threshold_is_split(
        self, chunker: TokenChunker, aligned_words: list[str]
    ) -> None:
        chunks = chunker.chunk("d1", " ".join(aligned_words[: SIZE + 1]))
        assert len(chunks) > 1

    @pytest.mark.parametrize("text", ["", "   ", "\n\t "])
    def test_blank_doc_yields_nothing(self, chunker: TokenChunker, text: str) -> None:
        assert chunker.chunk("d1", text) == []

    def test_doc_with_no_tokens_is_skipped_not_stored(
        self, chunker: TokenChunker, tokenizer: PreTrainedTokenizerBase
    ) -> None:
        # Zero-width space: real characters, zero tokens. Storing it would put a
        # meaningless vector in the index that no query can ever match.
        text = "​​"
        assert text.strip() == text, "test assumes str.strip() keeps this"
        assert n_tokens(tokenizer, text) == 0
        assert chunker.chunk("d1", text) == []


class TestLongDoc:
    @pytest.fixture
    def chunks(self, chunker: TokenChunker) -> list[Chunk]:
        return chunker.chunk("long", FINANCIAL * 6)

    def test_splits_into_several_chunks(self, chunks: list[Chunk]) -> None:
        assert len(chunks) > 1

    def test_token_count_describes_the_stored_text_and_fits(
        self, chunks: list[Chunk], tokenizer: PreTrainedTokenizerBase
    ) -> None:
        # Both halves matter: a count taken from the window rather than the
        # decoded text can understate what the model will actually process,
        # which is the failure this whole module exists to prevent.
        for c in chunks:
            assert c.token_count == n_tokens(tokenizer, c.text)
            assert c.token_count <= SIZE

    def test_chunk_index_is_zero_based_and_contiguous(self, chunks: list[Chunk]) -> None:
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
        assert {c.doc_id for c in chunks} == {"long"}

    def test_no_empty_chunks(self, chunks: list[Chunk]) -> None:
        assert all(c.text.strip() for c in chunks)

    def test_no_special_tokens_leak_into_text(
        self, chunks: list[Chunk], tokenizer: PreTrainedTokenizerBase
    ) -> None:
        specials = [str(t) for t in tokenizer.all_special_tokens]
        assert specials, "tokenizer reports no special tokens; test proves nothing"
        for c in chunks:
            for special in specials:
                assert special not in c.text

    def test_consecutive_chunks_overlap_by_chunk_overlap(
        self, chunker: TokenChunker, tokenizer: PreTrainedTokenizerBase, aligned_words: list[str]
    ) -> None:
        chunks = chunker.chunk("aligned", " ".join(aligned_words))

        assert len(chunks) > 2
        assert [shared_run(tokenizer, a, b) for a, b in pairwise(chunks)] == [OVERLAP] * (
            len(chunks) - 1
        )

    def test_deterministic(self, chunker: TokenChunker) -> None:
        text = FINANCIAL * 6
        assert chunker.chunk("long", text) == chunker.chunk("long", text)

    def test_windows_cover_the_whole_document(
        self, chunker: TokenChunker, aligned_words: list[str]
    ) -> None:
        # Coverage is only checkable where decode is exact, hence the aligned
        # words: a dropped tail would otherwise look like tokenizer noise.
        chunks = chunker.chunk("aligned", " ".join(aligned_words))
        seen = " ".join(c.text for c in chunks).split()
        assert seen[0] == aligned_words[0]
        assert seen[-1] == aligned_words[-1]
        assert set(aligned_words) <= set(seen)


class _NoBackendTokenizer:
    """Satisfies the Tokenizer protocol and nothing else - a tokenizer whose
    continuation prefix cannot be discovered must strip nothing."""

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [0] * len(text.split())

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join("x" for _ in token_ids)


class TestWordPieceMarker:
    """A window starting mid-word decodes with the WordPiece continuation
    prefix attached ("##bitda of ..."), because the " ##" -> "" join has no
    space to consume in front of the first token. It must not reach the index.
    """

    def test_continuation_prefix_does_not_reach_chunk_text(
        self, tokenizer: PreTrainedTokenizerBase
    ) -> None:
        # "ebitda" is 3 tokens, stride is 8: window boundaries cannot align to
        # word starts, so this geometry forces the artefact.
        chunker = TokenChunker(tokenizer, settings(chunk_size=16, chunk_threshold_tokens=16))
        text = "EBITDA " * 20
        ids = tokenizer.encode(text, add_special_tokens=False)
        window_start = tokenizer.decode([ids[8]], skip_special_tokens=True)
        assert isinstance(window_start, str) and window_start.startswith("##"), (
            "geometry no longer starts a window mid-word; test proves nothing"
        )

        chunks = chunker.chunk("d1", text)

        assert len(chunks) > 1
        assert not any(c.text.startswith("##") for c in chunks)

    def test_marker_comes_from_the_tokenizer_not_a_guess(
        self, tokenizer: PreTrainedTokenizerBase
    ) -> None:
        # Hardcoding "##" would corrupt text that legitimately starts with it -
        # FiQA doc 20255 really does begin "#####&amp;#009;", and bge-m3 (Unigram,
        # no continuation prefix) decodes it back verbatim. Verified on that doc;
        # not expressible here, since WordPiece splits "#####" into five tokens
        # and respaces them on decode regardless.
        assert _continuation_marker(tokenizer) == "##"
        assert _continuation_marker(_NoBackendTokenizer()) is None


class TestConstruction:
    def test_overlap_at_least_size_is_refused(self, tokenizer: PreTrainedTokenizerBase) -> None:
        # Mutating past the Settings validator is exactly how this reaches the
        # chunker in practice, and an infinite window loop is not an acceptable
        # way to find out.
        mutated = settings()
        mutated.chunk_overlap = mutated.chunk_size
        with pytest.raises(ValueError, match="never advances"):
            TokenChunker(tokenizer, mutated)

    def test_warns_when_chunk_budget_exceeds_the_model_limit(
        self, tokenizer: PreTrainedTokenizerBase, caplog: pytest.LogCaptureFixture
    ) -> None:
        # bge-small's limit is 512, and encode adds 2 special tokens, so the
        # default chunk_size=512 is already 2 tokens into silent truncation.
        with caplog.at_level(logging.WARNING, logger="chunking"):
            TokenChunker(tokenizer, settings(chunk_size=512, chunk_threshold_tokens=512))
        assert "model_max_length=512" in caplog.text

    def test_no_budget_warning_when_chunks_fit(
        self, tokenizer: PreTrainedTokenizerBase, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="chunking"):
            TokenChunker(tokenizer, settings())
        assert "model_max_length" not in caplog.text

    def test_warns_when_tokenizer_is_not_the_configured_one(
        self, tokenizer: PreTrainedTokenizerBase, caplog: pytest.LogCaptureFixture
    ) -> None:
        # tokenizer_id feeds config_hash and the collection name, so chunking
        # with a different tokenizer silently mislabels the collection.
        mismatched = Settings(chunk_size=SIZE, chunk_overlap=OVERLAP)
        assert mismatched.tokenizer_id != TOKENIZER_ID
        with caplog.at_level(logging.WARNING, logger="chunking"):
            TokenChunker(tokenizer, mismatched)
        assert "config_hash" in caplog.text


class TestEstimateChunkCount:
    def test_matches_real_chunking(self, chunker: TokenChunker) -> None:
        docs = [
            Doc(doc_id="a", title="Short", text="Dividends are taxed as income."),
            Doc(doc_id="b", title="Long", text=FINANCIAL * 6),
            Doc(doc_id="c", title="", text=FINANCIAL * 3),
        ]
        cfg = settings()

        estimate = estimate_chunk_count(docs, chunker, cfg)

        assert estimate == sum(len(doc_chunks(d, chunker, cfg)) for d in docs)
        assert estimate > len(docs)  # the long docs really did split

    def test_counts_the_title_the_way_ingest_will(self, chunker: TokenChunker) -> None:
        # A title can push a document over the threshold on its own. An estimate
        # that chunked doc.text while ingest chunks doc.content() hands resume a
        # target the real run can never hit.
        padding = " ".join(["margin"] * (SIZE - 4))
        doc = Doc(doc_id="a", title="Understanding the gross margin bridge", text=padding)

        with_title = estimate_chunk_count([doc], chunker, settings(concat_title=True))
        without_title = estimate_chunk_count([doc], chunker, settings(concat_title=False))

        assert without_title == 1
        assert with_title > 1

    def test_empty_corpus_is_zero_not_an_error(self, chunker: TokenChunker) -> None:
        assert estimate_chunk_count([], chunker, settings()) == 0
