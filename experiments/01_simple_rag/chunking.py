"""Token-based chunking, measured in the embedding model's own tokenizer.

WHY TOKENS, NOT WORDS: a model truncates input past max_seq_length silently -
no error, the tail is just dropped. So chunk length has to be counted in the
unit the limit is expressed in. The word:token ratio swings ~1.2x-2.5x with
content and financial text is the bad case ("$1,234.56", "EBITDA", tickers and
URLs each cost several tokens while counting as one word), so a word count
cannot stand in for it.

WHY THE MODEL'S OWN TOKENIZER: the only count that describes what the model
will actually process. A generic tokenizer agrees closely enough to look right
and disagrees exactly where it matters - on the long documents near the limit.

chunk_size=512 is a retrieval-granularity choice, not a model limit (bge-m3
allows 8192).

Wiring at the call site - the tokenizer comes from the loaded model, so that
the text is chunked by the same tokenizer that will embed it:

    dense = DenseEncoder(settings)
    chunker = TokenChunker(dense.model.tokenizer, settings)
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol

from config import Settings, get_settings

if TYPE_CHECKING:
    from dataset import Doc

logger = logging.getLogger(__name__)

# Tokenizers with no real limit report a sentinel of ~1e30 in model_max_length.
# Anything at or above this is "unset", not a budget.
_SENTINEL_MODEL_LEN = 1_000_000

# How chunk text is PRODUCED - not what sizes it. Settings decide the window;
# this decides what the window becomes, and the two are independent:
# config_hash covers settings only, so switching from decode-back-to-text to
# slicing the original by character offsets would rewrite every split chunk's
# text while leaving config_hash - and therefore the collection name -
# identical. Two incompatible ingests, indistinguishable.
#
# It lives here, next to the code it describes, and goes into the ingest
# manifest so store.check() can tell those ingests apart. BUMP IT whenever the
# stored text changes for unchanged settings; that is its entire job.
CHUNK_TEXT_IMPL: Final = "token-decode-v1"


@dataclass(frozen=True, slots=True)
class Chunk:
    """One unit of text that will be embedded and stored as a point.

    `token_count` is measured on `text` itself, in the chunker's tokenizer, and
    is guaranteed <= chunk_size for windowed chunks. Frozen for the same reason
    Doc is: a chunk's text and its already-computed vectors must not be able to
    drift apart mid-pipeline.
    """

    doc_id: str
    chunk_index: int
    text: str
    token_count: int


class Chunker(Protocol):
    """Pluggable because chunking strategy is a thing to ablate later.

    Returning a list, not an iterator: callers need the count (for the manifest
    target) and the last index, and a one-shot iterator makes both awkward.
    An empty list is valid - it means the document holds nothing embeddable.
    """

    def chunk(self, doc_id: str, text: str) -> list[Chunk]: ...


class Tokenizer(Protocol):
    """The slice of the HuggingFace tokenizer API this module uses.

    Declared structurally so chunking.py imports neither transformers nor
    sentence-transformers: a real `SentenceTransformer.tokenizer` satisfies it,
    and so does a stub in a test. Defaults mirror HF's own, so the protocol
    stays compatible with the real signatures.
    """

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]: ...

    # Returns str for a flat list of ids and list[str] for a batch; HF types it
    # as the union, so the protocol has to as well. _decode narrows it.
    def decode(
        self, token_ids: list[int], skip_special_tokens: bool = False
    ) -> str | list[str]: ...


class TokenChunker:
    """Fixed-size token windows, with a threshold below which a doc is kept whole.

    Sizes come from Settings only - there is deliberately no size/overlap
    argument. settings.config_hash (and therefore the collection name) is
    computed from those fields, so a chunker running on different numbers would
    fill a collection whose name claims it holds something else.
    """

    def __init__(self, tokenizer: Tokenizer, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.tokenizer = tokenizer
        self.chunk_size = self.settings.chunk_size
        self.chunk_overlap = self.settings.chunk_overlap
        self.threshold = self.settings.chunk_threshold_tokens

        # Settings already rejects this, but settings are mutable and this is
        # the invariant that keeps the window loop finite. Discovering an
        # infinite loop 57k documents into an ingest is an expensive way to
        # learn that someone set overlap == size.
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap={self.chunk_overlap} must be < "
                f"chunk_size={self.chunk_size}; equal or greater means the "
                f"window never advances."
            )
        self._stride = self.chunk_size - self.chunk_overlap
        self._marker = _continuation_marker(tokenizer)
        self._warn_if_over_model_budget()
        self._warn_if_not_the_configured_tokenizer()
        logger.info(
            "token chunker ready: size=%d overlap=%d threshold=%d tokenizer=%s",
            self.chunk_size,
            self.chunk_overlap,
            self.threshold,
            _tokenizer_name(tokenizer) or "<unknown>",
        )

    # --- Chunker protocol ---

    def chunk(self, doc_id: str, text: str) -> list[Chunk]:
        if not text.strip():
            # Expected, not exceptional: 38 FiQA documents are genuinely empty.
            # Debug rather than warning so it doesn't drown the real one below,
            # but the caller should still report how many docs yielded nothing -
            # an empty doc is unretrievable, and 38 of them are in the qrels.
            logger.debug("doc %r: blank content; no chunks", doc_id)
            return []
        ids = self._encode(text)
        if not ids:
            # Real characters, no tokens (e.g. only symbols the vocab drops).
            # Its embedding would carry no signal, so it is skipped rather than
            # stored - logged because a dropped document is otherwise invisible
            # and later shows up as unexplained recall loss.
            logger.warning(
                "doc %r: %d chars tokenize to 0 tokens; skipped (nothing to embed)",
                doc_id,
                len(text),
            )
            return []
        if len(ids) <= self.threshold:
            # The common path for FiQA (~180-200 words/doc): exact, one encode,
            # and the stored text is the input byte for byte.
            return [Chunk(doc_id=doc_id, chunk_index=0, text=text, token_count=len(ids))]
        return self._window(doc_id, ids)

    # --- internals ---

    def _encode(self, text: str) -> list[int]:
        """add_special_tokens=False: [CLS]/[SEP] belong to the model's encode
        call, not to the content. Counting them here would silently shrink every
        chunk, and they would leak into chunk text on the way back out."""
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _decode(self, ids: list[int]) -> str:
        """skip_special_tokens=True so [CLS]/[SEP]/[PAD] can never appear as
        literal text in a stored chunk."""
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        if not isinstance(text, str):
            # A batch decode would mean we handed it nested ids; the resulting
            # chunk text would be a stringified list.
            raise TypeError(f"tokenizer decoded one window to {type(text).__name__}, not str")
        return text

    def _window(self, doc_id: str, ids: list[int]) -> list[Chunk]:
        chunks: list[Chunk] = []
        total = len(ids)
        start = 0
        last_end = -1
        while True:
            end = min(start + self.chunk_size, total)
            if end <= last_end:  # unreachable while stride > 0; see __init__
                raise RuntimeError(
                    f"window failed to advance at token {start} of doc {doc_id!r} "
                    f"(size={self.chunk_size}, overlap={self.chunk_overlap})"
                )
            last_end = end

            emitted = self._emit(ids[start:end], mid_word=start > 0)
            if emitted is None:
                logger.debug("doc %r: window [%d,%d) held no text; skipped", doc_id, start, end)
            else:
                text, token_count = emitted
                # Index off the emitted count, not the window number, so a
                # skipped window leaves no hole in chunk_index.
                chunks.append(
                    Chunk(
                        doc_id=doc_id,
                        chunk_index=len(chunks),
                        text=text,
                        token_count=token_count,
                    )
                )
            if end >= total:
                break
            start += self._stride
        return chunks

    def _emit(self, window: list[int], mid_word: bool) -> tuple[str, int] | None:
        """One window -> (stored text, its real token count); None if it holds no text.

        The count is measured on the decoded text rather than taken as
        len(window) because decode is lossy: whitespace is normalized and a
        mid-word boundary can re-tokenize differently, so a round trip can come
        back up to two tokens longer than the window went in (measured: +2 on
        bge-small, +1 on bge-m3). Trimming until the real count fits keeps
        `token_count <= chunk_size` a guarantee instead of an approximation,
        and costs nothing - a trimmed tail token reappears in the next window,
        which starts chunk_overlap tokens before this one ends.
        """
        ids = window
        while ids:
            text = self._chunk_text(ids, mid_word=mid_word)
            if not text:
                return None  # whitespace only; a shorter window cannot help
            count = len(self._encode(text))
            if count <= self.chunk_size:
                return text, count
            ids = ids[:-1]
        return None

    def _chunk_text(self, ids: list[int], mid_word: bool) -> str:
        text = self._decode(ids).strip()
        # WordPiece decode leaves the continuing-subword prefix on the FIRST
        # token of a window that starts mid-word ("##bitda of $ 1, ..."): every
        # other occurrence is consumed by the " ##" -> "" join, but the leading
        # one has no space in front of it to consume. SentencePiece models
        # (bge-m3) have no such artefact. Stripping it keeps the marker out of
        # the index; the fragment itself is inherent to token windowing and is
        # covered whole by the neighbouring chunk's overlap.
        if mid_word and self._marker and text.startswith(self._marker):
            text = text[len(self._marker) :].lstrip()
        return text

    def _warn_if_over_model_budget(self) -> None:
        """chunk_size is a retrieval choice, but it still has to fit the model.

        Past max_seq_length the tail is dropped silently, and the special tokens
        added at encode time count against that limit - so a chunk_size equal to
        the limit is already 2 tokens over. A warning, not a failure: the length
        the tokenizer reports is not always the one the sentence-transformers
        module enforces, so this is a prompt to check rather than a verdict.
        """
        limit = getattr(self.tokenizer, "model_max_length", None)
        if not isinstance(limit, int) or not 0 < limit < _SENTINEL_MODEL_LEN:
            return
        add_specials = getattr(self.tokenizer, "num_special_tokens_to_add", None)
        reserved = int(add_specials()) if callable(add_specials) else 0
        # threshold counts too: a doc at the threshold is stored whole, unsplit.
        need = max(self.chunk_size, self.threshold) + reserved
        if need > limit:
            logger.warning(
                "chunk budget %d tokens (max(chunk_size=%d, chunk_threshold_tokens=%d) "
                "+ %d special) exceeds the tokenizer's model_max_length=%d; the tail "
                "of the longest chunks will be truncated silently at embed time",
                need,
                self.chunk_size,
                self.threshold,
                reserved,
                limit,
            )

    def _warn_if_not_the_configured_tokenizer(self) -> None:
        """The tokenizer passed in must be the one settings describe.

        settings.tokenizer_id goes into config_hash and therefore into the
        collection name, so chunking with a different tokenizer produces a
        collection whose name claims token boundaries it does not have - and
        two incompatible ingests would land in the same place. Not fatal
        (name_or_path is also a local path or a revision in practice), but it
        must not pass unremarked.
        """
        actual = _tokenizer_name(self.tokenizer)
        if actual and actual != self.settings.tokenizer_id:
            logger.warning(
                "chunking with tokenizer %r but settings.tokenizer_id is %r; "
                "config_hash (and the collection name) describes the latter. Set "
                "tokenizer_model if this is deliberate.",
                actual,
                self.settings.tokenizer_id,
            )


def _tokenizer_name(tokenizer: Tokenizer) -> str | None:
    """Whatever the tokenizer calls itself - an HF id, or a local path."""
    name = getattr(tokenizer, "name_or_path", None)
    return name if isinstance(name, str) and name else None


def _continuation_marker(tokenizer: Tokenizer) -> str | None:
    """This tokenizer's subword-continuation prefix ("##" for WordPiece), if any.

    Read off the backend instead of hardcoded: assuming "##" would mangle a
    chunk that legitimately starts with "##" under a tokenizer that has no such
    prefix. Best-effort by design - absent means "strip nothing".
    """
    backend = getattr(tokenizer, "backend_tokenizer", None)
    model = getattr(backend, "model", None)
    marker = getattr(model, "continuing_subword_prefix", None)
    return marker if isinstance(marker, str) and marker else None


def doc_chunks(doc: Doc, chunker: Chunker, settings: Settings | None = None) -> list[Chunk]:
    """The single path from a corpus document to its chunks.

    Ingest and the chunk-count estimate must both go through here. Title
    concatenation is part of what gets chunked - it shifts every token offset
    and can push a document over the threshold on its own - so an estimate that
    chunked `doc.text` while ingest chunked `doc.content()` would hand the
    resume logic a target the real run can never reach.
    """
    resolved = settings or get_settings()
    text = doc.content(resolved.concat_title, resolved.title_separator)
    return chunker.chunk(doc.doc_id, text)


def estimate_chunk_count(
    docs: Iterable[Doc], chunker: Chunker, settings: Settings | None = None
) -> int:
    """How many chunks `docs` will produce - the manifest's expected_chunks.

    Not an estimate in the statistical sense: it runs the real chunker over the
    real documents, because the number is used as a completeness target when
    resuming an interrupted ingest, and a target computed by a cheaper
    approximation would make a complete run look partial (or worse, the
    reverse).

    Costs one full tokenizer pass over the corpus. `docs` is consumed lazily -
    wrap it in tqdm at the call site for a progress bar, and note that a
    generator is exhausted here, so ingest needs its own pass.
    """
    resolved = settings or get_settings()
    return sum(len(doc_chunks(doc, chunker, resolved)) for doc in docs)
