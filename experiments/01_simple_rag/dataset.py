"""BEIR FiQA: download, stream, and ground truth.

No `datasets` dependency: this needs four files from two HF repos, and
huggingface_hub + pyarrow + stdlib csv cover that without pulling in a loader
framework (and its Arrow pinning) for a one-shot download.

Two things here are not stylistic and will silently corrupt metrics if changed:
`Doc.content` must stay byte-identical to BEIR's document construction, and
query splits must stay unmerged. Both are called out at their definitions.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import math
import statistics
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, get_args

import pyarrow.parquet as pq

from config import get_settings

logger = logging.getLogger(__name__)

CORPUS_REPO: Final = "BeIR/fiqa"
QRELS_REPO: Final = "BeIR/fiqa-qrels"
CORPUS_FILE: Final = "corpus/corpus-00000-of-00001.parquet"
QUERIES_FILE: Final = "queries/queries-00000-of-00001.parquet"

Split = Literal["train", "dev", "test"]
SPLITS: Final[tuple[Split, ...]] = get_args(Split)

# BEIR qrels TSVs carry this header row. Verified, not guessed - see load_qrels.
QRELS_HEADER: Final = ("query-id", "corpus-id", "score")

# Rows per Arrow record batch while streaming the corpus. Big enough that
# per-batch overhead disappears, small enough that peak memory stays flat.
_BATCH_SIZE: Final = 1024


@dataclass(frozen=True, slots=True)
class Doc:
    """One corpus document. Frozen because docs are fed through chunking and
    embedding by reference; a mutation mid-pipeline would desync the text from
    its already-computed vectors."""

    doc_id: str
    title: str
    text: str

    def content(self, concat_title: bool = True, sep: str = " ") -> str:
        """The text that actually gets embedded.

        This is BEIR's own document construction, `(title + sep + text).strip()`,
        and must stay exactly that. Published nDCG numbers were produced over
        documents built this way, so any deviation - stripping the title first,
        skipping the separator when the title is empty, joining in the other
        order - changes the embedded text and makes our scores incomparable to
        the leaderboard while looking perfectly reasonable.

        An empty title is therefore handled by the trailing `.strip()`, not by a
        branch: `"" + " " + text` stripped is just `text`.
        """
        if not concat_title:
            return self.text.strip()
        return (self.title + sep + self.text).strip()


@dataclass(frozen=True, slots=True)
class FiqaPaths:
    """Where the four downloaded files landed. `qrels` is keyed by split and
    stays that way end to end - there is no merged view on purpose."""

    corpus: Path
    queries: Path
    qrels: Mapping[Split, Path]


def download_fiqa(dest: Path) -> FiqaPaths:
    """Fetch corpus, queries and all three qrels splits into `dest`.

    Idempotent: with `local_dir`, hf_hub_download keeps per-file etag metadata
    under `<local_dir>/.cache/huggingface`, so a second call revalidates (one
    HEAD per file) and returns the existing path instead of re-downloading the
    27MB corpus. Set HF_HUB_OFFLINE=1 to skip even the HEAD.

    The qrels repo gets its own subdirectory: that metadata is keyed by
    filename only, so two repos sharing one local_dir would collide the moment
    their file lists overlap. They don't today - which is exactly the kind of
    coincidence not worth depending on.
    """
    from huggingface_hub import hf_hub_download

    def fetch(repo_id: str, filename: str, local_dir: Path) -> Path:
        local_dir.mkdir(parents=True, exist_ok=True)
        path = Path(
            hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=filename,
                local_dir=local_dir,
            )
        )
        logger.info("%s/%s -> %s (%d bytes)", repo_id, filename, path, path.stat().st_size)
        return path

    qrels_dir = dest / "qrels"
    return FiqaPaths(
        corpus=fetch(CORPUS_REPO, CORPUS_FILE, dest),
        queries=fetch(CORPUS_REPO, QUERIES_FILE, dest),
        qrels={split: fetch(QRELS_REPO, f"{split}.tsv", qrels_dir) for split in SPLITS},
    )


def load_corpus(path: Path, limit: int | None = None) -> Iterator[Doc]:
    """Stream the corpus, at most `limit` documents (None = all).

    Record-batch streaming rather than `read_table().to_pylist()`: ~57k docs of
    forum text materialize into several hundred MB of Python objects for no
    benefit. Streaming keeps memory flat and lets the caller drive a progress
    bar off the generator.

    `limit=0` yields nothing; a negative limit is a caller bug and raises,
    because quietly yielding an empty corpus reads downstream as "dataset
    empty" and sends you debugging the wrong module.
    """
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be >= 0 or None, got {limit}")
    if limit == 0:
        return

    emitted = 0
    with pq.ParquetFile(path) as pf:
        for batch in pf.iter_batches(batch_size=_BATCH_SIZE, columns=["_id", "title", "text"]):
            ids = batch.column("_id").to_pylist()
            titles = batch.column("title").to_pylist()
            texts = batch.column("text").to_pylist()
            for doc_id, title, text in zip(ids, titles, texts, strict=True):
                # Nulls aren't expected, but a null title would otherwise reach
                # content() and raise a TypeError mid-ingest, thousands of docs
                # in. Coerce here instead.
                yield Doc(doc_id=str(doc_id), title=title or "", text=text or "")
                emitted += 1
                if emitted == limit:
                    return


def load_queries(path: Path) -> dict[str, str]:
    """All FiQA queries, query_id -> text.

    GOTCHA: this single file holds the train, dev and test queries together. It
    is not a split, and nothing in it marks which split a query belongs to. The
    only source of that is the qrels files, so callers MUST filter:

        qrels = load_qrels(paths.qrels["test"])
        queries = {qid: all_queries[qid] for qid in qrels}

    Evaluating over the unfiltered dict scores thousands of queries that have
    no judgments in the chosen split, which tanks every metric and produces
    numbers that look like a retrieval bug rather than a split bug.

    Read whole (321KB) rather than streamed: the result is a dict the caller
    needs in full anyway, so streaming would buy nothing.
    """
    table = pq.read_table(path, columns=["_id", "text"])
    ids = [str(i) for i in table.column("_id").to_pylist()]
    texts = table.column("text").to_pylist()
    queries = {qid: text or "" for qid, text in zip(ids, texts, strict=True)}
    if len(queries) != len(ids):
        # A dict would silently keep the last of each duplicate id.
        duplicates = sorted({q for q in ids if ids.count(q) > 1})
        raise ValueError(f"{path}: duplicate query ids {duplicates[:10]}")
    return queries


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    """One split's judgments: query_id -> {corpus_id: score}.

    Scores are kept verbatim, including explicit 0s. A judged-non-relevant
    document is not the same as an unjudged one, and metrics that treat them
    alike overstate precision.
    """
    qrels: dict[str, dict[str, int]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader, None)
        if header is None:
            raise ValueError(f"{path}: file is empty")
        if tuple(h.strip() for h in header) != QRELS_HEADER:
            # Refuse to guess. Skipping a data row loses a judgment; keeping a
            # header row injects a bogus one. Either way the error surfaces
            # later as a slightly-off metric, which is unfalsifiable.
            raise ValueError(f"{path}: expected header {QRELS_HEADER}, got {tuple(header)}")

        for lineno, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(QRELS_HEADER):
                raise ValueError(
                    f"{path}:{lineno}: expected {len(QRELS_HEADER)} tab-separated "
                    f"columns, got {len(row)}: {row!r}"
                )
            query_id, corpus_id, raw_score = (c.strip() for c in row)
            try:
                score = int(raw_score)
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: non-integer score {raw_score!r}") from exc

            judged = qrels.setdefault(query_id, {})
            previous = judged.get(corpus_id)
            if previous is not None and previous != score:
                raise ValueError(
                    f"{path}:{lineno}: conflicting scores for "
                    f"({query_id}, {corpus_id}): {previous} then {score}"
                )
            judged[corpus_id] = score
    return qrels


def load_all_qrels(paths: FiqaPaths) -> dict[Split, dict[str, dict[str, int]]]:
    """Every split, loaded and kept separate.

    There is deliberately no merged variant: train judgments cover queries that
    must never be evaluated on, and a merged dict makes that mistake invisible.
    """
    return {split: load_qrels(p) for split, p in paths.qrels.items()}


def corpus_fingerprint(path: Path) -> str:
    """sha256 of the corpus file's bytes.

    Goes into the ingest manifest to answer the one question `config_hash`
    cannot: is this the same corpus? Settings describe how documents are
    processed, never what they contain, so a swapped or re-downloaded corpus is
    otherwise indistinguishable from the one already in the collection.

    Hashes bytes, not parsed rows. It will therefore also change if the
    publisher merely recompresses identical data - a false positive costs one
    redundant ingest, whereas a false negative means metrics computed against
    the wrong corpus.
    """
    with path.open("rb") as fh:
        # file_digest reads in fixed-size chunks; the 27MB file is never held
        # in memory whole.
        return hashlib.file_digest(fh, "sha256").hexdigest()


# --- __main__ only: dataset summary + the empty-title check ---

# Texts per tokenizer call. Batched because a fast tokenizer amortizes its
# Rust-side overhead across the batch; still bounded so memory stays flat.
_STAT_BATCH: Final = 512


def _percentile(ordered: Sequence[int], q: float) -> int:
    """Nearest-rank percentile over an already-sorted sequence.

    No interpolation: these are token counts, and a p95 of 183.6 tokens is not
    a thing that exists.
    """
    if not ordered:
        raise ValueError("no values")
    idx = min(math.ceil(q * len(ordered)) - 1, len(ordered) - 1)
    return ordered[max(idx, 0)]


def _token_counter() -> tuple[Callable[[Sequence[str]], list[int]], str]:
    """Batch length function plus a label naming what it actually counted.

    Uses the configured tokenizer, since chunk boundaries are token offsets and
    word counts are not a usable proxy - the word:token ratio is unstable and
    worse on financial text (tickers, numbers, currency). If the tokenizer
    can't be loaded (no network, nothing cached) this falls back to whitespace
    words and says so in the label; it never reports words as tokens.
    """
    name = get_settings().tokenizer_id
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(name)
    # Broad: a missing network, a stale cache and a bad model id all surface
    # differently here, and none of them should kill a stats run.
    except Exception as exc:
        logger.warning("tokenizer %r unavailable (%s); falling back to word counts", name, exc)
        return (lambda texts: [len(t.split()) for t in texts], "words (tokenizer unavailable)")

    def count(texts: Sequence[str]) -> list[int]:
        encoded = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
        return [len(ids) for ids in encoded]

    return count, f"tokens ({name})"


def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    from tqdm import tqdm

    settings = get_settings()
    paths = download_fiqa(settings.raw_dir / "fiqa")

    print("\n=== files ===")
    print(f"corpus      : {paths.corpus}")
    print(f"queries     : {paths.queries}")
    for split, p in paths.qrels.items():
        print(f"qrels/{split:<5} : {p}")
    print(f"fingerprint : {corpus_fingerprint(paths.corpus)}")

    count_tokens, token_label = _token_counter()
    total = 0
    titled = 0
    examples: list[Doc] = []
    lengths: list[int] = []
    pending: list[str] = []

    for doc in tqdm(load_corpus(paths.corpus), desc="corpus", unit=" doc"):
        total += 1
        if doc.title.strip():
            titled += 1
            if len(examples) < 3:
                examples.append(doc)
        # Measure what would actually be embedded, under the current settings.
        pending.append(doc.content(settings.concat_title, settings.title_separator))
        if len(pending) >= _STAT_BATCH:
            lengths.extend(count_tokens(pending))
            pending.clear()
    if pending:
        lengths.extend(count_tokens(pending))

    print("\n=== corpus ===")
    print(f"documents           : {total:,}")
    print(f"non-empty title     : {titled:,} ({titled / total:.4%})")
    print(f"empty title         : {total - titled:,} ({(total - titled) / total:.4%})")
    if examples:
        print("examples with a title:")
        for doc in examples:
            print(f"  {doc.doc_id}: title={doc.title!r} text={doc.text[:70]!r}...")
    else:
        print("examples with a title: none - every title is empty")

    ordered = sorted(lengths)
    over = sum(1 for n in ordered if n > settings.chunk_threshold_tokens)
    print(f"\n=== document length, {token_label} ===")
    print(f"concat_title={settings.concat_title} sep={settings.title_separator!r}")
    print(f"avg    : {statistics.fmean(ordered):.1f}")
    print(f"median : {statistics.median(ordered):.0f}")
    print(f"p95    : {_percentile(ordered, 0.95)}")
    print(f"max    : {ordered[-1]}")
    print(
        f"over chunk_threshold_tokens={settings.chunk_threshold_tokens}: "
        f"{over:,} ({over / total:.2%})"
    )

    queries = load_queries(paths.queries)
    all_qrels = load_all_qrels(paths)
    print(f"\n=== queries === (one file, all splits: {len(queries):,} total)")
    for split, qrels in all_qrels.items():
        judged = sum(len(v) for v in qrels.values())
        missing = [qid for qid in qrels if qid not in queries]
        print(
            f"{split:<5}: {len(qrels):,} queries, {judged:,} qrels, "
            f"{judged / len(qrels):.2f} rel/query"
            + (f", MISSING QUERY TEXT for {len(missing)}" if missing else "")
        )

    overlaps = [
        (a, b, len(set(all_qrels[a]) & set(all_qrels[b])))
        for i, a in enumerate(SPLITS)
        for b in SPLITS[i + 1 :]
    ]
    print("split query-id overlap: " + ", ".join(f"{a}/{b}={n}" for a, b, n in overlaps))


if __name__ == "__main__":
    _main()
