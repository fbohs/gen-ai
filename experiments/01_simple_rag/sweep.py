"""Every search config in ONE invocation, scored identically, written to disk.

A sweep is CONFIG-MAJOR: all queries under config A, then all queries under
config B. That ordering is what makes the query-embedding cache worth having -
648 FiQA test queries x 4 configs is 2,592 encodings of 648 distinct texts, and
`search.QueryEncoders` keys its cache by text, so the dense model is paid once
and the later configs read it back (measured: 30.7s for the first config, 9-10s
for each one after).

Four things here are correctness decisions rather than conveniences:

- DOCUMENT RANKINGS are kept, not SearchHits. A hit carries its chunk text, so
  holding 648 queries x 400 chunks of it is several hundred MB of strings whose
  only use is the doc_id: each query's hits are pooled to documents immediately
  and only the ranking survives.

- METRIC CUTOFFS ARE CLAMPED TO THE RETRIEVAL DEPTH. recall@100 over a ranking
  of 10 documents is recall@10 wearing a different label, and it reads as poor
  deep recall rather than as a depth mistake (GOTCHAS.md, metrics.py item 7).
  `metric_ks_for_depth` clamps instead, so a `--k 10` sweep reports recall@10
  and never prints a number its own retrieval could not support.

- THE PER-QUERY JSONL IS APPENDED AS THE SWEEP RUNS, one block per config,
  flushed before the next config starts. Granularity is a config rather than a
  query because a per-query record carries that query's METRICS, and those come
  from `metrics.evaluate`, which has to iterate the whole split's qrels to
  honour its own conventions (a judged query with no ranking scores zeros). So a
  crash costs the config in flight and nothing earlier.

- EVERY TABLE CARRIES A `perfect retrieval` ROW. FiQA test queries have 2.63
  relevant documents on average, so precision@10 cannot exceed 0.26 and
  recall@1 cannot exceed 0.58 - no matter how good the retriever is. A raw
  recall@k or precision@k printed without that row invites tuning a pipeline
  that is already exact (GOTCHAS.md, metrics.py item 4).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from tqdm import tqdm

from config import Settings
from dataset import FiqaPaths, Split, load_qrels, load_queries
from metrics import (
    DEFAULT_KS,
    Aggregation,
    EvalResult,
    MetricKs,
    aggregate,
    evaluate,
)
from search import QueryEncoders, SearchConfig, chunk_limit, search
from store import CheckResult, CheckState, Manifest, QdrantStore, SearchHit

logger = logging.getLogger(__name__)

# Filename stamp: UTC, no colons. They are legal on APFS but not on every
# filesystem a results directory gets copied to, and they need quoting in a
# shell. The full ISO-8601 timestamp is carried inside the file.
_STAMP_FMT: Final = "%Y%m%dT%H%M%SZ"

# Bumped when the result-file layout changes incompatibly. A UI reading these
# files has exactly one thing to branch on, rather than sniffing for keys.
RESULT_SCHEMA_VERSION: Final = 1

# Longest snippet printed per hit in interactive mode. A chunk is up to 512
# tokens; a terminal line is not.
SNIPPET_CHARS: Final = 160


class StaleCollectionError(RuntimeError):
    """The collection cannot be measured as it stands: it is absent, or it holds
    fewer chunks than its own manifest expects. Distinct from
    `store.CollectionMismatchError`, which means the collection describes a
    different config entirely."""


class MissingQueryTextError(RuntimeError):
    """A judged query has no text in the queries file, so it cannot be run.
    Fatal rather than skipped: `metrics.evaluate` scores a judged query with no
    ranking as zeros, so skipping would quietly drag the mean down and look like
    a retrieval failure."""


# --- pre-flight: is this collection safe to measure ---


def check_searchable(store: QdrantStore, *, require_complete: bool) -> CheckResult:
    """Run the manifest state machine before anything is searched.

    `check_config()` rather than `check()`: the full check asserts the corpus
    fields too, which costs a corpus download plus a full chunking pass plus the
    dense model's tokenizer (~50s on FiQA) to re-derive `expected_chunks`. A
    query-time caller must not pay that (GOTCHAS.md, ingest.py item 4). It still
    asserts everything settings can prove, `config_hash` included, so a stale
    collection raises `CollectionMismatchError` here instead of silently serving
    a different ingest's vectors.

    `require_complete` is the asymmetry between measuring and browsing. A sweep
    over a half-ingested collection produces a plausible table of wrong numbers,
    which is the worst possible output, so it refuses. Interactive querying of
    the same collection is exploration, not a measurement, so it warns.
    """
    result = store.check_config()
    if result.state is CheckState.MISSING:
        raise StaleCollectionError(
            f"collection {store.collection_name!r} does not exist. Ingest it "
            f"first: `run.py ingest`. Note that --with-splade changes "
            f"config_hash and therefore the collection NAME, so a splade sweep "
            f"needs its own `run.py ingest --with-splade`."
        )
    if result.state is CheckState.INCOMPLETE:
        expected = result.manifest.expected_chunks if result.manifest else 0
        status = result.manifest.status if result.manifest else "unknown"
        message = (
            f"collection {store.collection_name!r} holds {result.points} of "
            f"{expected} expected chunks (status={status!r})"
        )
        if require_complete:
            raise StaleCollectionError(
                f"{message}. Every metric measured over it would be depressed by "
                f"the missing chunks and nothing in the table would say so. "
                f"Finish the ingest first - `run.py ingest` resumes."
            )
        logger.warning("%s; this is a PARTIAL collection", message)
    return result


# --- retrieval depth vs metric cutoffs ---


def metric_ks_for_depth(doc_k: int, ks: MetricKs = DEFAULT_KS) -> tuple[MetricKs, dict[str, int]]:
    """`ks` with every cutoff clamped to `doc_k`, plus a map of what was clamped.

    A cutoff deeper than the retrieval depth does not measure what its name
    says: recall@100 over a 10-document ranking is recall@10, reported as if the
    retriever had been given 100 slots and failed to use them. The symptom is a
    plausible-looking low number with nothing else to see (GOTCHAS.md,
    metrics.py item 7).

    Clamped rather than dropped, so no metric family can empty out - nDCG in
    particular, which is the primary number and the sweep's sort key. The
    returned map is `{"recall@100": 10, ...}`: the original name -> the cutoff
    it became. It goes into the log and into the result file, so a shallow
    number can never be mistaken for a deep one.
    """
    if doc_k < 1:
        raise ValueError(f"doc_k={doc_k} must be >= 1")
    clamped: dict[str, int] = {}

    def fit(family: str, cutoffs: tuple[int, ...]) -> tuple[int, ...]:
        out: list[int] = []
        for k in cutoffs:
            capped = min(k, doc_k)
            if capped != k:
                clamped[f"{family}@{k}"] = capped
            # Two cutoffs can collapse onto doc_k (recall@10 and recall@100 at
            # doc_k=10); MetricKs rejects duplicates, so dedupe while keeping
            # the original order.
            if capped not in out:
                out.append(capped)
        return tuple(out)

    fitted = MetricKs(
        ndcg=fit("ndcg", ks.ndcg),
        recall=fit("recall", ks.recall),
        mrr=fit("mrr", ks.mrr),
        precision=fit("precision", ks.precision),
    )
    if clamped:
        logger.warning(
            "retrieval depth is %d documents, so %s. Those columns measure the "
            "depth actually retrieved, NOT their original cutoff - re-run with "
            "--k %d to report them.",
            doc_k,
            ", ".join(f"{name} is reported at @{k}" for name, k in sorted(clamped.items())),
            max(max(ks.ndcg), max(ks.recall), max(ks.mrr), max(ks.precision)),
        )
    return fitted, clamped


def primary_metric(ks: MetricKs) -> str:
    """The metric the comparison table sorts by: the deepest nDCG cutoff.

    Derived rather than hardcoded to "ndcg@10", because the cutoff moves when
    the retrieval depth is shallower than 10 - and a sort key naming a metric
    the run did not compute would raise a KeyError at the one moment the whole
    table is being assembled.
    """
    return f"ndcg@{max(ks.ndcg)}"


# --- the split: queries and judgments, kept in lockstep ---


def load_split(
    paths: FiqaPaths, split: Split, limit: int | None = None
) -> tuple[dict[str, str], dict[str, dict[str, int]]]:
    """This split's queries and qrels, over an IDENTICAL key set.

    FiQA ships train, dev and test queries in one file with nothing marking
    which split a query belongs to, so the qrels are the only source of that and
    the queries must be filtered against them (`dataset.load_queries`).

    `limit` truncates BOTH, and that is the point: `evaluate` iterates the
    qrels, so limiting only the queries would leave the rest of the split judged
    but unranked and scored as zeros (convention 8) - a sweep over 200 of 648
    queries would then report roughly a third of the real nDCG. Truncation is
    over `sorted(qrels)`, so the subset is the same on every run.
    """
    qrels = load_qrels(paths.qrels[split])
    if not qrels:
        raise ValueError(f"qrels for split {split!r} are empty: {paths.qrels[split]}")
    if limit is not None:
        if limit < 1:
            raise ValueError(f"limit must be >= 1 or None, got {limit}")
        qrels = {qid: qrels[qid] for qid in sorted(qrels)[:limit]}

    all_queries = load_queries(paths.queries)
    absent = sorted(qid for qid in qrels if qid not in all_queries)
    if absent:
        raise MissingQueryTextError(
            f"{len(absent)} judged query/queries in split {split!r} have no text "
            f"in {paths.queries}: {absent[:10]}. They cannot be run, and scoring "
            f"them as empty rankings would depress every metric without saying so."
        )
    queries = {qid: all_queries[qid] for qid in qrels}
    judgments = sum(len(j) for j in qrels.values())
    logger.info(
        "split %s: %d queries, %d judgments (%.2f relevant/query)%s",
        split,
        len(queries),
        judgments,
        judgments / len(qrels),
        f", limited to the first {limit} by query id" if limit is not None else "",
    )
    return queries, qrels


# --- one config's outcome ---


@dataclass(frozen=True, slots=True)
class ConfigResult:
    """One config's row in the comparison table, and everything behind it."""

    config: SearchConfig
    result: EvalResult
    search_s: float
    eval_s: float
    # Real encoder calls this config caused, i.e. cache misses. The first config
    # pays every query; the rest should be 0, which is the cache doing its job.
    dense_encodings: int
    sparse_encodings: int

    @property
    def name(self) -> str:
        return self.config.name

    def timing(self) -> dict[str, Any]:
        n = self.result.num_queries
        return {
            "search_sec": round(self.search_s, 3),
            "evaluate_sec": round(self.eval_s, 3),
            "ms_per_query": round(1000.0 * self.search_s / n, 2) if n else 0.0,
            "dense_encodings": self.dense_encodings,
            "sparse_encodings": self.sparse_encodings,
        }

    def as_dict(self) -> dict[str, Any]:
        """Flat and JSON-ready. The four convention counters ride along because
        a mean is not interpretable without knowing what it was taken over -
        `metrics.evaluate` carries them on the result rather than logging them
        precisely so they cannot be invisible in a result file."""
        r = self.result
        return {
            "name": self.config.name,
            "dense": self.config.dense,
            "sparse": self.config.sparse,
            "fusion": self.config.fusion,
            "metrics": {name: r.metrics[name] for name in r.ks.names},
            "timing": self.timing(),
            "num_queries": r.num_queries,
            "queries_without_relevant": r.queries_without_relevant,
            "queries_missing_from_run": r.queries_missing_from_run,
            "rankings_ignored": r.rankings_ignored,
            "queries_below_depth": r.queries_below_depth,
        }


# --- the sweep ---


def run_sweep(
    store: QdrantStore,
    encoders: QueryEncoders,
    configs: Sequence[SearchConfig],
    queries: Mapping[str, str],
    qrels: Mapping[str, Mapping[str, int]],
    *,
    doc_k: int,
    over_retrieval: int,
    ks: MetricKs = DEFAULT_KS,
    pooling: Aggregation = "max",
    on_config_done: Callable[[ConfigResult], None] | None = None,
    show_progress: bool = True,
) -> list[ConfigResult]:
    """Run EVERY config over the whole split, paying the model loads once.

    Config-major, sharing one `QueryEncoders` across all of them: that is the
    entire reason a sweep is one invocation rather than one per config. The
    dense model is loaded once and each query is encoded once no matter how many
    configs read it.

    `on_config_done` fires after each config is scored and before the next one
    starts - the seam the per-query JSONL is written through, so a crash leaves
    the finished configs on disk.

    Returns results in the order the configs were given; the table sorts.
    """
    if not configs:
        raise ValueError("no search configs to sweep")
    limit = chunk_limit(doc_k, over_retrieval)
    query_ids = sorted(queries)
    logger.info(
        "sweeping %d config(s) x %d queries at doc_k=%d (%d chunks/query, pooling=%s): %s",
        len(configs),
        len(query_ids),
        doc_k,
        limit,
        pooling,
        ", ".join(cfg.name for cfg in configs),
    )

    results: list[ConfigResult] = []
    outer = tqdm(configs, desc="configs", unit="cfg", disable=not show_progress, position=0)
    try:
        for cfg in outer:
            outer.set_postfix_str(cfg.name, refresh=True)
            dense_before, sparse_before = encoders.dense_calls, encoders.sparse_calls

            rankings: dict[str, list[str]] = {}
            started = time.monotonic()
            inner = tqdm(
                query_ids,
                desc=f"  {cfg.name}",
                unit="q",
                disable=not show_progress,
                position=1,
                leave=False,
            )
            try:
                for query_id in inner:
                    hits = search(store, encoders, queries[query_id], cfg, limit=limit)
                    # Pooled to documents here rather than held as hits: a
                    # SearchHit carries its chunk text, and 648 x 400 of those
                    # is several hundred MB of strings whose only use is doc_id.
                    rankings[query_id] = [doc.doc_id for doc in aggregate(hits, pooling)]
            finally:
                inner.close()
            search_s = time.monotonic() - started

            started = time.monotonic()
            evaluated = evaluate(rankings, qrels, ks)
            eval_s = time.monotonic() - started

            row = ConfigResult(
                config=cfg,
                result=evaluated,
                search_s=search_s,
                eval_s=eval_s,
                dense_encodings=encoders.dense_calls - dense_before,
                sparse_encodings=encoders.sparse_calls - sparse_before,
            )
            results.append(row)
            logger.info(
                "%-20s %s  [%.1fs search, %d dense / %d sparse encodings]",
                cfg.name,
                evaluated,
                search_s,
                row.dense_encodings,
                row.sparse_encodings,
            )
            if on_config_done is not None:
                on_config_done(row)
    finally:
        outer.close()

    logger.info(
        "query cache: %d distinct queries held, %d dense / %d sparse encoder "
        "calls across %d config(s)",
        encoders.cached_queries,
        encoders.dense_calls,
        encoders.sparse_calls,
        len(configs),
    )
    return results


# --- the comparison table ---


def comparison_table(
    results: Sequence[ConfigResult],
    ks: MetricKs,
    perfect: EvalResult | None = None,
) -> str:
    """Configs as rows, metrics as columns, sorted by nDCG descending.

    `perfect` is `metrics.ceiling(qrels, frozenset())` - what flawless retrieval
    would score on these very queries. Not decoration: FiQA test queries average
    2.63 relevant documents, so precision@10 is bounded at 0.26 and recall@1 at
    0.58, and reading a raw column against 1.0 instead of against this row sends
    you tuning a retriever that is already exact.
    """
    if not results:
        raise ValueError("no results to tabulate")
    columns = ks.names
    key = primary_metric(ks)
    rows = sorted(results, key=lambda r: -r.result.metrics[key])

    label = "perfect retrieval"
    label_w = max(len(label), *(len(r.name) for r in rows))
    widths = [max(len(c), 8) for c in columns]

    def line(text: str, values: Iterable[float]) -> str:
        cells = "  ".join(f"{v:>{w}.4f}" for v, w in zip(values, widths, strict=True))
        return f"{text:<{label_w}}  {cells}"

    header = f"{'config':<{label_w}}  " + "  ".join(
        f"{c:>{w}}" for c, w in zip(columns, widths, strict=True)
    )
    out = [header, "-" * len(header)]
    out += [line(r.name, (r.result.metrics[c] for c in columns)) for r in rows]
    if perfect is not None:
        out += ["-" * len(header), line(label, (perfect.metrics[c] for c in columns))]
    return "\n".join(out)


# --- results on disk ---


@dataclass(frozen=True, slots=True)
class ResultFiles:
    """Where one sweep's artefacts live. Same stem, two extensions, so the pair
    is obvious in a directory listing and a UI can derive one from the other."""

    json: Path
    jsonl: Path

    @property
    def stem(self) -> str:
        return self.json.stem


def result_files(
    results_dir: Path, experiment: str, config_hash: str, when: datetime | None = None
) -> ResultFiles:
    """`<timestamp>_<experiment>_<config_hash>.json` and its `_per_query.jsonl`.

    Timestamp first so a directory listing sorts chronologically; config_hash
    last so every file names the ingest config it measured. The directory is
    created here - a sweep that only discovers the path is unwritable after the
    retrieval has run has thrown the retrieval away.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = (when or datetime.now(UTC)).strftime(_STAMP_FMT)
    stem = f"{stamp}_{experiment}_{config_hash}"
    return ResultFiles(
        json=results_dir / f"{stem}.json",
        jsonl=results_dir / f"{stem}_per_query.jsonl",
    )


@contextmanager
def per_query_writer(path: Path, split: str) -> Iterator[Callable[[ConfigResult], None]]:
    """A sink that appends one JSON object per (config, query), flushed per config.

    Append mode, flushed as each config finishes: a sweep is minutes of
    retrieval and a crash in the last config must not cost the first three. The
    unit is a config rather than a query because a per-query record carries that
    query's metrics, and `metrics.evaluate` can only produce those once it has
    iterated the whole split (a judged query with no ranking has to score zeros,
    which is only knowable at the end).

    Each line is flat - `QueryResult.as_dict()` spreads the metric names at the
    top level - with `config` and `split` added, because a line has to be
    self-describing to be worth appending during a run.
    """
    with path.open("a", encoding="utf-8") as fh:

        def write(row: ConfigResult) -> None:
            for query in row.result.per_query:
                record: dict[str, Any] = {"config": row.name, "split": split}
                record.update(query.as_dict())
                fh.write(json.dumps(record, separators=(",", ":")) + "\n")
            fh.flush()
            logger.debug(
                "appended %d per-query record(s) for %s", len(row.result.per_query), row.name
            )

        yield write


def run_metadata(
    settings: Settings,
    *,
    collection_name: str,
    split: str,
    limit: int | None,
    device: str,
    doc_k: int,
    over_retrieval: int,
    pooling: Aggregation,
    ks: MetricKs,
    clamped_metrics: Mapping[str, int],
    num_queries: int,
    collection_points: int,
    manifest: Manifest | None,
    durations_sec: Mapping[str, float],
) -> dict[str, Any]:
    """The `run` block: everything needed to tell two result files apart.

    Deliberately includes the query-time knobs (`doc_k`, `over_retrieval`,
    `pooling`, `metric_ks`) even though none of them is in `config_hash`. The
    hash covers what was INGESTED; these decide what was MEASURED, and two files
    with the same hash and different `doc_k` are not comparable rows.
    """
    chunker = dict(settings.ingest_config())
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "experiment": settings.experiment,
        "dataset": settings.dataset,
        "split": split,
        "collection_name": collection_name,
        "config_hash": settings.config_hash,
        "dense_model": settings.dense_model,
        "sparse_models": dict(manifest.sparse_models) if manifest else {},
        "chunker": {
            "strategy": chunker["chunk_strategy"],
            "size": chunker["chunk_size"],
            "overlap": chunker["chunk_overlap"],
            "threshold": chunker["chunk_threshold_tokens"],
            "tokenizer_id": chunker["tokenizer_id"],
            "impl": manifest.chunker.impl if manifest else None,
        },
        "limit": limit,
        "device": device,
        # What was measured, as opposed to what was ingested.
        "doc_k": doc_k,
        "over_retrieval": over_retrieval,
        "chunk_limit": chunk_limit(doc_k, over_retrieval),
        "pooling": pooling,
        "metrics": list(ks.names),
        "primary_metric": primary_metric(ks),
        # {"recall@100": 10} means that column is really recall@10. Empty when
        # the retrieval was deep enough for every configured cutoff.
        "clamped_metrics": dict(clamped_metrics),
        "num_queries": num_queries,
        "collection_points": collection_points,
        "ingest_status": manifest.status if manifest else None,
        "durations_sec": {k: round(v, 3) for k, v in durations_sec.items()},
    }


def write_results(
    path: Path,
    run: Mapping[str, Any],
    results: Sequence[ConfigResult],
    ks: MetricKs,
    perfect: EvalResult | None = None,
) -> Path:
    """Write the run's JSON: `{run, configs, ceiling}`.

    `configs` is sorted the way the table is (best nDCG first) so the file and
    the console agree. `ceiling` is what perfect retrieval scores on these
    queries - the row every raw recall@k and precision@k has to be read against.
    """
    key = primary_metric(ks)
    ordered = sorted(results, key=lambda r: -r.result.metrics[key])
    document: dict[str, Any] = {
        "run": dict(run),
        "configs": [r.as_dict() for r in ordered],
        "ceiling": (
            {"metrics": {name: perfect.metrics[name] for name in ks.names}}
            if perfect is not None
            else None
        ),
    }
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    logger.info("wrote %s", path)
    return path


# --- interactive mode ---


def snippet(text: str, width: int = SNIPPET_CHARS) -> str:
    """One line of chunk text: whitespace collapsed, truncated with an ellipsis.

    Split chunks store text rebuilt from tokens, so they already carry odd
    spacing ("$ 1, 234. 56"); collapsing runs keeps a hit on one terminal line
    without pretending the stored text is prettier than it is.
    """
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 1].rstrip() + "…"


def format_hits(hits: Sequence[SearchHit], elapsed_s: float) -> str:
    """Rank / score / doc_id / chunk_index / snippet, one line per hit."""
    if not hits:
        return "  no hits"
    lines = [
        f"  {rank:>2}  {hit.score:.4f}  {hit.doc_id:<10} chunk={hit.chunk_index:<3} "
        f"{snippet(hit.text)}"
        for rank, hit in enumerate(hits, start=1)
    ]
    lines.append(f"  ({len(hits)} hit(s) in {elapsed_s * 1000:.0f}ms)")
    return "\n".join(lines)
