"""chunk -> document aggregation, and IR metrics over the document ranking.

Retrieval returns CHUNKS. The qrels judge DOCUMENTS. Something has to bridge
them, and the choice measurably moves nDCG, so it is a named, swappable
function here rather than an inline `max()` at a call site: `aggregate(hits,
how="max"|"mean"|"sum")`.

MAX-POOLING is the default, and the rationale is about what relevance means. A
judgment says "this document contains an answer", which is a claim about its
best passage - so the document's score should be its best chunk's score. `mean`
punishes a long document that holds one excellent passage among many
irrelevant ones; `sum` has a length bias, letting a long document outrank a
short one purely by having more chunks to add up. Both are kept as one-line
ablations because that reasoning was a hypothesis - and then it was measured,
on the full collection over the 648 FiQA test queries (nDCG@10):

    config            max      mean      sum
    dense           0.4087    0.4066    0.1065     <- sum: -0.30
    bm25            0.2393    0.2344    0.1071
    dense+bm25+rrf  0.3898    0.3894    0.3861
    dense+bm25+dbsf 0.3985    0.3940    0.2934

The length bias is not subtle. `mean` tracks `max` within ~0.005, which is what
a corpus that is 95% single-chunk should do rather than evidence the choice is
free - it will separate on longer documents. RRF survives `sum` because its
fused scores are rank-based and sit in a narrow band; DBSF does not.

Everything downstream of `aggregate` works in documents. There is no
chunk-level metric in this module on purpose: a chunk-level recall@10 is not
comparable to any published number and quietly measures a different task.


VALIDATED AGAINST THE PUBLISHED BM25 NUMBER
-------------------------------------------
BM25 on FiQA is the one value two official sources state identically - 0.236
nDCG@10, in BEIR (Thakur et al. 2021) and in the reproducible leaderboard of
arXiv 2306.07471, which gives 0.236 for both `flat` and `multifield`. Scored
through this module over the full collection, 648 test queries, doc_k=100:

    bm25            0.2393   vs published 0.236          (+0.003)
    dense (bge-m3)  0.4087   vs published 0.366 - 0.408   (top of the band)

bge-m3's published FiQA figure is a band, not a number - sources give 0.366,
0.375 and 0.408 depending on query prompt, max length and whether the sparse
head counts - so BM25 is the anchor that actually constrains the code here, and
it matches. See GOTCHAS.md, `metrics.py`, for the full table and the ablations.


CONVENTIONS, and why they are written down
------------------------------------------
BEIR scores officially with `pytrec_eval` (a binding over TREC's `trec_eval`).
This module is hand-rolled - that was a deliberate dependency decision - so
every place the two could disagree is pinned here instead of discovered later
as an unexplainable 0.01 gap. Conventions 7 and 8 are both provably inert on
FiQA (zero queries hit either), so the +0.003 above is not attributable to them;
tie-handling (5) is the remaining candidate:

1.  GAIN IS LINEAR: `gain = relevance_grade`, discounted by `log2(rank + 1)`
    with a 1-based rank. This is the Jarvelin-Kekalainen form that trec_eval
    implements, NOT the exponential `2^rel - 1` of Burges et al. that most ML
    ranking libraries use. On FiQA the distinction is unobservable - every
    judgment is grade 1, and `2^1 - 1 == 1` - but it is up to ~0.025 nDCG on a
    graded collection, so it is matched to the reference implementation rather
    than left to taste.
2.  IDCG comes from THAT QUERY'S judgments, sorted by grade descending and
    truncated to k - so nDCG@10 for a query with 3 relevant documents
    normalizes against a 3-document ideal, not a 10-document one. A query whose
    relevant documents are all found in the top 3 therefore scores 1.0.
3.  UNJUDGED == NON-RELEVANT (gain 0). A document judged explicitly 0 scores
    the same. The two are distinguished in `load_qrels` and deliberately not
    here: that is TREC's own assumption, and anything else overstates
    precision.
4.  NEGATIVE GRADES are clamped to 0 rather than subtracting gain. FiQA has
    none; some collections use -1 for "junk".
5.  TIES are broken in `aggregate` by `(-score, doc_id)` - a TOTAL order, so
    the ranking does not depend on the order hits arrived in. `search.py`
    already guarantees a total chunk order for the same reason; this keeps that
    property one layer up instead of inheriting it. pytrec_eval breaks ties by
    descending score then descending docno (as a string), so a tie straddling
    position k can still be scored differently by the two. Real score ties are
    common only in RRF fusion (which scores by rank), which is where to look if
    a fused config drifts from a published number more than a dense one does.
6.  PRECISION@k DIVIDES BY k, even when the ranking is shorter than k - again
    trec_eval's convention. RECALL@k divides by the number of POSITIVELY judged
    documents for that query, which is why recall is the metric the dataset's
    empty documents cap (see RECALL CEILING below).
7.  A QUERY WITH NO POSITIVELY JUDGED DOCUMENT is skipped, not scored 0, and
    the count is carried on the result as `queries_without_relevant`. nDCG is
    0/0 there: scoring it 0 punishes the retriever for a dataset artifact,
    scoring it 1 flatters it. pytrec_eval would report 0.0. VERIFIED: FiQA has
    zero such queries in train, dev and test, so this convention cannot explain
    a drift on this dataset - but it would on another, which is why the count is
    surfaced rather than logged.
8.  A QUERY IN THE QRELS WITH NO RANKING is scored as an empty ranking, i.e.
    zeros, and counted as `queries_missing_from_run`. pytrec_eval scores only
    the queries present in the run file, so it would omit these and report a
    mean over fewer queries - which flatters a retriever that errored on some.
9.  ONLY QUERIES IN THE QRELS SPLIT ARE SCORED. `evaluate` iterates the qrels,
    not the rankings, and warns about rankings it ignored. FiQA ships train,
    dev and test queries in ONE file (see `dataset.load_queries`), so this is
    the guard against silently scoring 5,500 train queries that have no test
    judgments.


RECALL CEILING - this dataset cannot score 1.0
----------------------------------------------
38 FiQA documents are empty (`title=""`, `text=""`), so they produce no chunks
and no retriever can ever return them - and all 38 are judged in the qrels
(GOTCHAS.md, `chunking.py` item 4). Perfect retrieval therefore scores below
1.0, and the gap is a property of the corpus, not a bug to debug.

`ceiling()` quantifies it exactly instead of leaving it as a caveat, by scoring
the best ranking a perfect retriever could return through this same metric
code. Measured (`uv run python metrics.py`), on the FiQA TEST split it is almost
nothing - one query of 648 (5206, which cannot retrieve document 117276) holds
one of the 38 - so it is NOT an excuse for a low number:

                ideal      achievable    cost of the 38
    nDCG@10     1.00000     0.99983        -0.00017
    recall@10   0.99796     0.99770        -0.00026
    recall@100  1.00000     0.99974        -0.00026
    MRR@10      1.00000     1.00000         0

Worth more than the ceiling itself is the `ideal` column, which is also not all
1.0 - and for a reason that has nothing to do with empty documents. FiQA test
queries have 2.63 relevant documents on average and up to 15, so:

    recall@1    perfect retrieval scores 0.57674    (1 of ~2.63 found)
    recall@5    perfect retrieval scores 0.97216    (6 queries have >10)
    precision@5  perfect retrieval scores 0.47716
    precision@10 perfect retrieval scores 0.26049

Read our numbers against THOSE, not against 1.0. A recall@5 of 0.97 would be
flawless, and a precision@10 of 0.26 is the best any retriever can do here -
mistaking either for a near-miss sends you tuning a pipeline that is already
exact. nDCG@10 is the metric that normalizes this away (convention 2), which is
most of why BEIR reports it.

Train is the split where the empty documents are worth remembering at all: 34
queries, 35 judgments, -0.00138 nDCG@10.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, NamedTuple, get_args

from store import SearchHit

logger = logging.getLogger(__name__)

Aggregation = Literal["max", "mean", "sum"]
AGGREGATIONS: Final[tuple[Aggregation, ...]] = get_args(Aggregation)

# Qrels grades at or below this are non-relevant. Not a constant to tune: TREC
# treats a 0 grade as judged-non-relevant, and negatives (used by some
# collections for "junk") are clamped rather than allowed to subtract gain.
_NON_RELEVANT: Final = 0


class NoRelevantDocsError(ValueError):
    """The query has no positively judged document, so nDCG is 0/0 and recall
    has no denominator. `evaluate` skips these and counts them; this is raised
    only for a caller scoring one query directly, so the undefined case cannot
    be mistaken for a zero."""


def _mean(values: Sequence[float]) -> float:
    """Order-independent mean. `math.fsum` rather than `sum` throughout this
    module because float addition is not associative: summing a document's
    chunk scores in two different orders can differ in the last bit, which is
    enough to flip a tie and move recall@k between two runs. fsum is exact, so
    pooling and averaging cannot reintroduce the nondeterminism search.py went
    to some trouble to remove."""
    return math.fsum(values) / len(values)


_POOLERS: Final[Mapping[Aggregation, Callable[[Sequence[float]], float]]] = {
    "max": lambda scores: max(scores),
    "mean": _mean,
    "sum": math.fsum,
}


class DocScore(NamedTuple):
    """One document's pooled score. A real `tuple[str, float]`, so it unpacks
    and compares as one, with names for the places that read it."""

    doc_id: str
    score: float


def aggregate(hits: Sequence[SearchHit], how: Aggregation = "max") -> list[DocScore]:
    """Pool chunk hits into a deduplicated DOCUMENT ranking, score descending.

    This is the bridge between what retrieval returns and what the qrels judge.
    `how` is the whole ablation: "max" (default) takes each document's best
    chunk, "mean" averages its retrieved chunks, "sum" adds them.

    Note what "mean" and "sum" can and cannot see: only the chunks that made
    the retrieval cut. A document with 20 chunks of which 1 was retrieved is
    averaged over that 1, not over 20. So "mean" here is not a document-level
    mean, and "sum" rewards a document for having several chunks rank well
    rather than for being long. That is the honest version of both - the
    alternative needs a per-document chunk count, which a search result does
    not carry - and it is another reason max-pooling is the default rather than
    one option among three.

    The returned order is TOTAL: `(-score, doc_id)`, so it is a function of the
    hits alone and not of the order they arrived in. Determinism here is not
    cosmetic - a tie straddling position k moves nDCG@k between two runs of the
    same sweep, which is indistinguishable from a real difference (see
    `search._stable_order`, which fixes the same problem at the chunk level).

    Raises on a hit with an empty `doc_id`. `SearchHit.from_scored_point` falls
    back to `""` when the payload has no doc_id, and such a hit cannot be
    matched against any qrels entry - it would occupy a rank slot and score as
    a non-relevant document, which reads as a retrieval quality problem rather
    than as points written without a doc_id.
    """
    if how not in _POOLERS:
        raise ValueError(f"unknown aggregation {how!r}; known: {list(AGGREGATIONS)}")

    grouped: dict[str, list[float]] = {}
    for hit in hits:
        if not hit.doc_id:
            raise ValueError(
                f"hit {hit.id!r} carries no doc_id, so it cannot be scored against "
                f"document-level qrels. Its payload is missing 'doc_id' - the "
                f"collection was written by something other than store.ChunkPoint."
            )
        grouped.setdefault(hit.doc_id, []).append(hit.score)

    pool = _POOLERS[how]
    scored = [DocScore(doc_id, pool(scores)) for doc_id, scores in grouped.items()]
    scored.sort(key=lambda d: (-d.score, d.doc_id))
    return scored


# --- metric definitions ---


@dataclass(frozen=True, slots=True)
class MetricKs:
    """Which metrics are computed, at which cutoffs.

    Defaults are the task's: nDCG@10 is the primary number and the one BEIR
    reports, recall out to 100 shows how much a reranker would have to work
    with, and precision/MRR describe the top of the ranking.

    `max_k` is the retrieval depth these metrics need; asking for recall@100
    over a 10-document ranking silently under-reports it, which `evaluate`
    warns about.
    """

    ndcg: tuple[int, ...] = (10,)
    recall: tuple[int, ...] = (1, 5, 10, 100)
    mrr: tuple[int, ...] = (10,)
    precision: tuple[int, ...] = (1, 5, 10)

    def __post_init__(self) -> None:
        for name in ("ndcg", "recall", "mrr", "precision"):
            ks: tuple[int, ...] = getattr(self, name)
            if any(k < 1 for k in ks):
                raise ValueError(f"{name} cutoffs must all be >= 1, got {ks}")
            if len(set(ks)) != len(ks):
                # A duplicate would compute the same metric twice under one
                # key, and silently halve nothing - but it also means the
                # caller's intent is unclear.
                raise ValueError(f"{name} cutoffs contain duplicates: {ks}")

    @property
    def max_k(self) -> int:
        """Deepest cutoff any configured metric reads - the document depth a
        run must retrieve to measure all of them honestly."""
        return max((*self.ndcg, *self.recall, *self.mrr, *self.precision))

    @property
    def names(self) -> tuple[str, ...]:
        """Every metric key, nDCG first because it is the primary. The order a
        comparison table should use its columns in, and stable - result files
        are keyed by these strings."""
        return (
            *(f"ndcg@{k}" for k in self.ndcg),
            *(f"recall@{k}" for k in self.recall),
            *(f"mrr@{k}" for k in self.mrr),
            *(f"precision@{k}" for k in self.precision),
        )


DEFAULT_KS: Final = MetricKs()


def _gain(grade: int) -> float:
    """Linear gain, negatives clamped. See convention 1: trec_eval's form, not
    `2^rel - 1`. Identical on binary qrels like FiQA's."""
    return float(max(grade, _NON_RELEVANT))


def dcg(gains: Iterable[float]) -> float:
    """Discounted cumulative gain of a ranked gain sequence, `log2(rank + 1)`
    discount at 1-based rank (so rank 1 is undiscounted)."""
    return math.fsum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))


def relevant_docs(judged: Mapping[str, int]) -> frozenset[str]:
    """The positively judged documents - recall's denominator. Explicit 0s are
    judged non-relevant and excluded."""
    return frozenset(doc for doc, grade in judged.items() if grade > _NON_RELEVANT)


def ideal_ranking(judged: Mapping[str, int], exclude: frozenset[str] = frozenset()) -> list[str]:
    """The best ranking a retriever could return for this query: positively
    judged documents, highest grade first.

    `exclude` drops documents that cannot be retrieved at all, which is what
    makes `ceiling()` measurable. Ordered by `(-grade, doc_id)` so it is a
    function of the judgments alone.
    """
    ranked = sorted(
        (doc for doc in relevant_docs(judged) if doc not in exclude),
        key=lambda doc: (-judged[doc], doc),
    )
    return ranked


# --- per-query scoring ---


@dataclass(frozen=True, slots=True)
class QueryResult:
    """One query's scores, plus what it retrieved - the unit of failure
    analysis. `as_dict()` is flat and JSON-ready because these are written one
    per line during a sweep and read back by a UI."""

    query_id: str
    metrics: Mapping[str, float]
    # The document ranking as scored: truncated to ks.max_k.
    retrieved: tuple[str, ...]
    # Positively judged documents that were retrieved, in rank order, with
    # their 1-based ranks. The two tuples are parallel.
    relevant_retrieved: tuple[str, ...]
    relevant_ranks: tuple[int, ...]
    # Positively judged documents never retrieved at all - the ones to read
    # when a query scores 0 and the question is whether the retriever ranked
    # them badly or never saw them.
    relevant_missed: tuple[str, ...]
    num_relevant: int
    # Length of the ranking handed in, BEFORE truncation to ks.max_k. A value
    # below ks.max_k means the metrics at the deeper cutoffs were measured
    # against a shorter list than they asked for.
    depth: int

    @property
    def first_relevant_rank(self) -> int | None:
        """1-based rank of the first relevant document, or None if none was
        retrieved. MRR's reciprocal, before the cutoff is applied."""
        return self.relevant_ranks[0] if self.relevant_ranks else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            **dict(self.metrics),
            "retrieved": list(self.retrieved),
            "relevant_retrieved": list(self.relevant_retrieved),
            "relevant_ranks": list(self.relevant_ranks),
            "relevant_missed": list(self.relevant_missed),
            "num_relevant": self.num_relevant,
            "first_relevant_rank": self.first_relevant_rank,
            "depth": self.depth,
        }


def evaluate_query(
    query_id: str,
    ranking: Sequence[str],
    judged: Mapping[str, int],
    ks: MetricKs = DEFAULT_KS,
) -> QueryResult:
    """Score one query's DOCUMENT ranking against its judgments.

    `ranking` is document ids, best first - `[d.doc_id for d in aggregate(hits)]`.
    Scores are not an input: no metric here reads them, and taking them would
    invite a chunk-level ranking to be passed by accident.

    Raises `NoRelevantDocsError` when nothing is positively judged (convention
    7) and `ValueError` on a duplicated document id, which would double-count
    gain and inflate precision.
    """
    if len(set(ranking)) != len(ranking):
        counts = Counter(ranking)
        repeated = sorted(doc for doc, n in counts.items() if n > 1)
        raise ValueError(
            f"query {query_id!r}: ranking repeats {len(repeated)} document id(s) "
            f"{repeated[:5]}. Metrics are document-level - pass aggregate()'s "
            f"output, not chunk doc_ids, or a document with several retrieved "
            f"chunks is counted once per chunk."
        )

    relevant = relevant_docs(judged)
    if not relevant:
        raise NoRelevantDocsError(
            f"query {query_id!r} has no positively judged document "
            f"({len(judged)} judgment(s), all <= {_NON_RELEVANT}), so nDCG is "
            f"0/0 and recall has no denominator. evaluate() skips these and "
            f"reports the count."
        )

    depth = len(ranking)
    scored = tuple(ranking[: ks.max_k])
    hits = [(rank, doc) for rank, doc in enumerate(scored, start=1) if doc in relevant]

    metrics: dict[str, float] = {}
    for k in ks.ndcg:
        ideal = dcg(_gain(judged[doc]) for doc in ideal_ranking(judged)[:k])
        # Guarded by `relevant` above, so ideal > 0; the check is for a future
        # grade scheme where a positive grade could still yield zero gain.
        actual = dcg(_gain(judged.get(doc, _NON_RELEVANT)) for doc in scored[:k])
        metrics[f"ndcg@{k}"] = actual / ideal if ideal else 0.0
    for k in ks.recall:
        metrics[f"recall@{k}"] = sum(1 for rank, _ in hits if rank <= k) / len(relevant)
    for k in ks.mrr:
        first = next((rank for rank, _ in hits if rank <= k), None)
        metrics[f"mrr@{k}"] = 1.0 / first if first else 0.0
    for k in ks.precision:
        # Denominator is k, not len(scored[:k]) - trec_eval's convention
        # (convention 6). A short ranking is penalized, which is the point.
        metrics[f"precision@{k}"] = sum(1 for rank, _ in hits if rank <= k) / k

    return QueryResult(
        query_id=query_id,
        metrics=metrics,
        retrieved=scored,
        relevant_retrieved=tuple(doc for _, doc in hits),
        relevant_ranks=tuple(rank for rank, _ in hits),
        relevant_missed=tuple(sorted(relevant - set(scored))),
        num_relevant=len(relevant),
        depth=depth,
    )


# --- aggregate over a split ---


@dataclass(frozen=True, slots=True)
class EvalResult:
    """A split's scores: the aggregate a table row shows, and every per-query
    record behind it.

    `metrics` is the arithmetic mean of each per-query metric over the scored
    queries - BEIR's convention, and the reason `queries_without_relevant` and
    `queries_missing_from_run` are carried alongside: both change the
    denominator or the numerator relative to what pytrec_eval would report, and
    a mean is not interpretable without knowing what it was taken over.
    """

    metrics: Mapping[str, float]
    per_query: tuple[QueryResult, ...]
    # Queries the mean was taken over.
    num_queries: int
    # In the qrels, but nothing positively judged: skipped entirely, and absent
    # from per_query (convention 7).
    queries_without_relevant: int = 0
    # In the qrels, but the run supplied no ranking: scored as zeros
    # (convention 8). Present in per_query with depth=0.
    queries_missing_from_run: int = 0
    # Supplied by the run but not in this split's qrels: ignored. Non-zero is
    # the symptom of evaluating with the wrong split's qrels.
    rankings_ignored: int = 0
    # Queries whose ranking was shorter than ks.max_k, so their deepest metrics
    # were measured against fewer documents than they asked for.
    queries_below_depth: int = 0
    ks: MetricKs = field(default=DEFAULT_KS)

    def __str__(self) -> str:
        body = "  ".join(f"{name}={self.metrics[name]:.4f}" for name in self.ks.names)
        return f"{body}  (n={self.num_queries})"


def evaluate(
    rankings: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, int]],
    ks: MetricKs = DEFAULT_KS,
    warn_on_short: bool = True,
) -> EvalResult:
    """Score a whole split: mean metrics plus every per-query record.

    Iterates the QRELS, not the rankings. That is convention 9 enforced in
    code: FiQA keeps train, dev and test queries in one file, so a run built
    from the unfiltered query dict would otherwise score thousands of queries
    with no judgments in this split and produce numbers that look like a
    retrieval bug. Rankings for unjudged queries are ignored and counted.

    A judged query with no ranking is scored as empty rather than skipped
    (convention 8) - a retriever that returned nothing for a query failed on
    it, and omitting it would raise the mean.

    `warn_on_short` exists for `ceiling()`, whose ideal rankings are
    legitimately only as long as a query has relevant documents.
    """
    per_query: list[QueryResult] = []
    without_relevant = 0
    missing = 0
    below_depth = 0

    # Sorted so per_query order - and therefore the per-query JSONL - is
    # reproducible regardless of dict insertion order.
    for query_id in sorted(qrels):
        judged = qrels[query_id]
        ranking = rankings.get(query_id)
        if ranking is None:
            missing += 1
            ranking = ()
        try:
            result = evaluate_query(query_id, ranking, judged, ks)
        except NoRelevantDocsError:
            without_relevant += 1
            continue
        if result.depth < ks.max_k:
            below_depth += 1
        per_query.append(result)

    ignored = sum(1 for query_id in rankings if query_id not in qrels)
    if ignored:
        logger.warning(
            "%d of %d supplied ranking(s) are for queries absent from these qrels "
            "and were NOT scored. Expected when a run covers more queries than the "
            "split; a large number means the rankings and the qrels are from "
            "different splits.",
            ignored,
            len(rankings),
        )
    if without_relevant:
        logger.warning(
            "%d query/queries have no positively judged document and were skipped "
            "(nDCG is 0/0 there); the mean is over %d queries",
            without_relevant,
            len(per_query),
        )
    if missing:
        logger.warning("%d judged query/queries had no ranking and were scored as zeros", missing)
    if warn_on_short and below_depth:
        shortest = min((r.depth for r in per_query), default=0)
        logger.warning(
            "%d of %d query/queries returned fewer than %d documents (shortest: %d), "
            "so metrics at the deeper cutoffs are measured against a short ranking "
            "and UNDER-report. Retrieve at least %d documents - see "
            "search.chunk_limit(doc_k=%d, over_retrieval).",
            below_depth,
            len(per_query),
            ks.max_k,
            shortest,
            ks.max_k,
            ks.max_k,
        )

    if not per_query:
        # An empty mean is 0/0. Returning zeros would read as "the retriever
        # found nothing" instead of "nothing was scored".
        raise ValueError(
            f"no queries were scored: {len(qrels)} qrels query/queries, of which "
            f"{without_relevant} have no positively judged document. Check that "
            f"the qrels split loaded and that it is not empty."
        )

    metrics = {name: _mean([result.metrics[name] for result in per_query]) for name in ks.names}
    return EvalResult(
        metrics=metrics,
        per_query=tuple(per_query),
        num_queries=len(per_query),
        queries_without_relevant=without_relevant,
        queries_missing_from_run=missing,
        rankings_ignored=ignored,
        queries_below_depth=below_depth,
        ks=ks,
    )


def evaluate_hits(
    hits: Mapping[str, Sequence[SearchHit]],
    qrels: Mapping[str, Mapping[str, int]],
    ks: MetricKs = DEFAULT_KS,
    how: Aggregation = "max",
) -> EvalResult:
    """`aggregate` then `evaluate` - the whole chunk-hits-to-metrics path.

    The convenience that keeps the two steps from drifting apart at a call
    site: a sweep scores every config through this, so the aggregation used is
    always the one reported.
    """
    rankings = {
        query_id: [doc.doc_id for doc in aggregate(query_hits, how)]
        for query_id, query_hits in hits.items()
    }
    return evaluate(rankings, qrels, ks)


# --- what perfect retrieval can actually score here ---


def ceiling(
    qrels: Mapping[str, Mapping[str, int]],
    unretrievable: Iterable[str],
    ks: MetricKs = DEFAULT_KS,
) -> EvalResult:
    """The best score achievable on this split given documents that cannot be
    retrieved at all.

    FiQA has 38 empty documents, which produce no chunks and are therefore
    absent from the index - yet all 38 are judged (GOTCHAS.md, `chunking.py`
    item 4). So a perfect retriever scores below 1.0, and "we are 0.14 under
    the leaderboard" needs to know how much of that is the dataset.

    Computed by scoring the ideal ranking through the same metric code rather
    than with a closed-form correction, which makes it a self-check too: with
    nothing unretrievable every metric here is exactly 1.0 (recall and nDCG by
    construction; precision@k only where every query has >= k relevant
    documents, which is why precision's ceiling is well below 1.0 and is NOT a
    sign of anything wrong).

    `warn_on_short` is off: an ideal ranking is only as long as the query has
    relevant documents, which is not a retrieval depth problem.
    """
    excluded = frozenset(unretrievable)
    rankings = {query_id: ideal_ranking(judged, excluded) for query_id, judged in qrels.items()}
    return evaluate(rankings, qrels, ks, warn_on_short=False)


def unretrievable_judgments(
    qrels: Mapping[str, Mapping[str, int]], unretrievable: Iterable[str]
) -> dict[str, frozenset[str]]:
    """query_id -> the positively judged documents it can never retrieve.

    Only queries with at least one. The per-query companion to `ceiling()`: it
    names the queries whose score is capped, so a failure analysis does not
    spend time on query 5206's missing document.
    """
    excluded = frozenset(unretrievable)
    affected = {}
    for query_id, judged in qrels.items():
        lost = relevant_docs(judged) & excluded
        if lost:
            affected[query_id] = lost
    return affected


# --- __main__ only: the ceiling, measured, and a worked nDCG ---


def _main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from config import get_settings
    from dataset import SPLITS, download_fiqa, load_corpus, load_qrels

    settings = get_settings()
    paths = download_fiqa(settings.raw_dir / "fiqa")

    # The unretrievable set, derived the same way chunking derives it: a
    # document whose embedded content is empty produces no chunks. Read from
    # the corpus rather than hardcoded, so it stays true if the corpus moves.
    empty = frozenset(
        doc.doc_id
        for doc in load_corpus(paths.corpus)
        if not doc.content(settings.concat_title, settings.title_separator).strip()
    )
    print(f"\nunretrievable (empty) documents in the corpus: {len(empty)}")

    for split in SPLITS:
        qrels = load_qrels(paths.qrels[split])
        affected = unretrievable_judgments(qrels, empty)
        lost = sum(len(docs) for docs in affected.values())
        perfect = ceiling(qrels, frozenset())
        capped = ceiling(qrels, empty)
        print(f"\n=== {split}: {len(qrels):,} queries, {len(affected)} capped ({lost} judgments)")
        for name in DEFAULT_KS.names:
            no_ceiling = perfect.metrics[name]
            with_ceiling = capped.metrics[name]
            note = "" if no_ceiling == with_ceiling else f"   <- -{no_ceiling - with_ceiling:.5f}"
            print(f"  {name:<14} ideal={no_ceiling:.5f}  achievable={with_ceiling:.5f}{note}")
        if split == "test":
            for query_id, docs in sorted(affected.items()):
                print(f"  capped query {query_id}: cannot retrieve {sorted(docs)}")


if __name__ == "__main__":
    _main()
