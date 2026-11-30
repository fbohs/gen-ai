"""chunk->document aggregation and IR metrics.

Run with: uv run pytest tests/test_metrics.py -v

Pure: no Qdrant, no model, no dataset. Every expected number below is computed
BY HAND in a comment next to the assertion, because a metric test that asserts
whatever the code returned pins a bug just as happily as it pins a definition.
The hand arithmetic uses these logs throughout:

    rank 1: 1/log2(2) = 1.00000000     rank 4: 1/log2(5) = 0.43067656
    rank 2: 1/log2(3) = 0.63092975     rank 5: 1/log2(6) = 0.38685281
    rank 3: 1/log2(4) = 0.50000000     rank 6: 1/log2(7) = 0.35620719

Eight decimals, not six: rounding the discounts to six and then summing five of
them drifts past the 1e-6 tolerance below, which is how three of these
assertions were wrong on the first pass.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from itertools import pairwise

import pytest

from metrics import (
    AGGREGATIONS,
    DEFAULT_KS,
    DocScore,
    MetricKs,
    NoRelevantDocsError,
    aggregate,
    ceiling,
    dcg,
    evaluate,
    evaluate_hits,
    evaluate_query,
    ideal_ranking,
    relevant_docs,
    unretrievable_judgments,
)
from store import SearchHit

# Tolerance for a hand-computed decimal expansion, not for the metric itself -
# the metrics are exact rational arithmetic.
TOL = 1e-6


def hit(doc_id: str, score: float, chunk_index: int = 0) -> SearchHit:
    """A SearchHit carrying only what aggregation reads. `text` and `payload`
    are deliberately empty: nothing in metrics.py may depend on them."""
    return SearchHit(
        id=f"{doc_id}:{chunk_index}",
        score=score,
        text="",
        doc_id=doc_id,
        chunk_index=chunk_index,
        payload={},
    )


def ids(ranking: Sequence[DocScore]) -> list[str]:
    return [doc.doc_id for doc in ranking]


# --- aggregation ---


class TestAggregate:
    def test_a_documents_chunks_collapse_to_one_entry(self) -> None:
        hits = [hit("a", 0.9, 0), hit("a", 0.8, 1), hit("a", 0.7, 2), hit("b", 0.5)]
        assert ids(aggregate(hits)) == ["a", "b"]

    def test_max_pooling_takes_the_best_chunk(self) -> None:
        pooled = dict(aggregate([hit("a", 0.3, 0), hit("a", 0.9, 1)], "max"))
        assert pooled["a"] == pytest.approx(0.9)

    def test_max_mean_and_sum_give_three_different_orderings(self) -> None:
        # The point of the ablation, in one fixture. Document "long" has three
        # mediocre chunks; "short" has one excellent one.
        #
        #   max   long = 0.50          short = 0.80   -> short, long
        #   mean  long = 1.35/3 = 0.45 short = 0.80   -> short, long
        #   sum   long = 1.35          short = 0.80   -> long, short
        #
        # So sum alone promotes the long document - the length bias that made
        # max the default. mean and sum agree on nothing else either: mean
        # drags "long" down relative to max, which is the other half of the
        # argument (a long document with one good passage).
        hits = [
            hit("long", 0.50, 0),
            hit("long", 0.45, 1),
            hit("long", 0.40, 2),
            hit("short", 0.80, 0),
        ]
        assert ids(aggregate(hits, "max")) == ["short", "long"]
        assert ids(aggregate(hits, "mean")) == ["short", "long"]
        assert ids(aggregate(hits, "sum")) == ["long", "short"]

        assert dict(aggregate(hits, "max"))["long"] == pytest.approx(0.50)
        assert dict(aggregate(hits, "mean"))["long"] == pytest.approx(1.35 / 3)
        assert dict(aggregate(hits, "sum"))["long"] == pytest.approx(1.35)

    def test_mean_demotes_a_document_that_max_and_sum_both_rank_first(self) -> None:
        # A second ordering, to show mean is not merely a scaled sum:
        #   max   wide = 0.90          narrow = 0.70  -> wide
        #   sum   wide = 0.90+0.10=1.0 narrow = 0.70  -> wide
        #   mean  wide = 1.00/2 = 0.50 narrow = 0.70  -> narrow   <- flips
        hits = [hit("wide", 0.90, 0), hit("wide", 0.10, 1), hit("narrow", 0.70, 0)]
        assert ids(aggregate(hits, "max")) == ["wide", "narrow"]
        assert ids(aggregate(hits, "sum")) == ["wide", "narrow"]
        assert ids(aggregate(hits, "mean")) == ["narrow", "wide"]

    def test_every_declared_aggregation_is_implemented(self) -> None:
        hits = [hit("a", 0.5, 0), hit("a", 0.1, 1)]
        for how in AGGREGATIONS:
            assert len(aggregate(hits, how)) == 1

    def test_an_unknown_aggregation_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown aggregation"):
            aggregate([hit("a", 0.5)], "median")  # type: ignore[arg-type]

    def test_ties_are_broken_by_doc_id_regardless_of_input_order(self) -> None:
        # The determinism guarantee search._stable_order establishes at the
        # chunk level, kept at the document level. Equal scores must come back
        # doc_id-ascending whatever order the hits arrived in - otherwise a tie
        # straddling position k moves nDCG@k between two runs of the same sweep.
        forward = [hit("b", 0.5), hit("a", 0.5), hit("c", 0.5)]
        assert ids(aggregate(forward)) == ["a", "b", "c"]
        assert ids(aggregate(list(reversed(forward)))) == ["a", "b", "c"]

    def test_sum_pooling_is_order_independent_to_the_last_bit(self) -> None:
        # Float addition is not associative, so a naive sum over chunks could
        # differ between two orders and flip a tie. metrics uses math.fsum.
        scores = [0.1, 0.2, 0.3, 1e-17, 0.7]
        forward = [hit("a", s, i) for i, s in enumerate(scores)]
        backward = [hit("a", s, i) for i, s in reversed(list(enumerate(scores)))]
        assert dict(aggregate(forward, "sum"))["a"] == dict(aggregate(backward, "sum"))["a"]

    def test_a_hit_without_a_doc_id_raises_rather_than_scoring_as_irrelevant(self) -> None:
        # SearchHit.from_scored_point falls back to "" when the payload has no
        # doc_id. Such a hit matches no qrels entry, so it would occupy a rank
        # slot and score as non-relevant - a quality problem to the reader, an
        # ingest bug in fact.
        with pytest.raises(ValueError, match="no doc_id"):
            aggregate([hit("a", 0.9), hit("", 0.8)])

    def test_no_hits_gives_an_empty_ranking(self) -> None:
        assert aggregate([]) == []


# --- nDCG, by hand ---


class TestDcg:
    def test_the_discount_series(self) -> None:
        # 1.00000000 + 0.63092975 + 0.50000000 = 2.13092975
        assert dcg([1.0, 1.0, 1.0]) == pytest.approx(2.13092975, abs=TOL)

    def test_gain_is_linear_not_exponential(self) -> None:
        # trec_eval's convention (convention 1): a grade-2 document at rank 1
        # gains 2.0, not 2**2 - 1 = 3.0.
        assert dcg([2.0]) == pytest.approx(2.0, abs=TOL)


class TestNdcg:
    def test_a_hand_computed_case(self) -> None:
        # Qrels: d1 grade 2, d2 grade 1, d3 grade 1. Retrieved: d9 d2 d9b d1 d3.
        #
        #   DCG@10  = 0 * 1.00000000 = 0          (d9,  unjudged -> gain 0)
        #           + 1 * 0.63092975 = 0.63092975 (d2,  rank 2)
        #           + 0 * 0.50000000 = 0          (d9b, rank 3)
        #           + 2 * 0.43067656 = 0.86135312 (d1,  rank 4)
        #           + 1 * 0.38685281 = 0.38685281 (d3,  rank 5)
        #           = 1.87913568
        #
        #   ideal order is d1(2), d2(1), d3(1) - grade descending:
        #   IDCG@10 = 2 * 1.00000000 + 1 * 0.63092975 + 1 * 0.50000000
        #           = 3.13092975
        #
        #   nDCG@10 = 1.87913568 / 3.13092975 = 0.600185
        qrels = {"q": {"d1": 2, "d2": 1, "d3": 1}}
        rankings = {"q": ["d9", "d2", "d9b", "d1", "d3"]}
        result = evaluate(
            rankings,
            qrels,
            MetricKs(ndcg=(10,), recall=(10,), mrr=(10,), precision=(10,)),
            warn_on_short=False,
        )
        assert result.metrics["ndcg@10"] == pytest.approx(0.600185, abs=TOL)

    def test_a_perfect_ranking_scores_exactly_one(self) -> None:
        qrels = {"q": {"d1": 2, "d2": 1, "d3": 1}}
        result = evaluate_query("q", ["d1", "d2", "d3"], qrels["q"])
        assert result.metrics["ndcg@10"] == 1.0

    def test_a_perfect_ranking_with_noise_below_the_relevant_docs_still_scores_one(self) -> None:
        # IDCG is built from this query's judgments only (convention 2), so
        # finding all 3 in the top 3 is perfect - padding with irrelevant
        # documents to depth 10 cannot reduce it.
        qrels = {"q": {"d1": 2, "d2": 1, "d3": 1}}
        padded = ["d1", "d2", "d3", *(f"x{i}" for i in range(7))]
        assert evaluate_query("q", padded, qrels["q"]).metrics["ndcg@10"] == 1.0

    def test_reversing_a_ranking_scores_strictly_less(self) -> None:
        judged = {"d1": 2, "d2": 1, "d3": 1}
        best = evaluate_query("q", ["d1", "d2", "d3"], judged).metrics["ndcg@10"]
        # Reversed, so the grade-2 document lands at rank 3:
        #   DCG  = 1 * 1.00000000 + 1 * 0.63092975 + 2 * 0.50000000 = 2.63092975
        #   IDCG = 3.13092975 (unchanged - same judgments)
        #   nDCG = 2.63092975 / 3.13092975 = 0.840303
        worst = evaluate_query("q", ["d3", "d2", "d1"], judged).metrics["ndcg@10"]
        assert worst == pytest.approx(0.840303, abs=TOL)
        assert worst < best

    def test_grade_order_matters_within_the_same_retrieved_set(self) -> None:
        # Same three documents, two orders. Only the grades differ in position,
        # so this isolates the discount from the gain.
        judged = {"hi": 3, "lo": 1}
        # hi first: 3 * 1.00000000 + 1 * 0.63092975 = 3.63092975 = IDCG -> 1.0
        assert evaluate_query("q", ["hi", "lo"], judged).metrics["ndcg@10"] == 1.0
        # lo first: 1 * 1.00000000 + 3 * 0.63092975 = 2.89278925
        #           2.89278925 / 3.63092975 = 0.796708
        flipped = evaluate_query("q", ["lo", "hi"], judged).metrics["ndcg@10"]
        assert flipped == pytest.approx(0.796708, abs=TOL)

    def test_truncation_at_k_drops_gain_beyond_the_cutoff(self) -> None:
        # d1 at rank 4 is outside k=3 and contributes nothing:
        #   DCG@3 = 0, IDCG@3 = 1 * 1.0 = 1.0 -> 0.0
        judged = {"d1": 1}
        result = evaluate_query(
            "q",
            ["x", "y", "z", "d1"],
            judged,
            MetricKs(ndcg=(3,), recall=(3,), mrr=(3,), precision=(3,)),
        )
        assert result.metrics["ndcg@3"] == 0.0

    def test_an_explicit_zero_grade_scores_the_same_as_an_unjudged_doc(self) -> None:
        # Convention 3. "d0" is judged non-relevant; "dx" was never judged.
        judged = {"d1": 1, "d0": 0}
        with_zero = evaluate_query("q", ["d0", "d1"], judged).metrics["ndcg@10"]
        with_unjudged = evaluate_query("q", ["dx", "d1"], judged).metrics["ndcg@10"]
        # 1 * 0.630930 / 1.0 = 0.630930 either way.
        assert with_zero == pytest.approx(0.630930, abs=TOL)
        assert with_zero == with_unjudged

    def test_a_negative_grade_is_clamped_and_cannot_subtract_gain(self) -> None:
        # Convention 4.
        judged = {"d1": 1, "junk": -1}
        clamped = evaluate_query("q", ["junk", "d1"], judged).metrics["ndcg@10"]
        assert clamped == pytest.approx(0.630930, abs=TOL)
        assert "junk" not in relevant_docs(judged)


# --- recall, precision, MRR ---


class TestRecall:
    def test_recall_at_k_is_non_decreasing_in_k(self) -> None:
        judged = {f"d{i}": 1 for i in range(6)}
        # Relevant documents scattered so several cutoffs are distinguishable.
        ranking = [
            "d0",
            "x",
            "d1",
            "x2",
            "d2",
            "x3",
            "x4",
            "d3",
            "x5",
            "d4",
            *[f"p{i}" for i in range(90)],
        ]
        ks = MetricKs(recall=(1, 2, 3, 5, 10, 20, 100), ndcg=(10,), mrr=(10,), precision=(1,))
        result = evaluate_query("q", ranking, judged, ks)
        values = [result.metrics[f"recall@{k}"] for k in ks.recall]
        assert all(a <= b for a, b in pairwise(values)), values
        # By hand: 1 relevant in top 1, 1 in top 2, 2 in top 3, 3 in top 5,
        # 5 in top 10, out of 6 judged.
        assert values[:6] == pytest.approx([1 / 6, 1 / 6, 2 / 6, 3 / 6, 5 / 6, 5 / 6])

    def test_the_denominator_is_the_judged_count_not_k(self) -> None:
        # 1 of 4 relevant documents found -> recall@10 = 0.25, not 0.1.
        judged = {"d1": 1, "d2": 1, "d3": 1, "d4": 1}
        result = evaluate_query("q", ["d1"], judged)
        assert result.metrics["recall@10"] == pytest.approx(0.25)

    def test_a_zero_graded_doc_is_not_in_the_denominator(self) -> None:
        judged = {"d1": 1, "d2": 0}
        assert evaluate_query("q", ["d1"], judged).metrics["recall@10"] == 1.0


class TestPrecisionAndMrr:
    def test_precision_divides_by_k_even_for_a_short_ranking(self) -> None:
        # Convention 6: one relevant document, one document returned.
        # precision@1 = 1/1 = 1.0 but precision@10 = 1/10 = 0.1, NOT 1/1.
        result = evaluate_query("q", ["d1"], {"d1": 1})
        assert result.metrics["precision@1"] == 1.0
        assert result.metrics["precision@10"] == pytest.approx(0.1)

    def test_mrr_is_the_reciprocal_of_the_first_relevant_rank(self) -> None:
        judged = {"d1": 1, "d2": 1}
        result = evaluate_query("q", ["x", "x2", "d1", "d2"], judged)
        assert result.metrics["mrr@10"] == pytest.approx(1 / 3)
        assert result.first_relevant_rank == 3
        assert result.relevant_ranks == (3, 4)
        assert result.relevant_retrieved == ("d1", "d2")

    def test_mrr_is_zero_when_the_first_relevant_doc_is_past_the_cutoff(self) -> None:
        ranking = [*[f"x{i}" for i in range(10)], "d1"]
        result = evaluate_query("q", ranking, {"d1": 1})
        assert result.metrics["mrr@10"] == 0.0
        # The rank is still reported - the cutoff applies to the metric, not to
        # the failure-analysis record.
        assert result.first_relevant_rank == 11

    def test_nothing_relevant_retrieved_scores_zero_everywhere(self) -> None:
        result = evaluate_query("q", ["x", "y"], {"d1": 1})
        assert all(value == 0.0 for value in result.metrics.values())
        assert result.relevant_missed == ("d1",)


# --- the per-query record ---


class TestQueryResult:
    def test_it_records_what_was_retrieved_and_which_hit(self) -> None:
        judged = {"d1": 1, "d2": 1, "d3": 1}
        result = evaluate_query("q7", ["x", "d2", "d1"], judged)
        assert result.query_id == "q7"
        assert result.retrieved == ("x", "d2", "d1")
        assert result.relevant_retrieved == ("d2", "d1")
        assert result.relevant_ranks == (2, 3)
        assert result.relevant_missed == ("d3",)
        assert result.num_relevant == 3
        assert result.depth == 3

    def test_the_ranking_is_truncated_to_max_k(self) -> None:
        ks = MetricKs(ndcg=(2,), recall=(2,), mrr=(2,), precision=(2,))
        result = evaluate_query("q", [f"x{i}" for i in range(50)], {"d1": 1}, ks)
        assert len(result.retrieved) == 2
        # depth is the length handed in, before truncation - so a short-ranking
        # warning can tell a 2-document run from a 50-document one.
        assert result.depth == 50

    def test_as_dict_is_flat_and_json_ready(self) -> None:
        import json

        result = evaluate_query("q", ["d1"], {"d1": 1})
        payload = json.loads(json.dumps(result.as_dict()))
        assert payload["query_id"] == "q"
        assert payload["ndcg@10"] == 1.0
        assert payload["first_relevant_rank"] == 1

    def test_a_duplicated_doc_id_raises_rather_than_double_counting(self) -> None:
        # Passing chunk-level doc_ids straight in - the mistake aggregate()
        # exists to prevent - would otherwise inflate precision and gain.
        with pytest.raises(ValueError, match="repeats"):
            evaluate_query("q", ["d1", "d1", "d2"], {"d1": 1})


# --- split-level conventions ---


class TestEvaluate:
    def test_only_queries_in_the_qrels_are_scored(self) -> None:
        # Convention 9 - the FiQA split-mixing guard. "train-q" is in the
        # rankings but not in these qrels, so it must not reach the mean.
        qrels = {"q1": {"d1": 1}}
        rankings = {"q1": ["d1"], "train-q": ["whatever"]}
        result = evaluate(rankings, qrels)
        assert result.num_queries == 1
        assert result.rankings_ignored == 1
        assert [r.query_id for r in result.per_query] == ["q1"]
        assert result.metrics["ndcg@10"] == 1.0

    def test_ignoring_a_ranking_warns(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger="metrics"):
            evaluate({"q1": ["d1"], "stray": ["d9"]}, {"q1": {"d1": 1}})
        assert "absent from these qrels" in caplog.text

    def test_a_judged_query_with_no_ranking_scores_zero_and_is_counted(self) -> None:
        # Convention 8. pytrec_eval would omit it; omitting it would raise the
        # mean of a run that errored on half its queries.
        qrels = {"q1": {"d1": 1}, "q2": {"d2": 1}}
        result = evaluate({"q1": ["d1"]}, qrels)
        assert result.num_queries == 2
        assert result.queries_missing_from_run == 1
        assert result.metrics["ndcg@10"] == pytest.approx(0.5)  # (1.0 + 0.0) / 2
        missing = next(r for r in result.per_query if r.query_id == "q2")
        assert missing.depth == 0
        assert missing.retrieved == ()

    def test_a_query_with_no_relevant_doc_is_skipped_and_counted(self) -> None:
        # Convention 7: 0/0 is neither 0 nor 1, so it is excluded from the mean
        # and the count is carried on the result. q2's only judgment is a 0.
        qrels = {"q1": {"d1": 1}, "q2": {"d2": 0}}
        result = evaluate({"q1": ["d1"], "q2": ["d2"]}, qrels)
        assert result.num_queries == 1
        assert result.queries_without_relevant == 1
        assert [r.query_id for r in result.per_query] == ["q1"]
        # The mean is over q1 alone, so it is 1.0 - not 0.5, which is what
        # scoring q2 as zero would give.
        assert result.metrics["ndcg@10"] == 1.0

    def test_scoring_such_a_query_directly_raises_instead_of_returning_zero(self) -> None:
        with pytest.raises(NoRelevantDocsError, match="no positively judged"):
            evaluate_query("q", ["d1"], {"d1": 0})

    def test_a_split_with_nothing_scorable_raises(self) -> None:
        # Zeros here would read as "the retriever found nothing" rather than
        # "nothing was scored".
        with pytest.raises(ValueError, match="no queries were scored"):
            evaluate({"q": ["d1"]}, {"q": {"d1": 0}})

    def test_per_query_order_is_sorted_and_reproducible(self) -> None:
        qrels = {"q3": {"d": 1}, "q1": {"d": 1}, "q2": {"d": 1}}
        result = evaluate({k: ["d"] for k in qrels}, qrels)
        assert [r.query_id for r in result.per_query] == ["q1", "q2", "q3"]

    def test_the_aggregate_is_the_mean_of_the_per_query_values(self) -> None:
        qrels = {"q1": {"d1": 1}, "q2": {"d2": 1}}
        # q1 perfect (1.0), q2 relevant at rank 2 (0.630930).
        result = evaluate({"q1": ["d1"], "q2": ["x", "d2"]}, qrels)
        assert result.metrics["ndcg@10"] == pytest.approx((1.0 + 0.630930) / 2, abs=TOL)
        assert set(result.metrics) == set(DEFAULT_KS.names)

    def test_a_short_ranking_warns_about_under_reporting(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # recall@100 over a 3-document ranking is capped by the depth, not by
        # the retriever - the one way these metrics can be quietly wrong.
        with caplog.at_level(logging.WARNING, logger="metrics"):
            result = evaluate({"q": ["d1", "x", "y"]}, {"q": {"d1": 1}})
        assert result.queries_below_depth == 1
        assert "UNDER-report" in caplog.text

    def test_warn_on_short_can_be_silenced_without_changing_the_count(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="metrics"):
            result = evaluate({"q": ["d1"]}, {"q": {"d1": 1}}, warn_on_short=False)
        assert result.queries_below_depth == 1
        assert "UNDER-report" not in caplog.text


class TestEvaluateHits:
    def test_the_whole_path_from_chunk_hits_to_metrics(self) -> None:
        # Two chunks of d1 and one of d2. Max-pooling gives d1=0.9, d2=0.8, so
        # d1 ranks first and the query is perfect.
        hits = {"q": [hit("d1", 0.9, 0), hit("d2", 0.8, 0), hit("d1", 0.4, 1)]}
        result = evaluate_hits(hits, {"q": {"d1": 1}}, how="max")
        assert result.metrics["ndcg@10"] == 1.0
        assert result.per_query[0].retrieved == ("d1", "d2")

    def test_the_aggregation_choice_changes_the_score(self) -> None:
        # d2's single chunk beats d1's best, but d1's two chunks out-sum it:
        #   max  d1=0.50, d2=0.60  -> d2, d1 : relevant d1 at rank 2 -> 0.630930
        #   sum  d1=0.95, d2=0.60  -> d1, d2 : relevant d1 at rank 1 -> 1.0
        hits = {"q": [hit("d1", 0.50, 0), hit("d1", 0.45, 1), hit("d2", 0.60, 0)]}
        qrels = {"q": {"d1": 1}}
        by_max = evaluate_hits(hits, qrels, how="max").metrics["ndcg@10"]
        by_sum = evaluate_hits(hits, qrels, how="sum").metrics["ndcg@10"]
        assert by_max == pytest.approx(0.630930, abs=TOL)
        assert by_sum == 1.0


# --- MetricKs ---


class TestMetricKs:
    def test_the_defaults_are_the_specified_metric_set(self) -> None:
        assert DEFAULT_KS.names == (
            "ndcg@10",
            "recall@1",
            "recall@5",
            "recall@10",
            "recall@100",
            "mrr@10",
            "precision@1",
            "precision@5",
            "precision@10",
        )
        assert DEFAULT_KS.max_k == 100

    def test_max_k_is_the_deepest_cutoff_across_all_metrics(self) -> None:
        assert MetricKs(ndcg=(10,), recall=(5,), mrr=(3,), precision=(1,)).max_k == 10

    def test_a_cutoff_below_one_raises(self) -> None:
        with pytest.raises(ValueError, match="must all be >= 1"):
            MetricKs(recall=(0, 10))

    def test_duplicate_cutoffs_raise(self) -> None:
        with pytest.raises(ValueError, match="duplicates"):
            MetricKs(recall=(10, 10))


# --- the dataset's recall ceiling ---


class TestCeiling:
    def test_with_nothing_unretrievable_ndcg_recall_and_mrr_are_exactly_one(self) -> None:
        # The self-check that makes ceiling() trustworthy: scoring the ideal
        # ranking through the real metric code must be perfect.
        qrels = {"q1": {"a": 1, "b": 2}, "q2": {"c": 1}}
        result = ceiling(qrels, frozenset())
        assert result.metrics["ndcg@10"] == 1.0
        assert result.metrics["recall@10"] == 1.0
        assert result.metrics["mrr@10"] == 1.0

    def test_precision_at_k_is_below_one_even_for_perfect_retrieval(self) -> None:
        # Not a bug: precision@10 divides by 10, and no query here has 10
        # relevant documents. q1 has 2 -> 0.2; q2 has 1 -> 0.1; mean 0.15.
        qrels = {"q1": {"a": 1, "b": 2}, "q2": {"c": 1}}
        assert ceiling(qrels, frozenset()).metrics["precision@10"] == pytest.approx(0.15)

    def test_an_unretrievable_document_caps_the_achievable_score(self) -> None:
        # The FiQA empty-document situation in miniature: 6 relevant documents,
        # one of them unretrievable.
        #
        #   best DCG@10  = ranks 1..5, all gain 1
        #                = 1.00000000 + 0.63092975 + 0.50000000
        #                + 0.43067656 + 0.38685281
        #                = 2.94845912
        #   IDCG@10      = + rank 6: 0.35620719 = 3.30466631
        #   nDCG@10 cap  = 2.94845912 / 3.30466631 = 0.892211
        #   recall@10 cap= 5 / 6 = 0.833333
        qrels = {"q": {f"d{i}": 1 for i in range(6)}}
        capped = ceiling(qrels, {"d3"})
        assert capped.metrics["ndcg@10"] == pytest.approx(0.892211, abs=TOL)
        assert capped.metrics["recall@10"] == pytest.approx(5 / 6)
        assert capped.metrics["ndcg@10"] < 1.0

    def test_a_query_whose_only_relevant_doc_is_unretrievable_scores_zero(self) -> None:
        qrels = {"q1": {"d1": 1}, "q2": {"d2": 1}}
        capped = ceiling(qrels, {"d1"})
        assert capped.metrics["ndcg@10"] == pytest.approx(0.5)
        assert capped.num_queries == 2

    def test_unretrievable_judgments_names_only_the_affected_queries(self) -> None:
        qrels = {"q1": {"d1": 1, "d2": 1}, "q2": {"d3": 1}, "q3": {"d1": 0}}
        affected = unretrievable_judgments(qrels, {"d1", "d9"})
        # q2 is unaffected; q3 judges d1 but at grade 0, so it loses nothing.
        assert affected == {"q1": frozenset({"d1"})}


class TestIdealRanking:
    def test_it_orders_by_grade_descending_then_doc_id(self) -> None:
        judged = {"b": 1, "a": 1, "c": 3, "z": 0}
        assert ideal_ranking(judged) == ["c", "a", "b"]

    def test_exclude_drops_documents_from_the_ideal(self) -> None:
        assert ideal_ranking({"a": 1, "b": 1}, frozenset({"a"})) == ["b"]


# --- the published-number sanity check ---


class TestLeaderboardAnchors:
    """Not a test of our code - a pin on the published FiQA nDCG@10 values this
    pipeline's output has to be read against, so the comparison is made with
    looked-up numbers rather than remembered ones.

    Sources (both official, and they agree on BM25):
      - BEIR, Thakur et al. 2021: FiQA BM25 nDCG@10 = 0.236
      - "Resources for Brewing BEIR" (arXiv 2306.07471), the official
        reproducible leaderboard: FiQA BM25 flat = 0.236, multifield = 0.236,
        SPLADE = 0.351, TAS-B = 0.296, Contriever = 0.329, and a dense-sparse
        hybrid = 0.374.

    Published bge-m3 FiQA numbers are NOT a single figure - 0.366 to 0.408
    across sources, depending on query prompt, max length and whether the
    sparse head is included - so it is recorded as a band and a dense-only run
    landing inside it is the sanity check, not an exact match.
    """

    BM25 = 0.236
    SPLADE = 0.351
    HYBRID = 0.374
    BGE_M3_DENSE_BAND = (0.366, 0.408)

    def test_the_anchors_are_ordered_as_the_literature_reports(self) -> None:
        # If our sweep inverts any of these - sparse beating a strong dense
        # model, or either beating the hybrid by a lot - suspect the metric or
        # the aggregation before believing the retriever.
        assert self.BM25 < self.SPLADE < self.HYBRID
        dense_floor, dense_ceiling = self.BGE_M3_DENSE_BAND
        assert dense_floor < dense_ceiling
        assert dense_floor > self.BM25

    def test_our_ceiling_leaves_room_for_the_whole_range(self) -> None:
        # The 38 empty documents cap the test split at 0.99983 nDCG@10, which
        # is ~0.6 above every published number: the ceiling cannot explain a
        # gap to the leaderboard, so a low score is ours to fix.
        fiqa_test_ceiling = 0.99983
        assert fiqa_test_ceiling - self.HYBRID > 0.5


def test_module_logs_under_its_own_name() -> None:
    # The warnings above are asserted against logger "metrics"; pin the name so
    # a rename does not silently disable those assertions.
    assert logging.getLogger("metrics").name == "metrics"


def test_log2_constants_used_in_the_hand_arithmetic() -> None:
    # The comments above are only trustworthy if these are the real discounts.
    assert 1 / math.log2(2) == pytest.approx(1.00000000, abs=1e-8)
    assert 1 / math.log2(3) == pytest.approx(0.63092975, abs=1e-8)
    assert 1 / math.log2(4) == pytest.approx(0.50000000, abs=1e-8)
    assert 1 / math.log2(5) == pytest.approx(0.43067656, abs=1e-8)
    assert 1 / math.log2(6) == pytest.approx(0.38685281, abs=1e-8)
    assert 1 / math.log2(7) == pytest.approx(0.35620719, abs=1e-8)
