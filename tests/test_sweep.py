"""The sweep: depth-vs-cutoff clamping, split lockstep, and the result schema.

Run with: uv run pytest tests/test_sweep.py -v
Skip the live half with: uv run pytest -m "not integration"

Most of this is pure - no Qdrant, no models. The result files get the most
attention because a Streamlit UI is going to be built over them: the whole
point of writing a schema down is that something asserts it, so the round-trip
tests load the JSON and the JSONL back and check the documented keys rather
than trusting the writer.

The live half uses the same throwaway discipline as tests/test_search.py: one
collection per test, named `_t11_<test>_<run>`, dropped at teardown and ONLY if
this process created it. A pre-existing name is a hard failure, never something
to clear. KEEP_TEST_COLLECTIONS=1 keeps them.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import QdrantClient

from config import Settings
from dataset import FiqaPaths
from metrics import DEFAULT_KS, MetricKs, ceiling, evaluate
from search import SearchConfig
from store import Manifest, QdrantStore, SearchHit
from sweep import (
    RESULT_SCHEMA_VERSION,
    ConfigResult,
    MissingQueryTextError,
    StaleCollectionError,
    check_searchable,
    comparison_table,
    format_hits,
    load_split,
    metric_ks_for_depth,
    per_query_writer,
    primary_metric,
    result_files,
    run_metadata,
    snippet,
    write_results,
)

PREFIX = "_t11_"
RUN = uuid.uuid4().hex[:8]


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {"dense_model": "test/tiny", "dense_dim": 8}
    base.update(overrides)
    return Settings(**base)


def _config_result(name: str, ndcg: float, ks: MetricKs = DEFAULT_KS) -> ConfigResult:
    """A real ConfigResult built through metrics.evaluate - no mocks.

    `ndcg` is dialled in by how many relevant documents sit at rank 1: a query
    whose single relevant document is first scores 1.0, and one that misses
    entirely scores 0.0, so a mean of `ndcg` comes from the right proportion.
    """
    cfg = SearchConfig(dense=True) if name == "dense" else SearchConfig(dense=False, sparse=name)
    total = 10
    good = round(ndcg * total)
    qrels = {f"q{i}": {f"d{i}": 1} for i in range(total)}
    rankings = {f"q{i}": ([f"d{i}"] if i < good else ["other"]) for i in range(total)}
    return ConfigResult(
        config=cfg,
        result=evaluate(rankings, qrels, ks, warn_on_short=False),
        search_s=1.5,
        eval_s=0.25,
        dense_encodings=total if name == "dense" else 0,
        sparse_encodings=0 if name == "dense" else total,
    )


def _hit(doc_id: str, score: float, text: str = "some chunk text") -> SearchHit:
    return SearchHit(
        id=f"id-{doc_id}", score=score, text=text, doc_id=doc_id, chunk_index=0, payload={}
    )


# --- depth vs cutoffs ---


class TestMetricKsForDepth:
    def test_a_cutoff_deeper_than_the_retrieval_is_clamped_not_reported_as_is(self) -> None:
        """The whole point. recall@100 over 10 documents is recall@10, and
        reporting it under its original name reads as poor deep recall rather
        than as a depth mistake."""
        ks, clamped = metric_ks_for_depth(10)
        assert "recall@100" not in ks.names
        assert "recall@10" in ks.names
        assert clamped == {"recall@100": 10}
        assert ks.max_k == 10

    def test_a_deep_enough_run_clamps_nothing(self) -> None:
        ks, clamped = metric_ks_for_depth(100)
        assert ks == DEFAULT_KS
        assert clamped == {}
        assert "recall@100" in ks.names

    def test_collapsed_cutoffs_are_deduped_rather_than_crashing(self) -> None:
        """recall@10 and recall@100 both become recall@10 at doc_k=10, and
        MetricKs rejects duplicate cutoffs outright."""
        ks, _ = metric_ks_for_depth(10)
        assert ks.recall == (1, 5, 10)
        assert len(set(ks.names)) == len(ks.names)

    def test_no_metric_family_can_empty_out(self) -> None:
        """nDCG in particular: it is the primary number and the sort key, so a
        depth below its cutoff must clamp it rather than drop it."""
        ks, clamped = metric_ks_for_depth(1)
        assert ks.ndcg == (1,)
        assert ks.recall == (1,)
        assert ks.mrr == (1,)
        assert ks.precision == (1,)
        assert clamped["ndcg@10"] == 1
        assert primary_metric(ks) == "ndcg@1"

    def test_primary_metric_follows_the_clamp(self) -> None:
        assert primary_metric(DEFAULT_KS) == "ndcg@10"
        assert primary_metric(metric_ks_for_depth(4)[0]) == "ndcg@4"

    def test_a_depth_below_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="must be >= 1"):
            metric_ks_for_depth(0)


# --- the split ---


def _write_split(tmp_path: Path, qrels_rows: str, queries: Mapping[str, str]) -> FiqaPaths:
    """A minimal FiqaPaths over real files, so load_split goes through the real
    parsers rather than a stub."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    qrels_path = tmp_path / "test.tsv"
    qrels_path.write_text("query-id\tcorpus-id\tscore\n" + qrels_rows, encoding="utf-8")
    queries_path = tmp_path / "queries.parquet"
    pq.write_table(pa.table({"_id": list(queries), "text": list(queries.values())}), queries_path)
    return FiqaPaths(
        corpus=tmp_path / "corpus.parquet",
        queries=queries_path,
        qrels={"train": qrels_path, "dev": qrels_path, "test": qrels_path},
    )


class TestLoadSplit:
    def test_queries_are_filtered_to_the_split(self, tmp_path: Path) -> None:
        """FiQA ships every split's queries in one file with nothing marking
        which split they belong to, so the qrels are the only filter."""
        paths = _write_split(
            tmp_path,
            "q1\td1\t1\nq2\td2\t1\n",
            {"q1": "first", "q2": "second", "q9": "a train query"},
        )
        queries, qrels = load_split(paths, "test")
        assert set(queries) == {"q1", "q2"}
        assert set(qrels) == {"q1", "q2"}

    def test_limit_truncates_the_qrels_as_well_as_the_queries(self, tmp_path: Path) -> None:
        """evaluate() iterates the qrels, so a limit applied only to the queries
        would leave the rest judged-but-unranked and scored as zeros - which
        would report roughly limit/len(split) of the real nDCG."""
        paths = _write_split(
            tmp_path,
            "q1\td1\t1\nq2\td2\t1\nq3\td3\t1\n",
            {"q1": "a", "q2": "b", "q3": "c"},
        )
        queries, qrels = load_split(paths, "test", limit=2)
        assert set(queries) == set(qrels)
        assert len(qrels) == 2

    def test_the_limited_subset_is_the_same_on_every_run(self, tmp_path: Path) -> None:
        paths = _write_split(
            tmp_path,
            "q3\td3\t1\nq1\td1\t1\nq2\td2\t1\n",
            {"q1": "a", "q2": "b", "q3": "c"},
        )
        first = set(load_split(paths, "test", limit=2)[1])
        assert first == {"q1", "q2"}  # sorted by query id, not file order
        assert set(load_split(paths, "test", limit=2)[1]) == first

    def test_a_judged_query_with_no_text_is_fatal(self, tmp_path: Path) -> None:
        """Skipping it would score it as an empty ranking (convention 8) and
        drag the mean down with no symptom."""
        paths = _write_split(tmp_path, "q1\td1\t1\nq2\td2\t1\n", {"q1": "only this one"})
        with pytest.raises(MissingQueryTextError, match="q2"):
            load_split(paths, "test")

    def test_a_zero_limit_is_refused(self, tmp_path: Path) -> None:
        paths = _write_split(tmp_path, "q1\td1\t1\n", {"q1": "a"})
        with pytest.raises(ValueError, match="must be >= 1"):
            load_split(paths, "test", limit=0)


# --- the table ---


class TestComparisonTable:
    def test_rows_are_sorted_by_the_primary_metric_descending(self) -> None:
        results = [
            _config_result("bm25", 0.2),
            _config_result("dense", 0.9),
            _config_result("splade", 0.5),
        ]
        lines = comparison_table(results, DEFAULT_KS).splitlines()
        names = [line.split()[0] for line in lines[2:]]
        assert names == ["dense", "splade", "bm25"]

    def test_columns_are_the_metric_names_in_ks_order_ndcg_first(self) -> None:
        table = comparison_table([_config_result("dense", 0.5)], DEFAULT_KS)
        header = table.splitlines()[0].split()
        assert header[0] == "config"
        assert header[1:] == list(DEFAULT_KS.names)

    def test_the_perfect_retrieval_row_is_included_when_supplied(self) -> None:
        """Required next to any raw recall@k or precision@k: FiQA's are bounded
        well below 1.0 by the number of relevant documents per query."""
        qrels = {f"q{i}": {f"d{i}": 1} for i in range(10)}
        table = comparison_table(
            [_config_result("dense", 0.5)], DEFAULT_KS, ceiling(qrels, frozenset())
        )
        assert "perfect retrieval" in table

    def test_a_clamped_ks_tabulates_without_a_key_error(self) -> None:
        """The sort key is derived from ks, so a run at doc_k=10 must not look
        for the ndcg@10 of a DEFAULT_KS it never computed."""
        ks, _ = metric_ks_for_depth(5)
        table = comparison_table([_config_result("dense", 0.5, ks)], ks)
        assert "ndcg@5" in table.splitlines()[0]

    def test_no_results_raises_rather_than_printing_an_empty_table(self) -> None:
        with pytest.raises(ValueError, match="no results"):
            comparison_table([], DEFAULT_KS)


# --- result files: the schema a UI will be built over ---


class TestResultFiles:
    def test_the_pair_shares_a_stem(self, tmp_path: Path) -> None:
        files = result_files(tmp_path, "01_simple_rag", "deadbeef")
        assert files.jsonl.name == f"{files.stem}_per_query.jsonl"

    def test_the_name_carries_the_timestamp_experiment_and_config_hash(
        self, tmp_path: Path
    ) -> None:
        when = datetime(2026, 11, 30, 7, 15, 30, tzinfo=UTC)
        files = result_files(tmp_path, "01_simple_rag", "deadbeef", when)
        assert files.json.name == "20261130T071530Z_01_simple_rag_deadbeef.json"

    def test_the_name_has_no_characters_that_need_shell_quoting(self, tmp_path: Path) -> None:
        name = result_files(tmp_path, "01_simple_rag", "deadbeef").json.name
        assert not set(name) & set(' :*?"<>|')

    def test_the_directory_is_created_before_any_retrieval_runs(self, tmp_path: Path) -> None:
        """A sweep that discovers an unwritable path after the retrieval has
        already run has thrown the retrieval away."""
        target = tmp_path / "nested" / "results"
        result_files(target, "e", "h")
        assert target.is_dir()


class TestWriteResults:
    @pytest.fixture
    def written(self, tmp_path: Path) -> dict[str, Any]:
        results = [_config_result("bm25", 0.2), _config_result("dense", 0.9)]
        qrels = {f"q{i}": {f"d{i}": 1} for i in range(10)}
        run = run_metadata(
            _settings(),
            collection_name="a-collection",
            split="test",
            limit=None,
            device="mps",
            doc_k=100,
            over_retrieval=4,
            pooling="max",
            ks=DEFAULT_KS,
            clamped_metrics={},
            num_queries=10,
            collection_points=219,
            manifest=None,
            durations_sec={"total": 1.0},
        )
        path = write_results(
            tmp_path / "r.json", run, results, DEFAULT_KS, ceiling(qrels, frozenset())
        )
        loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return loaded

    def test_the_documented_top_level_shape(self, written: dict[str, Any]) -> None:
        assert set(written) == {"run", "configs", "ceiling"}

    def test_the_run_block_carries_every_documented_field(self, written: dict[str, Any]) -> None:
        required = {
            "timestamp",
            "experiment",
            "dataset",
            "split",
            "collection_name",
            "config_hash",
            "dense_model",
            "sparse_models",
            "chunker",
            "limit",
            "device",
            "durations_sec",
        }
        assert required <= set(written["run"])
        assert written["run"]["schema_version"] == RESULT_SCHEMA_VERSION

    def test_the_run_block_records_what_was_measured_not_only_what_was_ingested(
        self, written: dict[str, Any]
    ) -> None:
        """None of these is in config_hash, and two files with the same hash and
        a different doc_k are not comparable rows."""
        run = written["run"]
        assert run["doc_k"] == 100
        assert run["over_retrieval"] == 4
        assert run["chunk_limit"] == 400
        assert run["pooling"] == "max"
        assert run["primary_metric"] == "ndcg@10"
        assert run["metrics"] == list(DEFAULT_KS.names)

    def test_each_config_carries_flat_metrics_keyed_by_metric_name(
        self, written: dict[str, Any]
    ) -> None:
        for entry in written["configs"]:
            assert set(entry["metrics"]) == set(DEFAULT_KS.names)
            assert all(isinstance(v, float) for v in entry["metrics"].values())
            assert set(entry["timing"]) == {
                "search_sec",
                "evaluate_sec",
                "ms_per_query",
                "dense_encodings",
                "sparse_encodings",
            }

    def test_configs_are_sorted_like_the_table_best_first(self, written: dict[str, Any]) -> None:
        assert [c["name"] for c in written["configs"]] == ["dense", "bm25"]

    def test_the_convention_counters_are_in_the_file_not_only_the_log(
        self, written: dict[str, Any]
    ) -> None:
        """A mean is not interpretable without knowing what it was taken over."""
        for entry in written["configs"]:
            assert entry["queries_without_relevant"] == 0
            assert entry["queries_missing_from_run"] == 0
            assert entry["rankings_ignored"] == 0
            assert "queries_below_depth" in entry

    def test_the_ceiling_is_recorded_so_raw_recall_can_be_read_against_it(
        self, written: dict[str, Any]
    ) -> None:
        assert set(written["ceiling"]["metrics"]) == set(DEFAULT_KS.names)
        assert written["ceiling"]["metrics"]["ndcg@10"] == pytest.approx(1.0)

    def test_a_clamped_cutoff_is_named_in_the_file(self, tmp_path: Path) -> None:
        """`{"recall@100": 10}` is the only thing that stops a shallow column
        being read as a deep one."""
        ks, clamped = metric_ks_for_depth(10)
        run = run_metadata(
            _settings(),
            collection_name="c",
            split="test",
            limit=None,
            device="cpu",
            doc_k=10,
            over_retrieval=4,
            pooling="max",
            ks=ks,
            clamped_metrics=clamped,
            num_queries=10,
            collection_points=1,
            manifest=None,
            durations_sec={},
        )
        path = write_results(tmp_path / "r.json", run, [_config_result("dense", 0.5, ks)], ks)
        loaded = json.loads(path.read_text(encoding="utf-8"))
        assert loaded["run"]["clamped_metrics"] == {"recall@100": 10}
        assert "recall@100" not in loaded["configs"][0]["metrics"]


class TestPerQueryWriter:
    def test_records_land_on_disk_per_config_not_buffered_to_the_end(self, tmp_path: Path) -> None:
        """The crash-safety property: a sweep is minutes of retrieval, and a
        failure in the last config must not cost the first ones."""
        path = tmp_path / "pq.jsonl"
        with per_query_writer(path, "test") as write:
            write(_config_result("dense", 0.5))
            # Read it back from a SEPARATE handle while the writer is still
            # open - that is what "flushed as the sweep runs" has to mean.
            assert len(path.read_text(encoding="utf-8").splitlines()) == 10
            write(_config_result("bm25", 0.5))
            assert len(path.read_text(encoding="utf-8").splitlines()) == 20

    def test_one_object_per_config_and_query_each_self_describing(self, tmp_path: Path) -> None:
        path = tmp_path / "pq.jsonl"
        with per_query_writer(path, "test") as write:
            write(_config_result("dense", 0.5))
            write(_config_result("bm25", 0.5))
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert len(records) == 20
        assert {r["config"] for r in records} == {"dense", "bm25"}
        assert {r["split"] for r in records} == {"test"}
        # A line has to be readable on its own to be worth appending mid-run.
        assert len({(r["config"], r["query_id"]) for r in records}) == 20

    def test_every_line_is_flat_with_the_metrics_at_the_top_level(self, tmp_path: Path) -> None:
        path = tmp_path / "pq.jsonl"
        with per_query_writer(path, "test") as write:
            write(_config_result("dense", 0.5))
        record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
        required = {
            "config",
            "split",
            "query_id",
            "retrieved",
            "relevant_retrieved",
            "relevant_ranks",
            "relevant_missed",
            "num_relevant",
            "first_relevant_rank",
            "depth",
        }
        assert required <= set(record)
        assert set(DEFAULT_KS.names) <= set(record)
        assert isinstance(record["ndcg@10"], float)

    def test_appending_twice_does_not_truncate_the_first_run(self, tmp_path: Path) -> None:
        path = tmp_path / "pq.jsonl"
        for _ in range(2):
            with per_query_writer(path, "test") as write:
                write(_config_result("dense", 0.5))
        assert len(path.read_text(encoding="utf-8").splitlines()) == 20


# --- interactive formatting ---


class TestSnippet:
    def test_whitespace_is_collapsed_to_one_line(self) -> None:
        assert snippet("a\n\nb   c\t d") == "a b c d"

    def test_long_text_is_truncated_with_an_ellipsis(self) -> None:
        out = snippet("x" * 500, width=20)
        assert len(out) == 20
        assert out.endswith("…")

    def test_short_text_is_untouched(self) -> None:
        assert snippet("short", width=20) == "short"

    def test_hits_are_numbered_from_one_with_score_doc_id_and_chunk(self) -> None:
        out = format_hits([_hit("d1", 0.9), _hit("d2", 0.5)], 0.123)
        lines = out.splitlines()
        assert lines[0].split()[:2] == ["1", "0.9000"]
        assert "d1" in lines[0]
        assert "chunk=0" in lines[0]
        assert lines[1].split()[0] == "2"
        assert "123ms" in lines[-1]

    def test_no_hits_says_so_rather_than_printing_nothing(self) -> None:
        assert format_hits([], 0.1).strip() == "no hits"


# --- live: the pre-flight refusals ---


@pytest.fixture(scope="module")
def client() -> QdrantClient:
    settings = Settings()
    client = QdrantClient(url=settings.qdrant_url, timeout=int(settings.qdrant_timeout))
    try:
        client.get_collections()
    except Exception as exc:  # pragma: no cover - the whole class is skipped
        pytest.skip(f"no live Qdrant at {settings.qdrant_url}: {exc}")
    return client


@pytest.mark.integration
class TestCheckSearchable:
    @pytest.fixture
    def store(self, request: pytest.FixtureRequest, client: QdrantClient) -> Iterator[QdrantStore]:
        name = f"{PREFIX}{request.node.name[5:][:28]}_{RUN}".lower()
        store = QdrantStore(settings=_settings(), client=client, collection_name=name)
        if store.exists():
            pytest.fail(f"{name!r} already exists; drop it by hand before re-running")

        yield store

        if not store.exists():
            return
        if os.environ.get("KEEP_TEST_COLLECTIONS"):
            print(f"\n[kept] {store.collection_name} ({store.count()} points)")
            return
        assert store.collection_name.startswith(PREFIX)  # belt and braces
        store.drop_collection()

    def test_a_missing_collection_refuses_and_names_the_splade_rename_trap(
        self, store: QdrantStore
    ) -> None:
        """--with-splade changes config_hash and therefore the collection NAME,
        so the symptom of a splade sweep with no splade ingest is a MISSING
        collection, not an unavailable vector. The message has to say so."""
        with pytest.raises(StaleCollectionError, match="does not exist"):
            check_searchable(store, require_complete=True)

    def test_a_partial_collection_refuses_for_a_sweep(self, store: QdrantStore) -> None:
        """A table of numbers depressed by missing chunks, with nothing in it
        saying so, is the worst possible output."""
        store.ensure_collection(
            Manifest.from_settings(
                store.settings,
                corpus_fingerprint="fp",
                doc_count=10,
                expected_chunks=10,
                dense_revision="rev",
            )
        )
        with pytest.raises(StaleCollectionError, match="0 of 10 expected chunks"):
            check_searchable(store, require_complete=True)

    def test_a_partial_collection_is_only_a_warning_for_interactive_use(
        self, store: QdrantStore, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Browsing is exploration, not a measurement."""
        store.ensure_collection(
            Manifest.from_settings(
                store.settings,
                corpus_fingerprint="fp",
                doc_count=10,
                expected_chunks=10,
                dense_revision="rev",
            )
        )
        with caplog.at_level("WARNING"):
            result = check_searchable(store, require_complete=False)
        assert result.points == 0
        assert "PARTIAL" in caplog.text

    def test_the_corpus_fields_are_left_unasserted_so_no_chunking_pass_is_paid(
        self, store: QdrantStore
    ) -> None:
        """check_config(), not check(): the full check re-derives
        expected_chunks from a real chunking pass, which needs the dense model's
        tokenizer. A query-time caller must not pay ~50s for that."""
        store.ensure_collection(
            Manifest.from_settings(
                store.settings,
                corpus_fingerprint="whatever-corpus",
                doc_count=999_999,
                expected_chunks=0,
                dense_revision="rev",
            )
        )
        store.mark_complete()
        result = check_searchable(store, require_complete=True)
        assert result.corpus_verified is False
