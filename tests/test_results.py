"""The results reader: schema refusal, ceiling arithmetic, crash-tail tolerance.

Run with: uv run pytest tests/test_results.py -v

Pure - no Qdrant, no models, no Streamlit. `results.py` exists so the viewer's
interpretation of a result file is testable without starting a web server, and
this file is the reason that split was worth making.

Two tests here are load-bearing beyond their own assertions:

- `test_schema_version_matches_sweep` pins the constant `results.py`
  deliberately COPIES rather than imports (importing `sweep` drags in torch).
  If that copy is allowed to drift, the viewer silently misreads new files.

- `test_real_result_files_still_parse` reads whatever is actually in
  data/results/. It is the only test that can catch the writer and the reader
  disagreeing in practice; it skips rather than fails when the directory is
  empty, so a fresh clone is not blocked by it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from config import Settings
from results import (
    CEILING_LABEL,
    SUPPORTED_SCHEMA_VERSIONS,
    ResultSchemaError,
    comparability_warnings,
    compare_runs,
    discover_runs,
    load_per_query,
    load_run,
    table_rows,
    worst_queries,
)
from sweep import RESULT_SCHEMA_VERSION

METRICS = ["ndcg@10", "recall@10", "precision@10"]


def make_doc(
    *,
    stamp: str = "2026-11-30T03:12:25+00:00",
    split: str = "test",
    doc_k: int = 100,
    config_hash: str = "e7689a1b",
    num_queries: int = 648,
    metrics: list[str] | None = None,
    configs: list[dict[str, Any]] | None = None,
    ceiling: dict[str, float] | None = None,
    clamped: dict[str, int] | None = None,
    schema_version: int = RESULT_SCHEMA_VERSION,
) -> dict[str, Any]:
    """A minimal document shaped like sweep.write_results' output."""
    names = metrics if metrics is not None else METRICS
    return {
        "run": {
            "schema_version": schema_version,
            "timestamp": stamp,
            "experiment": "01_simple_rag",
            "dataset": "fiqa",
            "split": split,
            "collection_name": f"01_simple_rag_fiqa_{config_hash}",
            "config_hash": config_hash,
            "dense_model": "BAAI/bge-m3",
            "doc_k": doc_k,
            "pooling": "max",
            "metrics": names,
            "primary_metric": names[0],
            "clamped_metrics": clamped or {},
            "num_queries": num_queries,
            "ingest_status": "complete",
        },
        "configs": configs
        if configs is not None
        else [
            {
                "name": "bm25",
                "metrics": {"ndcg@10": 0.2393, "recall@10": 0.30, "precision@10": 0.07},
                "timing": {"ms_per_query": 10.0},
                "num_queries": num_queries,
                "queries_without_relevant": 0,
                "queries_missing_from_run": 0,
                "rankings_ignored": 0,
                "queries_below_depth": 0,
            },
            {
                "name": "dense",
                "metrics": {"ndcg@10": 0.4087, "recall@10": 0.4707, "precision@10": 0.1119},
                "timing": {"ms_per_query": 43.35},
                "num_queries": num_queries,
                "queries_without_relevant": 0,
                "queries_missing_from_run": 0,
                "rankings_ignored": 0,
                "queries_below_depth": 0,
            },
        ],
        "ceiling": {"metrics": ceiling}
        if ceiling is not None
        else {"metrics": {"ndcg@10": 1.0, "recall@10": 0.998, "precision@10": 0.2605}},
    }


def write_doc(tmp_path: Path, name: str, document: dict[str, Any]) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


# --- schema ---


def test_schema_version_matches_sweep() -> None:
    """results.py copies this constant instead of importing sweep (which would
    pull in torch). The copy must not drift."""
    assert RESULT_SCHEMA_VERSION in SUPPORTED_SCHEMA_VERSIONS


def test_loads_a_well_formed_file(tmp_path: Path) -> None:
    doc = load_run(write_doc(tmp_path, "run.json", make_doc()))
    assert doc.metrics == tuple(METRICS)
    assert doc.primary_metric == "ndcg@10"
    assert doc.config_names == ("bm25", "dense")
    assert doc.metric("dense", "ndcg@10") == pytest.approx(0.4087)
    assert doc.run["split"] == "test"


def test_unknown_schema_version_is_refused(tmp_path: Path) -> None:
    """The version field exists so a reader has one thing to branch on. An
    unreadable version must fail, not render under v1 assumptions."""
    path = write_doc(tmp_path, "future.json", make_doc(schema_version=999))
    with pytest.raises(ResultSchemaError, match="schema_version=999"):
        load_run(path)


def test_missing_schema_version_is_refused(tmp_path: Path) -> None:
    document = make_doc()
    del document["run"]["schema_version"]
    with pytest.raises(ResultSchemaError, match="schema_version"):
        load_run(write_doc(tmp_path, "old.json", document))


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda d: d.pop("run"), "'run'"),
        (lambda d: d.update(configs=[]), "non-empty list"),
        (lambda d: d.update(configs={"name": "dense"}), "non-empty list"),
        (lambda d: d.update(configs=[{"metrics": {}}]), "needs a 'name'"),
    ],
)
def test_structurally_broken_files_are_refused(tmp_path: Path, mutate: Any, match: str) -> None:
    document = make_doc()
    mutate(document)
    with pytest.raises(ResultSchemaError, match=match):
        load_run(write_doc(tmp_path, "broken.json", document))


def test_unparseable_json_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "truncated.json"
    path.write_text('{"run": {"schema_version": 1', encoding="utf-8")
    with pytest.raises(ResultSchemaError, match="cannot read as JSON"):
        load_run(path)


def test_top_level_list_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "list.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ResultSchemaError, match="not an object"):
        load_run(path)


def test_absent_ceiling_is_tolerated(tmp_path: Path) -> None:
    """sweep.write_results can emit `ceiling: null`. That is a file with no
    attainable-score row, not a broken file."""
    document = make_doc()
    document["ceiling"] = None
    doc = load_run(write_doc(tmp_path, "no_ceiling.json", document))
    assert doc.ceiling is None
    assert doc.ceiling_fraction("dense", "ndcg@10") is None
    assert all(not row.is_ceiling for row in table_rows(doc))


# --- derived views ---


def test_jsonl_path_is_derived_from_the_json_path(tmp_path: Path) -> None:
    doc = load_run(write_doc(tmp_path, "20261130T031130Z_01_simple_rag_e7689a1b.json", make_doc()))
    assert doc.jsonl_path.name == "20261130T031130Z_01_simple_rag_e7689a1b_per_query.jsonl"


def test_table_is_sorted_by_primary_metric_with_the_ceiling_last(tmp_path: Path) -> None:
    doc = load_run(write_doc(tmp_path, "run.json", make_doc()))
    rows = table_rows(doc)
    assert [r.name for r in rows] == ["dense", "bm25", CEILING_LABEL]
    assert rows[-1].is_ceiling
    assert rows[-1].values["precision@10"] == pytest.approx(0.2605)


def test_ceiling_fraction_reads_a_capped_metric_honestly(tmp_path: Path) -> None:
    """precision@10 caps at 0.2605 on this split. 0.1119 is 43% of attainable,
    not 11% of anything."""
    doc = load_run(write_doc(tmp_path, "run.json", make_doc()))
    assert doc.ceiling_fraction("dense", "precision@10") == pytest.approx(0.1119 / 0.2605)
    assert doc.ceiling_fraction("dense", "ndcg@10") == pytest.approx(0.4087)


def test_zero_ceiling_has_no_fraction(tmp_path: Path) -> None:
    """Nothing attainable means no share of it exists - not a division by zero."""
    document = make_doc(ceiling={"ndcg@10": 0.0, "recall@10": 0.0, "precision@10": 0.0})
    doc = load_run(write_doc(tmp_path, "run.json", document))
    assert doc.ceiling_fraction("dense", "ndcg@10") is None


def test_missing_config_or_metric_is_none_not_an_error(tmp_path: Path) -> None:
    """A file computing a shallower set of cutoffs is still worth looking at; a
    blank cell says so, a KeyError mid-render does not."""
    doc = load_run(write_doc(tmp_path, "run.json", make_doc()))
    assert doc.metric("splade", "ndcg@10") is None
    assert doc.metric("dense", "recall@100") is None
    assert doc.config("splade") is None


def test_convention_counters_surface_only_when_non_zero(tmp_path: Path) -> None:
    configs = [
        {
            "name": "dense",
            "metrics": {"ndcg@10": 0.4, "recall@10": 0.4, "precision@10": 0.1},
            "num_queries": 10,
            "queries_without_relevant": 2,
            "queries_missing_from_run": 0,
            "rankings_ignored": 0,
            "queries_below_depth": 3,
        }
    ]
    doc = load_run(write_doc(tmp_path, "run.json", make_doc(configs=configs)))
    notes = table_rows(doc)[0].notes
    assert any("2 judged-but-unsatisfiable" in n for n in notes)
    assert any("3 queries shallower" in n for n in notes)
    assert not any("rankings with no qrels" in n for n in notes)


def test_clamped_metrics_are_exposed(tmp_path: Path) -> None:
    doc = load_run(write_doc(tmp_path, "run.json", make_doc(clamped={"recall@100": 10})))
    assert doc.clamped_metrics == {"recall@100": 10}


# --- discovery ---


def test_discovery_is_newest_first_and_reports_what_it_could_not_read(tmp_path: Path) -> None:
    write_doc(
        tmp_path, "20261128T000000Z_a_e7689a1b.json", make_doc(stamp="2026-11-28T00:00:00+00:00")
    )
    write_doc(
        tmp_path, "20261130T000000Z_b_e7689a1b.json", make_doc(stamp="2026-11-30T00:00:00+00:00")
    )
    write_doc(
        tmp_path, "20261129T000000Z_c_e7689a1b.json", make_doc(stamp="2026-11-29T00:00:00+00:00")
    )
    (tmp_path / "20261130T120000Z_d_e7689a1b.json").write_text("{nope", encoding="utf-8")
    # The per-query sibling must never be mistaken for a run file.
    (tmp_path / "20261130T000000Z_b_e7689a1b_per_query.jsonl").write_text("{}\n", encoding="utf-8")

    found = discover_runs(tmp_path)
    assert [d.json_path.name[:16] for d in found.runs] == [
        "20261130T000000Z",
        "20261129T000000Z",
        "20261128T000000Z",
    ]
    assert len(found.skipped) == 1
    assert found.skipped[0][0].name.startswith("20261130T120000Z")


def test_discovery_falls_back_to_the_filename_stamp(tmp_path: Path) -> None:
    """The stamp leads the filename precisely so ordering survives a file whose
    own timestamp is unusable."""
    write_doc(tmp_path, "20261101T000000Z_old_e7689a1b.json", make_doc(stamp="not-a-date"))
    write_doc(tmp_path, "20261130T000000Z_new_e7689a1b.json", make_doc(stamp="also-not-a-date"))
    runs = discover_runs(tmp_path).runs
    assert [r.json_path.name.split("_")[1] for r in runs] == ["new", "old"]


def test_discovery_of_a_missing_directory_is_empty_not_an_error(tmp_path: Path) -> None:
    found = discover_runs(tmp_path / "does-not-exist")
    assert found.runs == ()
    assert found.skipped == ()


def test_run_label_names_what_makes_two_files_incomparable(tmp_path: Path) -> None:
    doc = load_run(write_doc(tmp_path, "run.json", make_doc(doc_k=10, num_queries=200)))
    assert "test" in doc.label
    assert "200q" in doc.label
    assert "k=10" in doc.label
    assert "e7689a1b" in doc.label


# --- per-query JSONL ---


def _jsonl(tmp_path: Path, lines: list[str]) -> Path:
    path = tmp_path / "run_per_query.jsonl"
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _row(config: str, query_id: str, score: float) -> str:
    return (
        json.dumps(
            {
                "config": config,
                "split": "test",
                "query_id": query_id,
                "ndcg@10": score,
                "relevant_retrieved": ["1"] if score else [],
                "relevant_missed": [] if score else ["2"],
                "num_relevant": 1,
            }
        )
        + "\n"
    )


def test_per_query_filters_by_config_while_parsing(tmp_path: Path) -> None:
    path = _jsonl(tmp_path, [_row("dense", "1", 0.5), _row("bm25", "1", 0.1)])
    load = load_per_query(path, configs=["dense"])
    assert [r["config"] for r in load.rows] == ["dense"]
    assert not load.bad_lines
    assert not load.truncated_tail


def test_per_query_without_a_filter_loads_everything(tmp_path: Path) -> None:
    path = _jsonl(tmp_path, [_row("dense", "1", 0.5), _row("bm25", "1", 0.1)])
    assert len(load_per_query(path).rows) == 2


def test_a_truncated_last_line_is_a_crash_tail_not_corruption(tmp_path: Path) -> None:
    """The writer appends during the run so a crash leaves usable data. The cost
    is a half-written final line, which is expected."""
    path = _jsonl(tmp_path, [_row("dense", "1", 0.5), '{"config":"dense","query_id":"2"'])
    load = load_per_query(path)
    assert load.truncated_tail
    assert load.bad_lines == ()
    assert len(load.rows) == 1


def test_a_malformed_line_before_the_end_is_corruption(tmp_path: Path) -> None:
    path = _jsonl(tmp_path, [_row("dense", "1", 0.5), "{broken\n", _row("dense", "3", 0.2)])
    load = load_per_query(path)
    assert load.bad_lines == (2,)
    assert not load.truncated_tail
    assert len(load.rows) == 2


def test_blank_lines_are_not_errors(tmp_path: Path) -> None:
    path = _jsonl(tmp_path, [_row("dense", "1", 0.5), "\n", _row("dense", "2", 0.2)])
    load = load_per_query(path)
    assert load.bad_lines == ()
    assert len(load.rows) == 2


def test_missing_per_query_file_is_flagged_not_raised(tmp_path: Path) -> None:
    load = load_per_query(tmp_path / "absent_per_query.jsonl")
    assert load.missing
    assert load.rows == ()


def test_worst_queries_is_ascending_stable_and_limited(tmp_path: Path) -> None:
    rows = [
        {"query_id": "c", "ndcg@10": 0.0},
        {"query_id": "a", "ndcg@10": 0.0},
        {"query_id": "b", "ndcg@10": 0.9},
    ]
    worst = worst_queries(rows, "ndcg@10", limit=2)
    # Ties break on query_id, so the list does not reshuffle between reloads.
    assert [r["query_id"] for r in worst] == ["a", "c"]


def test_worst_queries_treats_a_missing_metric_as_zero(tmp_path: Path) -> None:
    rows: list[dict[str, Any]] = [{"query_id": "a", "ndcg@10": 0.5}, {"query_id": "b"}]
    assert [r["query_id"] for r in worst_queries(rows, "ndcg@10")] == ["b", "a"]


# --- run vs run ---


def test_comparability_warns_on_measurement_differences(tmp_path: Path) -> None:
    """config_hash covers what was INGESTED; doc_k and the split decide what was
    MEASURED. A delta across either is not a result."""
    left = load_run(write_doc(tmp_path, "a.json", make_doc(split="test", doc_k=100)))
    right = load_run(write_doc(tmp_path, "b.json", make_doc(split="dev", doc_k=10)))
    warnings = comparability_warnings(left, right)
    assert any(w.startswith("split:") for w in warnings)
    assert any(w.startswith("doc_k:") for w in warnings)


def test_identical_runs_are_comparable(tmp_path: Path) -> None:
    left = load_run(write_doc(tmp_path, "a.json", make_doc()))
    right = load_run(write_doc(tmp_path, "b.json", make_doc()))
    assert comparability_warnings(left, right) == []


def test_comparability_warns_about_clamped_columns(tmp_path: Path) -> None:
    left = load_run(write_doc(tmp_path, "a.json", make_doc()))
    right = load_run(write_doc(tmp_path, "b.json", make_doc(clamped={"recall@100": 10})))
    assert any("clamped" in w for w in comparability_warnings(left, right))


def test_compare_runs_keeps_one_sided_configs_and_metrics(tmp_path: Path) -> None:
    only_dense = [
        {
            "name": "dense",
            "metrics": {"ndcg@10": 0.40, "recall@10": 0.40, "precision@10": 0.10},
            "num_queries": 648,
        }
    ]
    left = load_run(write_doc(tmp_path, "a.json", make_doc()))
    right = load_run(write_doc(tmp_path, "b.json", make_doc(configs=only_dense)))
    deltas = {(d.config, d.metric): d for d in compare_runs(left, right)}

    dense = deltas[("dense", "ndcg@10")]
    assert dense.delta == pytest.approx(0.40 - 0.4087)
    # bm25 exists only on the left: shown as absent, not intersected away.
    bm25 = deltas[("bm25", "ndcg@10")]
    assert bm25.left == pytest.approx(0.2393)
    assert bm25.right is None
    assert bm25.delta is None


# --- the real directory ---


def test_real_result_files_still_parse() -> None:
    """The writer and the reader disagreeing is the failure this catches. Skips
    on a fresh clone rather than failing."""
    results_dir = Settings().results_dir
    found = discover_runs(results_dir)
    if not found.runs and not found.skipped:
        pytest.skip(f"no result files in {results_dir}")
    assert found.skipped == (), f"unreadable result files: {found.skipped}"
    for doc in found.runs:
        assert doc.metrics, f"{doc.json_path.name} declares no metric columns"
        assert doc.primary_metric in doc.metrics
        rows = table_rows(doc)
        assert rows, f"{doc.json_path.name} produced an empty table"
        for row in rows:
            assert set(row.values) == set(doc.metrics)
