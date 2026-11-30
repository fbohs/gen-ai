"""The Streamlit viewer, driven through `AppTest` - no browser, no screenshots.

Run with: uv run --extra ui pytest tests/test_ui.py -v

Skipped entirely without the `ui` extra, so a plain `uv run pytest` in an ingest
environment is unaffected.

`results.py` is tested directly in tests/test_results.py; this file only asserts
the things that can ONLY break in the page: that it renders at all, and that the
two display rules the sweep went to trouble for survive the layout -

  - the `perfect retrieval` row is in the table, last, every time
  - `clamped_metrics` is a visible banner, not a footnote

Each test points the app at a tmp directory via GENAI_DATA_DIR rather than the
real data/results, so a test run neither depends on nor is slowed by whatever
sweeps happen to be on disk. The one exception is the last test, which is the
point of having a viewer at all.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

# Both files live in tests/, which pytest puts on sys.path (no package here).
from test_results import make_doc, write_doc

pytest.importorskip("streamlit", reason="needs the `ui` extra: uv sync --extra ui")

from streamlit.testing.v1 import AppTest as _AppTest

UI = Path(__file__).resolve().parents[1] / "experiments" / "01_simple_rag" / "ui.py"


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The page, pointed at an empty tmp data dir. Tests fill it before `.run()`."""
    monkeypatch.setenv("GENAI_DATA_DIR", str(tmp_path))
    (tmp_path / "results").mkdir()
    return _AppTest.from_file(str(UI), default_timeout=60)


def results_dir(tmp_path: Path) -> Path:
    return tmp_path / "results"


def run(app: Any) -> Any:
    at = app.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


# --- it renders ---


def test_empty_directory_explains_how_to_make_results(app: Any) -> None:
    at = run(app)
    assert at.info
    assert "run.py sweep" in at.info[0].value


def test_renders_a_run(app: Any, tmp_path: Path) -> None:
    write_doc(results_dir(tmp_path), "20261130T000000Z_a_e7689a1b.json", make_doc())
    at = run(app)
    assert at.title[0].value.startswith("experiment 01")
    assert len(at.tabs) == 3  # comparison, metadata, failure analysis; no diff
    assert str(at.sidebar.selectbox[0].value).endswith("e7689a1b")


def test_an_unreadable_file_is_reported_not_hidden(app: Any, tmp_path: Path) -> None:
    write_doc(results_dir(tmp_path), "20261130T000000Z_ok_e7689a1b.json", make_doc())
    (results_dir(tmp_path) / "20261130T010000Z_future_e7689a1b.json").write_text(
        '{"run": {"schema_version": 999}, "configs": []}', encoding="utf-8"
    )
    at = run(app)
    assert at.error
    assert "could not be read" in at.error[0].value
    # The readable run still renders.
    assert at.title


# --- the ceiling row ---


def test_the_ceiling_row_is_in_the_table_and_last(app: Any, tmp_path: Path) -> None:
    """FiQA precision@10 cannot exceed 0.26. A table without this row invites
    tuning a retriever that is already exact."""
    write_doc(results_dir(tmp_path), "20261130T000000Z_a_e7689a1b.json", make_doc())
    at = run(app)
    table = at.dataframe[0].value
    assert list(table["config"]) == ["dense", "bm25", "perfect retrieval"]
    assert table["precision@10"].iloc[-1] == pytest.approx(0.2605)


def test_share_of_attainable_toggle_rescales_against_the_ceiling(app: Any, tmp_path: Path) -> None:
    write_doc(results_dir(tmp_path), "20261130T000000Z_a_e7689a1b.json", make_doc())
    at = run(app)
    at.toggle[0].set_value(True).run()
    assert not at.exception
    table = at.dataframe[0].value
    dense = table[table["config"] == "dense"]["precision@10"].iloc[0]
    assert dense == pytest.approx(0.1119 / 0.2605)


def test_a_run_without_a_ceiling_says_so(app: Any, tmp_path: Path) -> None:
    document = make_doc()
    document["ceiling"] = None
    write_doc(results_dir(tmp_path), "20261130T000000Z_a_e7689a1b.json", document)
    at = run(app)
    assert list(at.dataframe[0].value["config"]) == ["dense", "bm25"]
    assert at.toggle[0].disabled


# --- the warnings that must not be footnotes ---


def test_clamped_metrics_are_a_banner(app: Any, tmp_path: Path) -> None:
    """A `--k 10` sweep's recall@100 column is recall@10 under the wrong name,
    and the result file is the only place that records it."""
    document = make_doc(doc_k=10, clamped={"recall@100": 10})
    write_doc(results_dir(tmp_path), "20261130T000000Z_a_e7689a1b.json", document)
    at = run(app)
    banner = "\n".join(w.value for w in at.warning)
    assert "Clamped metrics" in banner
    assert "recall@100" in banner


def test_an_incomplete_ingest_is_an_error(app: Any, tmp_path: Path) -> None:
    document = make_doc()
    document["run"]["ingest_status"] = "in_progress"
    write_doc(results_dir(tmp_path), "20261130T000000Z_a_e7689a1b.json", document)
    at = run(app)
    assert any("not `complete`" in e.value for e in at.error)


def test_a_missing_per_query_file_is_flagged(app: Any, tmp_path: Path) -> None:
    write_doc(results_dir(tmp_path), "20261130T000000Z_a_e7689a1b.json", make_doc())
    at = run(app)
    assert any("no per-query file" in w.value for w in at.warning)


# --- the diff tab ---


def test_picking_a_baseline_adds_a_diff_tab(app: Any, tmp_path: Path) -> None:
    out = results_dir(tmp_path)
    write_doc(
        out, "20261130T000000Z_new_e7689a1b.json", make_doc(stamp="2026-11-30T00:00:00+00:00")
    )
    write_doc(
        out, "20261129T000000Z_old_e7689a1b.json", make_doc(stamp="2026-11-29T00:00:00+00:00")
    )
    at = run(app)
    assert len(at.tabs) == 3

    at.sidebar.selectbox[1].set_value(at.sidebar.selectbox[1].options[1]).run()
    assert not at.exception
    assert len(at.tabs) == 4
    # Same dataset, split, hash, depth and pooling - directly comparable.
    assert at.success


def test_a_diff_across_splits_is_warned_about(app: Any, tmp_path: Path) -> None:
    """config_hash covers what was INGESTED; the split decides what was MEASURED."""
    out = results_dir(tmp_path)
    write_doc(
        out,
        "20261130T000000Z_test_e7689a1b.json",
        make_doc(stamp="2026-11-30T00:00:00+00:00", split="test"),
    )
    write_doc(
        out,
        "20261129T000000Z_dev_e7689a1b.json",
        make_doc(stamp="2026-11-29T00:00:00+00:00", split="dev", num_queries=500),
    )
    at = run(app)
    at.sidebar.selectbox[1].set_value(at.sidebar.selectbox[1].options[1]).run()
    assert not at.exception
    assert any("split:" in w.value for w in at.warning)


# --- against the real directory ---


def test_renders_the_real_results_directory() -> None:
    """No GENAI_DATA_DIR override: whatever is actually in data/results must
    render. Skips when the directory is empty."""
    from config import Settings

    if not list(Settings().results_dir.glob("*.json")):
        pytest.skip("no result files in data/results")
    at = _AppTest.from_file(str(UI), default_timeout=120).run()
    assert not at.exception, [str(e) for e in at.exception]
    table = at.dataframe[0].value
    assert "config" in table.columns
    assert table["config"].iloc[-1] == "perfect retrieval"
