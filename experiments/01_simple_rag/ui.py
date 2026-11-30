"""Streamlit viewer over `data/results/`. Read-only, and offline by construction.

    uv run --extra ui streamlit run experiments/01_simple_rag/ui.py

Run it from the PROJECT ROOT. Two things depend on the working directory: the
flat sibling imports below, and `.streamlit/config.toml`, which is what keeps
the page on loopback - Streamlit's own default binds 0.0.0.0 and prints a public
External URL.

Reads result files and nothing else: no Qdrant connection, no encoder, no
`store.check()`. That is the whole design. A viewer that could search the live
collection would have to load bge-m3 (~6s, 2.3GB) before showing a single
number, and would be able to touch the 51-minute ingest; `run.py query` already
owns interactive search. The cost of the split is that this page can never tell
you a collection has gone stale - only which collection a result file claims.

All interpretation lives in `results.py`, which imports nothing from this
experiment. This file is layout: it decides what is on screen, not what a number
means. Two display rules it does enforce, because getting them wrong here would
undo the work the sweep did to avoid them:

- THE CEILING ROW IS ALWAYS IN THE TABLE. recall@1 caps at 0.58 and precision@10
  at 0.26 on FiQA test (GOTCHAS.md, metrics.py item 4), so a column read against
  1.0 sends you tuning a retriever that is already exact.
- `clamped_metrics` IS A BANNER, NOT A FOOTNOTE. A `--k 10` sweep's "recall@100"
  column is recall@10 under the wrong name, and the file is the only place that
  says so.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from config import Settings
from results import (
    CEILING_LABEL,
    DeltaRow,
    Discovery,
    JsonlLoad,
    RunDoc,
    comparability_warnings,
    compare_runs,
    discover_runs,
    load_per_query,
    table_rows,
    worst_queries,
)

# Per-query rows shown at once. The full file is 648 queries x 4 configs; the
# point of the view is the tail, not the whole split.
_WORST_DEFAULT = 25
_WORST_MAX = 200

_SNIPPET_IDS = 10


# --- loading ---
#
# Keyed on (path, mtime) rather than path alone. Not for speed - parsing the
# whole 3.3MB per-query file takes 0.03s - but because Streamlit re-executes this
# script on every widget interaction and caches by argument. Without the mtime, a
# sweep finishing while the page is open would keep serving the version cached at
# first load, with nothing on screen to say so.


def _dir_signature(results_dir: Path) -> tuple[tuple[str, float], ...]:
    if not results_dir.is_dir():
        return ()
    return tuple(sorted((p.name, p.stat().st_mtime) for p in results_dir.glob("*.json")))


@st.cache_data(show_spinner=False)
def _load_discovery(results_dir: Path, _signature: tuple[tuple[str, float], ...]) -> Discovery:
    return discover_runs(results_dir)


@st.cache_data(show_spinner=False)
def _load_per_query(path: Path, _mtime: float, config: str) -> JsonlLoad:
    return load_per_query(path, configs=[config])


# --- rendering ---


def _metric_columns(metrics: tuple[str, ...], fmt: str) -> dict[str, Any]:
    return {m: st.column_config.NumberColumn(m, format=fmt) for m in metrics}


def _comparison_tab(doc: RunDoc) -> None:
    rows = table_rows(doc)
    as_fraction = st.toggle(
        "show as share of attainable",
        value=False,
        help=(
            "Each cell divided by the perfect-retrieval row. The honest way to read "
            "recall@k and precision@k, which are bounded well below 1.0 by how many "
            "relevant documents the queries actually have."
        ),
        disabled=doc.ceiling is None,
    )

    table: list[dict[str, Any]] = []
    for row in rows:
        cells: dict[str, Any] = {"config": row.name}
        for metric in doc.metrics:
            if as_fraction and not row.is_ceiling:
                cells[metric] = doc.ceiling_fraction(row.name, metric)
            elif as_fraction:
                cells[metric] = 1.0
            else:
                cells[metric] = row.values.get(metric)
        table.append(cells)

    fmt = "%.1f%%" if as_fraction else "%.4f"
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "config": st.column_config.TextColumn("config", pinned=True),
            **_metric_columns(doc.metrics, fmt),
        },
    )
    if doc.ceiling is not None:
        st.caption(
            f"`{CEILING_LABEL}` is what flawless retrieval scores on these very queries. "
            f"Sorted by **{doc.primary_metric}**."
        )
    else:
        st.caption(
            "This file carries no ceiling row, so raw recall@k and precision@k here have "
            "no upper bound to be read against."
        )

    notes = [(row.name, row.notes) for row in rows if row.notes]
    if notes:
        with st.expander("evaluation conventions that applied", expanded=False):
            for name, items in notes:
                st.markdown(f"**{name}** — " + "; ".join(items))

    timings = [
        {"config": row.name, **dict(row.timing)}
        for row in rows
        if row.timing and not row.is_ceiling
    ]
    if timings:
        with st.expander("timing and encoder cache", expanded=False):
            st.dataframe(timings, hide_index=True, width="stretch")
            st.caption(
                "`dense_encodings` is real encoder calls, i.e. cache misses. The first "
                "config pays every query; the rest should be 0."
            )


def _metadata_tab(doc: RunDoc) -> None:
    run = doc.run
    left, right = st.columns(2)
    with left:
        st.metric("queries", run.get("num_queries", "?"))
        st.metric("retrieval depth (doc_k)", run.get("doc_k", "?"))
        st.metric("collection points", run.get("collection_points", "?"))
    with right:
        st.metric("split", str(run.get("split", "?")))
        st.metric("pooling", str(run.get("pooling", "?")))
        st.metric("ingest status", str(run.get("ingest_status", "?")))

    st.markdown("**collection**")
    st.code(str(run.get("collection_name", "?")), language=None)
    st.caption(
        "`config_hash` covers what was INGESTED. `doc_k`, `over_retrieval` and `pooling` "
        "decide what was MEASURED — two files sharing a hash but differing in those are "
        "not comparable rows."
    )
    st.json(dict(run), expanded=False)
    st.caption(f"source: `{doc.json_path}`")


def _failure_tab(doc: RunDoc) -> None:
    if not doc.config_names:
        st.info("no configs in this run")
        return
    config = st.selectbox("config", doc.config_names, key="failure_config")
    metric = st.selectbox(
        "rank queries by",
        doc.metrics,
        index=doc.metrics.index(doc.primary_metric) if doc.primary_metric in doc.metrics else 0,
        key="failure_metric",
    )
    limit = st.slider("how many", min_value=5, max_value=_WORST_MAX, value=_WORST_DEFAULT, step=5)

    path = doc.jsonl_path
    if not path.is_file():
        st.warning(f"no per-query file next to this run: `{path.name}` is missing.")
        return
    load = _load_per_query(path, path.stat().st_mtime, config)

    if load.truncated_tail:
        st.warning(
            "The last line of the per-query file is incomplete — the sweep that wrote it "
            "probably crashed mid-config. Everything before it is intact (the writer "
            "flushes a whole config at a time), but this run's table may be missing a config."
        )
    if load.bad_lines:
        st.error(
            f"{len(load.bad_lines)} malformed line(s) before the end of the file "
            f"(lines {list(load.bad_lines[:10])}). That is corruption, not a crash tail."
        )
    if not load.rows:
        st.info(f"no per-query records for config `{config}`")
        return

    zero = sum(1 for r in load.rows if not r.get("relevant_retrieved"))
    missed = sum(len(r.get("relevant_missed") or ()) for r in load.rows)
    cols = st.columns(3)
    cols[0].metric("queries", len(load.rows))
    cols[1].metric("nothing relevant found", zero)
    cols[2].metric("relevant docs missed", missed)

    rows = worst_queries(load.rows, metric, limit)
    st.dataframe(
        [
            {
                "query_id": r.get("query_id"),
                metric: r.get(metric),
                "num_relevant": r.get("num_relevant"),
                "found": len(r.get("relevant_retrieved") or ()),
                "first_relevant_rank": r.get("first_relevant_rank"),
                "relevant_ranks": ", ".join(str(x) for x in (r.get("relevant_ranks") or ())),
                "missed": ", ".join(str(x) for x in (r.get("relevant_missed") or ())),
                "depth": r.get("depth"),
            }
            for r in rows
        ],
        hide_index=True,
        width="stretch",
        column_config={metric: st.column_config.NumberColumn(metric, format="%.4f")},
    )
    st.caption(
        "`first_relevant_rank` is 1-based and empty when nothing relevant was retrieved. "
        "A query whose only relevant document is one of FiQA's 38 empty documents can "
        "never be satisfied — that is a corpus ceiling, not a retrieval bug."
    )

    ids = [str(r.get("query_id")) for r in rows]
    chosen = st.selectbox("inspect one query", ids, key="failure_query")
    record = next((r for r in rows if str(r.get("query_id")) == chosen), None)
    if record is not None:
        retrieved = [str(x) for x in (record.get("retrieved") or ())]
        st.markdown(
            f"top {min(_SNIPPET_IDS, len(retrieved))} of {len(retrieved)} retrieved doc ids"
        )
        st.code(", ".join(retrieved[:_SNIPPET_IDS]), language=None)
        st.json(dict(record), expanded=False)


def _diff_tab(left: RunDoc, right: RunDoc) -> None:
    warnings = comparability_warnings(left, right)
    if warnings:
        st.warning(
            "These runs differ in ways that make a per-row delta something other than a "
            "result:\n\n" + "\n".join(f"- {w}" for w in warnings)
        )
    else:
        st.success("Same dataset, split, ingest config, depth and pooling — directly comparable.")

    deltas: list[DeltaRow] = compare_runs(left, right)
    metric = st.selectbox(
        "metric", list(dict.fromkeys(d.metric for d in deltas)), key="diff_metric"
    )
    st.dataframe(
        [
            {
                "config": d.config,
                "baseline": d.left,
                "selected": d.right,
                "delta": d.delta,
            }
            for d in deltas
            if d.metric == metric
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "baseline": st.column_config.NumberColumn("baseline", format="%.4f"),
            "selected": st.column_config.NumberColumn("selected", format="%.4f"),
            "delta": st.column_config.NumberColumn("delta", format="%+.4f"),
        },
    )
    st.caption(
        f"baseline `{left.json_path.name}` → selected `{right.json_path.name}`. "
        "A blank cell means that run does not carry the config or the metric."
    )


# --- page ---


def main() -> None:
    st.set_page_config(page_title="01 simple RAG — results", layout="wide")
    settings = Settings()

    with st.sidebar:
        st.markdown("### results")
        results_dir = Path(st.text_input("directory", value=str(settings.results_dir))).expanduser()
        discovery = _load_discovery(results_dir, _dir_signature(results_dir))
        if st.button("reload", width="stretch"):
            st.cache_data.clear()
            st.rerun()

    if discovery.skipped:
        st.error(
            f"{len(discovery.skipped)} result file(s) could not be read:\n\n"
            + "\n".join(f"- `{p.name}` — {why}" for p, why in discovery.skipped)
        )
    if not discovery.runs:
        st.info(
            f"No readable result files in `{results_dir}`.\n\n"
            "Produce some with:\n\n"
            "```\nuv run python experiments/01_simple_rag/run.py sweep --split test --k 100\n```"
        )
        return

    labels = {doc.label: doc for doc in discovery.runs}
    with st.sidebar:
        selected = st.selectbox("run", list(labels), index=0)
        baseline_label = st.selectbox(
            "compare against",
            ["— none —", *[label for label in labels if label != selected]],
            index=0,
            help="Adds a diff tab. Only meaningful across runs that measured the same thing.",
        )

    doc = labels[selected]
    baseline = labels.get(baseline_label)

    st.title("experiment 01 — simple RAG over BEIR FiQA")
    st.caption(
        f"{doc.run.get('dataset', '?')} · {doc.run.get('split', '?')} split · "
        f"{doc.run.get('num_queries', '?')} queries · depth {doc.run.get('doc_k', '?')} · "
        f"{doc.run.get('dense_model', '?')} · hash `{doc.run.get('config_hash', '?')}`"
    )

    if doc.clamped_metrics:
        deepest = max(doc.clamped_metrics)
        st.warning(
            "**Clamped metrics.** This sweep retrieved "
            f"{doc.run.get('doc_k', '?')} documents per query, so "
            + ", ".join(
                f"`{name}` is really @{k}" for name, k in sorted(doc.clamped_metrics.items())
            )
            + f". Those columns measure the depth actually retrieved, not their own name — "
            f"re-run with a deeper `--k` to report {deepest} honestly."
        )
    if doc.run.get("ingest_status") not in (None, "complete"):
        st.error(
            f"The collection behind this run reported status "
            f"`{doc.run.get('ingest_status')}`, not `complete`. Every metric below is "
            f"depressed by the missing chunks and nothing in the table says so."
        )

    tab_names = ["comparison", "run metadata", "failure analysis"]
    if baseline is not None:
        tab_names.append("diff")
    tabs = st.tabs(tab_names)
    with tabs[0]:
        _comparison_tab(doc)
    with tabs[1]:
        _metadata_tab(doc)
    with tabs[2]:
        _failure_tab(doc)
    if baseline is not None:
        with tabs[3]:
            _diff_tab(baseline, doc)


main()
