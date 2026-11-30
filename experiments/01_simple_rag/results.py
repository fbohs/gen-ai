"""Read and interpret `data/results/*.json` - the sweep's output, without the sweep.

Deliberately imports nothing from this experiment. `sweep` pulls in `search` ->
`embedding` -> sentence-transformers -> torch: measured at 0.90s to import
against 0.03s for this module, and more to the point, it makes reading a JSON
file depend on the ML stack being loadable at all. The price is that
`SUPPORTED_SCHEMA_VERSIONS` restates `sweep.RESULT_SCHEMA_VERSION` instead of
importing it; `tests/test_results.py` asserts the two agree, so the copy cannot
drift silently.

Three things here are correctness decisions rather than conveniences:

- AN UNKNOWN `schema_version` IS AN ERROR, not a best-effort render. The whole
  point of the version field is that a reader has one thing to branch on
  (sweep.py:71); a viewer that shrugs and renders a v2 file under v1 assumptions
  produces a plausible table with the columns silently meaning something else.

- THE CEILING IS A FIRST-CLASS ROW, not an optional extra. FiQA test queries
  average 2.63 relevant documents, so precision@10 is bounded at 0.26 and
  recall@1 at 0.58 (GOTCHAS.md, metrics.py item 4). `ceiling_fraction` exists so
  a raw column can be read against what was actually attainable.

- A TRUNCATED FINAL LINE IN THE JSONL IS NORMAL. It is appended during the run
  precisely so a crash leaves usable data (sweep.py:486), so the last line of a
  crashed sweep is half-written. That one is tolerated; a bad line anywhere
  EARLIER is corruption and gets reported rather than hidden.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Final

logger = logging.getLogger(__name__)

# Must match sweep.RESULT_SCHEMA_VERSION. Not imported - see the module
# docstring. Add a version here only once this module can actually read it.
SUPPORTED_SCHEMA_VERSIONS: Final = frozenset({1})

# Same stamp sweep.result_files writes, used only as a sort fallback when a
# file's own `run.timestamp` is unparseable.
_STAMP_FMT: Final = "%Y%m%dT%H%M%SZ"

_PER_QUERY_SUFFIX: Final = "_per_query.jsonl"

CEILING_LABEL: Final = "perfect retrieval"

# Run-block keys that must agree before two runs can be diffed row by row. Every
# one of them changes WHAT WAS MEASURED rather than how well, so a delta across a
# difference in any of them is not a result (sweep.run_metadata docstring).
COMPARABILITY_KEYS: Final = (
    "dataset",
    "split",
    "config_hash",
    "doc_k",
    "pooling",
    "num_queries",
)


class ResultSchemaError(RuntimeError):
    """A result file cannot be read as written: unparseable, missing a required
    top-level block, or carrying a `schema_version` this module does not know."""


# --- one run file ---


@dataclass(frozen=True, slots=True)
class RunDoc:
    """One `{run, configs, ceiling}` document, plus where it came from."""

    json_path: Path
    run: Mapping[str, Any]
    configs: tuple[Mapping[str, Any], ...]
    # `ceiling.metrics`, flattened. None when the sweep ran without qrels-derived
    # ceiling - possible per sweep.write_results, so never assumed present.
    ceiling: Mapping[str, float] | None

    @property
    def jsonl_path(self) -> Path:
        """The sibling per-query file. Derived, not stored: `result_files` writes
        the pair with one stem, and a results directory can be copied around."""
        return self.json_path.with_name(self.json_path.stem + _PER_QUERY_SUFFIX)

    @property
    def metrics(self) -> tuple[str, ...]:
        """Column order, taken from the run block rather than from a config's
        dict, so the file dictates its own columns."""
        return tuple(self.run.get("metrics") or ())

    @property
    def primary_metric(self) -> str:
        """The sort key. Derived in sweep, not hardcoded to ndcg@10, because the
        cutoff moves when retrieval is shallower than 10."""
        primary = self.run.get("primary_metric")
        if isinstance(primary, str):
            return primary
        return self.metrics[0] if self.metrics else ""

    @property
    def clamped_metrics(self) -> Mapping[str, int]:
        """`{"recall@100": 10}` means that column is really recall@10. Non-empty
        is a warning the UI must show, not a footnote."""
        clamped = self.run.get("clamped_metrics") or {}
        return clamped if isinstance(clamped, dict) else {}

    @property
    def timestamp(self) -> datetime | None:
        raw = self.run.get("timestamp")
        if isinstance(raw, str):
            try:
                return datetime.fromisoformat(raw)
            except ValueError:
                logger.warning("%s: unparseable run.timestamp %r", self.json_path.name, raw)
        return None

    @property
    def config_names(self) -> tuple[str, ...]:
        return tuple(str(c.get("name", "?")) for c in self.configs)

    @property
    def label(self) -> str:
        """Picker label. Carries split, query count and depth because those are
        exactly what makes two files with the same config_hash incomparable."""
        when = self.timestamp
        stamp = when.strftime("%Y-%m-%d %H:%M") if when else self.json_path.stem
        parts = [
            stamp,
            str(self.run.get("split", "?")),
            f"{self.run.get('num_queries', '?')}q",
            f"k={self.run.get('doc_k', '?')}",
            str(self.run.get("config_hash", "?")),
        ]
        return " · ".join(parts)

    def config(self, name: str) -> Mapping[str, Any] | None:
        return next((c for c in self.configs if c.get("name") == name), None)

    def metric(self, config_name: str, metric: str) -> float | None:
        """A metric value, or None if this file does not carry it. None rather
        than KeyError: a run that computed a shallower set of cutoffs is a valid
        file to look at, and a blank cell says so honestly."""
        cfg = self.config(config_name)
        if cfg is None:
            return None
        value = (cfg.get("metrics") or {}).get(metric)
        return float(value) if isinstance(value, int | float) else None

    def ceiling_fraction(self, config_name: str, metric: str) -> float | None:
        """How much of the ATTAINABLE score this config got - the only safe way
        to read recall@1 or precision@10 on FiQA. None when there is no ceiling,
        or when the ceiling is 0 (nothing to attain, so no fraction exists)."""
        if self.ceiling is None:
            return None
        best = self.ceiling.get(metric)
        got = self.metric(config_name, metric)
        if got is None or not isinstance(best, int | float) or best == 0:
            return None
        return got / float(best)


def _require_mapping(doc: Any, key: str, path: Path) -> Mapping[str, Any]:
    value = doc.get(key)
    if not isinstance(value, dict):
        raise ResultSchemaError(
            f"{path}: top-level {key!r} is {type(value).__name__}, not an object"
        )
    return value


def load_run(path: Path) -> RunDoc:
    """Parse one result JSON, refusing anything this module cannot read correctly.

    Fails loudly on an unknown schema_version for the same reason `store.check`
    fails loudly on a config mismatch: the alternative is a confident table built
    on assumptions the file no longer holds.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ResultSchemaError(f"{path}: cannot read as JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise ResultSchemaError(f"{path}: top level is {type(raw).__name__}, not an object")

    run = _require_mapping(raw, "run", path)
    version = run.get("schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ResultSchemaError(
            f"{path}: run.schema_version={version!r} is not supported "
            f"(this viewer reads {sorted(SUPPORTED_SCHEMA_VERSIONS)}). The result layout "
            f"changed; update results.py to read it rather than reading it anyway."
        )

    configs = raw.get("configs")
    if not isinstance(configs, list) or not configs:
        raise ResultSchemaError(f"{path}: 'configs' must be a non-empty list")
    for entry in configs:
        if not isinstance(entry, dict) or "name" not in entry:
            raise ResultSchemaError(f"{path}: every config needs a 'name'; got {entry!r}")

    ceiling_block = raw.get("ceiling")
    ceiling: Mapping[str, float] | None = None
    if isinstance(ceiling_block, dict):
        metrics = ceiling_block.get("metrics")
        if isinstance(metrics, dict):
            ceiling = {k: float(v) for k, v in metrics.items() if isinstance(v, int | float)}

    return RunDoc(json_path=path, run=run, configs=tuple(configs), ceiling=ceiling)


@dataclass(frozen=True, slots=True)
class Discovery:
    """What a results directory holds: the runs that loaded, and the files that
    did not. Unreadable files are REPORTED rather than dropped - a viewer that
    silently hides a result file is worse than one that says it is broken."""

    runs: tuple[RunDoc, ...]
    skipped: tuple[tuple[Path, str], ...] = ()


def discover_runs(results_dir: Path) -> Discovery:
    """Every result JSON in the directory, newest first.

    Sorted by `run.timestamp` where it parses and by the filename stamp where it
    does not - the stamp leads the filename for exactly this reason.
    """
    if not results_dir.is_dir():
        return Discovery(runs=())

    candidates = sorted(p for p in results_dir.glob("*.json") if not p.name.endswith(".jsonl"))
    runs: list[RunDoc] = []
    skipped: list[tuple[Path, str]] = []
    for path in candidates:
        try:
            runs.append(load_run(path))
        except ResultSchemaError as exc:
            logger.warning("skipping %s: %s", path.name, exc)
            skipped.append((path, str(exc)))

    def sort_key(doc: RunDoc) -> tuple[float, str]:
        when = doc.timestamp
        if when is not None:
            return (-when.timestamp(), doc.json_path.name)
        # No usable in-file timestamp: fall back to the filename stamp, and sort
        # files with neither to the end rather than at an arbitrary date.
        try:
            stamp = datetime.strptime(doc.json_path.stem.split("_")[0], _STAMP_FMT)
        except ValueError:
            return (float("inf"), doc.json_path.name)
        return (-stamp.timestamp(), doc.json_path.name)

    runs.sort(key=sort_key)
    return Discovery(runs=tuple(runs), skipped=tuple(skipped))


# --- the comparison table ---


@dataclass(frozen=True, slots=True)
class TableRow:
    """One line of the comparison table. `is_ceiling` marks the attainable-score
    row so the UI can style it apart instead of letting it read as a competitor."""

    name: str
    values: Mapping[str, float | None]
    is_ceiling: bool = False
    timing: Mapping[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


def _config_notes(cfg: Mapping[str, Any]) -> tuple[str, ...]:
    """The four convention counters, surfaced only when non-zero.

    `metrics.evaluate` carries them on the result rather than logging them so
    they cannot be invisible in a result file; a viewer that drops them puts them
    back out of sight. A mean is not interpretable without knowing what it was
    taken over.
    """
    interesting = (
        ("queries_without_relevant", "judged-but-unsatisfiable queries"),
        ("queries_missing_from_run", "judged queries with no ranking"),
        ("rankings_ignored", "rankings with no qrels"),
        ("queries_below_depth", "queries shallower than the deepest cutoff"),
    )
    notes = []
    for key, text in interesting:
        count = cfg.get(key)
        if isinstance(count, int) and count > 0:
            notes.append(f"{count} {text}")
    return tuple(notes)


def table_rows(doc: RunDoc) -> list[TableRow]:
    """Configs sorted by the primary metric descending, then the ceiling row.

    Sorted here rather than trusting the file's order: `write_results` does sort
    by the same key, but the table's ordering is the table's own invariant.
    """
    metrics = doc.metrics
    key = doc.primary_metric

    def rank(cfg: Mapping[str, Any]) -> float:
        value = (cfg.get("metrics") or {}).get(key)
        return -float(value) if isinstance(value, int | float) else float("inf")

    rows = [
        TableRow(
            name=str(cfg["name"]),
            values={m: doc.metric(str(cfg["name"]), m) for m in metrics},
            timing=cfg.get("timing") or {},
            notes=_config_notes(cfg),
        )
        for cfg in sorted(doc.configs, key=rank)
    ]
    if doc.ceiling is not None:
        rows.append(
            TableRow(
                name=CEILING_LABEL,
                values={m: doc.ceiling.get(m) for m in metrics},
                is_ceiling=True,
            )
        )
    return rows


# --- per-query records ---


@dataclass(frozen=True, slots=True)
class JsonlLoad:
    """Per-query rows, plus what could not be read.

    `truncated_tail` is the expected shape of a crashed sweep and is not an
    error. `bad_lines` are malformed lines BEFORE the end, which are.
    """

    rows: tuple[Mapping[str, Any], ...]
    truncated_tail: bool = False
    bad_lines: tuple[int, ...] = ()
    missing: bool = False


def load_per_query(path: Path, *, configs: Iterable[str] | None = None) -> JsonlLoad:
    """Load the `_per_query.jsonl` sibling, tolerating a half-written last line.

    `configs` narrows to the config being looked at - a full sweep writes one
    record per (config, query), so a 4-config FiQA run is 2,592 rows each
    carrying a 100-id `retrieved` list. Not a performance measure: the whole
    3.3MB file parses in 0.03s. It keeps the caller's working set to the one
    config it is actually showing.
    """
    if not path.is_file():
        return JsonlLoad(rows=(), missing=True)

    wanted = frozenset(configs) if configs is not None else None
    rows: list[Mapping[str, Any]] = []
    bad: list[int] = []
    truncated = False

    with path.open(encoding="utf-8") as fh:
        lines = fh.readlines()
    for number, line in enumerate(lines, start=1):
        text = line.strip()
        if not text:
            continue
        try:
            record = json.loads(text)
        except json.JSONDecodeError:
            # Only the final line may be half-written: the writer flushes whole
            # configs, so a crash truncates the tail and nothing else.
            if number == len(lines):
                truncated = True
            else:
                bad.append(number)
            continue
        if not isinstance(record, dict):
            bad.append(number)
            continue
        if wanted is None or record.get("config") in wanted:
            rows.append(record)

    if truncated:
        logger.warning(
            "%s: last line is incomplete; a sweep probably crashed mid-config", path.name
        )
    if bad:
        logger.error("%s: %d malformed line(s) before the end: %s", path.name, len(bad), bad[:10])
    return JsonlLoad(rows=tuple(rows), truncated_tail=truncated, bad_lines=tuple(bad))


def worst_queries(
    rows: Sequence[Mapping[str, Any]], metric: str, limit: int = 25
) -> list[Mapping[str, Any]]:
    """The `limit` worst-scoring queries on `metric`, ascending.

    Ties broken by query_id so the list is stable across reloads - a failure
    list that reshuffles between reruns cannot be worked through.
    """

    def key(row: Mapping[str, Any]) -> tuple[float, str]:
        value = row.get(metric)
        score = float(value) if isinstance(value, int | float) else 0.0
        return (score, str(row.get("query_id", "")))

    return sorted(rows, key=key)[:limit]


# --- run vs run ---


def comparability_warnings(left: RunDoc, right: RunDoc) -> list[str]:
    """Why these two runs may not be diffable.

    `config_hash` covers what was INGESTED; `doc_k`, `pooling` and the split
    decide what was MEASURED. Two files differing in any of them are not
    comparable rows (sweep.run_metadata docstring), and a delta column that does
    not say so is an invitation to read noise as a regression.
    """
    warnings: list[str] = []
    for key in COMPARABILITY_KEYS:
        a, b = left.run.get(key), right.run.get(key)
        if a != b:
            warnings.append(f"{key}: {a!r} vs {b!r}")
    if left.metrics != right.metrics:
        warnings.append(f"metric columns differ: {left.metrics} vs {right.metrics}")
    for doc, side in ((left, "left"), (right, "right")):
        if doc.clamped_metrics:
            warnings.append(
                f"{side} has clamped metrics {dict(doc.clamped_metrics)} - those columns "
                f"measure a shallower cutoff than their name"
            )
    return warnings


@dataclass(frozen=True, slots=True)
class DeltaRow:
    """One config's change between two runs. `left`/`right` ride along so a delta
    is never shown without the numbers it came from."""

    config: str
    metric: str
    left: float | None
    right: float | None

    @property
    def delta(self) -> float | None:
        if self.left is None or self.right is None:
            return None
        return self.right - self.left


def compare_runs(left: RunDoc, right: RunDoc) -> list[DeltaRow]:
    """Per (config, metric) deltas for everything both runs carry.

    Configs and metrics present in only one run are included with a None on the
    missing side, so the view shows what is absent rather than quietly
    intersecting the two files down to whatever they happen to share.
    """
    configs = list(dict.fromkeys(left.config_names + right.config_names))
    metrics = list(dict.fromkeys(left.metrics + right.metrics))
    return [
        DeltaRow(
            config=config,
            metric=metric,
            left=left.metric(config, metric),
            right=right.metric(config, metric),
        )
        for config in configs
        for metric in metrics
    ]
