"""One entry point: ingest, sweep every search config, query interactively.

    run.py ingest [--limit N] [--with-splade]
    run.py sweep  [--split test|dev|train] [--limit N] [--with-splade] [--k 10]
    run.py query  [--config dense+bm25+rrf] [--k 5]

argparse, deliberately. The whole CLI is three subcommands over functions that
already exist, and a framework dependency would be more code than it replaces.

Every subcommand STARTS by logging the collection name and config_hash, then
runs the manifest state machine before it touches a vector. Those two lines are
the cheapest defence against the failure that costs the most time here: a config
edit silently renames the collection (`config_hash` is derived from settings),
so a run can look healthy while measuring something else entirely, or nothing
at all. `ingest` pays the full `check()`, which re-derives `expected_chunks`
from a real chunking pass; `sweep` and `query` use `check_config()`, which
asserts everything settings can prove without a 50s corpus pass.

Only the encoders a run actually needs get loaded. `query --config bm25` skips
the 2.3GB dense model, and a bm25-only sweep never loads SPLADE's 532MB of ONNX
- which matters because `MultiSparseEncoder.encode_query` encodes every loaded
model on every call, so a loaded-but-unused SPLADE would be paid per query, on
CPU, as the slowest stage in the pipeline.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from typing import Any

from config import Settings, get_settings
from dataset import SPLITS, Split, download_fiqa
from embedding import DenseEncoder, MultiSparseEncoder
from ingest import ingest, resolve_settings
from metrics import ceiling
from search import (
    InvalidConfigError,
    QueryEncoders,
    SearchConfig,
    UnavailableConfigError,
    available_configs,
    chunk_limit,
    parse_config,
    require_available,
    search,
)
from store import CollectionMismatchError, QdrantStore
from sweep import (
    MissingQueryTextError,
    StaleCollectionError,
    check_searchable,
    comparison_table,
    format_hits,
    load_split,
    metric_ks_for_depth,
    per_query_writer,
    result_files,
    run_metadata,
    run_sweep,
    write_results,
)

logger = logging.getLogger(__name__)

DEFAULT_SPLIT: Split = "test"
DEFAULT_QUERY_CONFIG = "dense+bm25+rrf"

# Exit codes. 2 is argparse's own usage error, so the refusals start at 3 to
# stay distinguishable in a shell loop.
EXIT_REFUSED = 1
EXIT_INTERRUPTED = 130


def _log_target(settings: Settings, store: QdrantStore) -> None:
    """The collection and config_hash this invocation will touch.

    Printed as well as logged, and first: `config_hash` is derived from
    settings, so an edited setting renames the collection rather than
    invalidating it - and the resulting "MISSING collection" or
    "mismatch" error is only obvious once you can see which name was asked for.
    """
    print(f"collection : {store.collection_name}")
    print(f"config_hash: {settings.config_hash}")
    logger.info(
        "target collection %r (config_hash=%s, dense=%s, sparse=%s)",
        store.collection_name,
        settings.config_hash,
        settings.dense_model,
        ", ".join(sorted(settings.sparse_models)),
    )


def _load_encoders(
    settings: Settings, configs: Sequence[SearchConfig]
) -> tuple[QueryEncoders, str]:
    """Only the encoders these configs need, plus the device the dense one ran on.

    Both halves are skipped when nothing asks for them, and neither skip is a
    micro-optimization: the dense model is 2.3GB, and SPLADE is 532MB of ONNX
    that `MultiSparseEncoder.encode_query` would then encode on EVERY query
    (it encodes all loaded models in one call) as the slowest stage in the
    pipeline.
    """
    needs_dense = any(cfg.dense for cfg in configs)
    needs_sparse = any(cfg.sparse_names for cfg in configs)
    dense = DenseEncoder(settings) if needs_dense else None
    sparse = MultiSparseEncoder(settings) if needs_sparse else None
    device = dense.device if dense is not None else settings.resolve_device()
    return QueryEncoders(dense=dense, sparse=sparse), device


# --- ingest ---


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = resolve_settings(get_settings(), args.with_splade)
    store = QdrantStore(settings, collection_name=args.collection)
    _log_target(settings, store)

    # ingest() runs the full check() itself - it is the one caller that has the
    # corpus in hand and can therefore assert expected_chunks, which is the
    # completeness target every resume depends on.
    report = ingest(
        settings,
        limit=args.limit,
        with_splade=args.with_splade,
        store=store,
    )
    print("\n=== ingest report ===")
    print(report.summary())
    return 0


# --- sweep ---


def cmd_sweep(args: argparse.Namespace) -> int:
    started = time.monotonic()
    settings = resolve_settings(get_settings(), args.with_splade)
    store = QdrantStore(settings, collection_name=args.collection)
    _log_target(settings, store)

    # Order matters. The collection check and the config availability check are
    # both cheap round trips, and both run BEFORE any model is loaded - so
    # `--with-splade` against a collection that never got splade vectors
    # refuses in a second rather than after a 532MB download.
    checked = check_searchable(store, require_complete=True)
    configs = available_configs(store, with_splade=args.with_splade)
    print(f"state      : {checked}")
    print(f"configs    : {', '.join(cfg.name for cfg in configs)}")

    ks, clamped = metric_ks_for_depth(args.k)
    paths = download_fiqa(settings.raw_dir / "fiqa")
    queries, qrels = load_split(paths, args.split, args.limit)

    load_started = time.monotonic()
    encoders, device = _load_encoders(settings, configs)
    load_s = time.monotonic() - load_started

    files = result_files(settings.results_dir, settings.experiment, settings.config_hash)
    print(f"results    : {files.json}")
    print(f"per-query  : {files.jsonl}\n")

    with per_query_writer(files.jsonl, args.split) as sink:
        results = run_sweep(
            store,
            encoders,
            configs,
            queries,
            qrels,
            doc_k=args.k,
            over_retrieval=settings.over_retrieval,
            ks=ks,
            on_config_done=sink,
        )

    # What flawless retrieval scores on these very queries. No retrieval, so it
    # costs nothing - and without it a raw recall@1 of 0.21 reads as a failure
    # when the ceiling is 0.58.
    perfect = ceiling(qrels, frozenset(), ks)

    run = run_metadata(
        settings,
        collection_name=store.collection_name,
        split=args.split,
        limit=args.limit,
        device=device,
        doc_k=args.k,
        over_retrieval=settings.over_retrieval,
        pooling="max",
        ks=ks,
        clamped_metrics=clamped,
        num_queries=len(queries),
        collection_points=checked.points,
        manifest=checked.manifest,
        durations_sec={
            "model_load": load_s,
            "search": sum(r.search_s for r in results),
            "evaluate": sum(r.eval_s for r in results),
            "total": time.monotonic() - started,
        },
    )
    write_results(files.json, run, results, ks, perfect)

    print(
        f"\n=== {args.split}: {len(queries)} queries, doc_k={args.k} "
        f"({chunk_limit(args.k, settings.over_retrieval)} chunks/query) ==="
    )
    print(comparison_table(results, ks, perfect))
    if clamped:
        print(
            "\nNOTE: "
            + ", ".join(f"{name} is really @{k}" for name, k in sorted(clamped.items()))
            + f" - retrieval depth was {args.k} document{'s' if args.k != 1 else ''}."
        )
    print(f"\n{files.json}\n{files.jsonl}")
    return 0


# --- query ---


def cmd_query(args: argparse.Namespace) -> int:
    cfg = parse_config(args.config)
    # Inferred from the config rather than taken as a flag: a splade config can
    # only be served by a collection ingested with splade, and sparse_models
    # feeds config_hash, so the collection NAME depends on this. Asking the user
    # to keep a --with-splade flag in sync with --config would be a footgun with
    # no upside.
    with_splade = "splade" in cfg.sparse_names
    settings = resolve_settings(get_settings(), with_splade)
    store = QdrantStore(settings, collection_name=args.collection)
    _log_target(settings, store)

    # require_complete=False: interactive querying is exploration, not a
    # measurement, so a partial collection is worth a warning rather than a
    # refusal. A sweep over the same collection does refuse - it would emit a
    # plausible table of depressed numbers with nothing to show for it.
    checked = check_searchable(store, require_complete=False)
    require_available(cfg, store)
    print(f"state      : {checked}")
    print(f"config     : {cfg.name}")

    encoders, _ = _load_encoders(settings, [cfg])
    limit = chunk_limit(args.k, settings.over_retrieval)
    print(
        f"\nReady. Enter a query; Ctrl-D or Ctrl-C to quit. "
        f"Returning the top {args.k} chunk(s) of {limit} retrieved."
    )

    # Models stay loaded for the life of the loop - that is the entire point of
    # an interactive mode over repeated `search` invocations.
    asked = 0
    while True:
        try:
            line = input("\nquery> ")
        except EOFError, KeyboardInterrupt:
            # EOF (Ctrl-D) and interrupt (Ctrl-C) both mean "done". The newline
            # keeps the shell prompt off the end of our own prompt line.
            print()
            break
        query = line.strip()
        if not sys.stdin.isatty():
            # Piping queries in (a scripted smoke test) means no terminal echo,
            # so the prompt and the first hit would share a line and the log
            # would not say which query produced what.
            print(query)
        if not query:
            continue
        if query in {":q", ":quit", "exit", "quit"}:
            break
        started = time.monotonic()
        try:
            hits = search(store, encoders, query, cfg, limit=limit)
        except KeyboardInterrupt:
            print("\n  cancelled")
            continue
        asked += 1
        print(format_hits(hits[: args.k], time.monotonic() - started))
    print(f"{asked} query/queries this session.")
    return 0


# --- CLI ---


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Ingest the corpus, sweep every search config, or query interactively.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  run.py ingest --limit 200\n"
            "  run.py sweep --split test --k 100\n"
            "  run.py query --config dense+bm25+rrf --k 5\n"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--collection",
            default=None,
            help="override the derived collection name. For a collection created "
            "before the current naming scheme, or a throwaway - note that a "
            "--limit ingest otherwise lands in the SAME collection a full "
            "ingest wants, and then blocks it.",
        )

    ingest_p = subparsers.add_parser(
        "ingest",
        help="chunk, embed and store the corpus. Idempotent and resumable.",
        description="Chunk, embed and store the corpus. Idempotent and resumable.",
    )
    ingest_p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="DEBUG ONLY: ingest at most N docs. Recorded in the manifest, so a "
        "limited collection can never pass as a full one.",
    )
    ingest_p.add_argument(
        "--with-splade",
        action="store_true",
        help="also write SPLADE sparse vectors. Changes config_hash, so this is a "
        "DIFFERENT collection and ~4x the wall clock (~3.3h vs ~51min on FiQA).",
    )
    add_common(ingest_p)
    ingest_p.set_defaults(func=cmd_ingest)

    sweep_p = subparsers.add_parser(
        "sweep",
        help="run EVERY search config over a split and print a comparison table.",
        description="Run every search config over a split in one invocation.",
    )
    sweep_p.add_argument("--split", choices=SPLITS, default=DEFAULT_SPLIT)
    sweep_p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="evaluate only the first N queries of the split, by query id. Both "
        "the queries and the qrels are truncated together.",
    )
    sweep_p.add_argument(
        "--with-splade",
        action="store_true",
        help="include the splade configs (7 instead of 4). Needs a collection "
        "ingested with --with-splade; refuses otherwise.",
    )
    sweep_p.add_argument(
        "--k",
        type=int,
        default=10,
        help="DOCUMENT retrieval depth (default 10). Metric cutoffs deeper than "
        "this are clamped to it rather than reported as if the retriever had "
        "been given the slots - use --k 100 for recall@100.",
    )
    add_common(sweep_p)
    sweep_p.set_defaults(func=cmd_sweep)

    query_p = subparsers.add_parser(
        "query",
        help="interactive search against one config.",
        description="Interactive search. Models are loaded once, not per query.",
    )
    query_p.add_argument(
        "--config",
        default=DEFAULT_QUERY_CONFIG,
        help=f"search config to use (default {DEFAULT_QUERY_CONFIG}). A splade "
        f"config implies the splade collection.",
    )
    query_p.add_argument("--k", type=int, default=5, help="chunks to show per query (default 5)")
    add_common(query_p)
    query_p.set_defaults(func=cmd_query)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # qdrant-client's transport logs one INFO line per request - thousands of
    # count/scroll/upsert URLs interleaved with the progress bars. Warnings
    # still get through. Belongs in the entry point: a library that
    # reconfigures another library's logger is a surprise in every other caller.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if getattr(args, "k", 1) < 1:
        parser.error(f"--k must be >= 1, got {args.k}")

    handler: Any = args.func
    try:
        return int(handler(args))
    except (
        CollectionMismatchError,
        StaleCollectionError,
        UnavailableConfigError,
        InvalidConfigError,
        MissingQueryTextError,
    ) as exc:
        # All five already name the collection, the differing fields or the
        # valid options. A traceback on top only buries the part to read.
        # stdout is flushed first: it is block-buffered when redirected, so the
        # startup lines naming the collection would otherwise land AFTER the
        # refusal that refers to them.
        sys.stdout.flush()
        print(f"\nREFUSED: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except KeyboardInterrupt:
        # An interrupted ingest keeps its committed batches and its "ingesting"
        # status, so the next run resumes; an interrupted sweep keeps whatever
        # the per-query JSONL already holds.
        sys.stdout.flush()
        print("\nInterrupted.", file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    raise SystemExit(main())
