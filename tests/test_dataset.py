"""FiQA loading, on tiny inline fixtures. No network.

Two groups carry real weight. `Doc.content` must reproduce BEIR's
`(title + sep + text).strip()` exactly or our nDCG stops being comparable to
published numbers - and that failure is invisible at runtime, so it has to be
pinned here. Qrels parsing is the other: a silently dropped or injected
judgment shifts every metric by a little, which is the hardest kind of wrong to
notice.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dataset import (
    QRELS_HEADER,
    SPLITS,
    Doc,
    FiqaPaths,
    corpus_fingerprint,
    load_all_qrels,
    load_corpus,
    load_qrels,
    load_queries,
)

# 3 docs: one titled, one empty-titled (the FiQA norm), one with a null title
# and padded text so coercion and stripping are both exercised.
DOCS: list[dict[str, str | None]] = [
    {"_id": "3", "title": "Tax Basics", "text": "Deductions reduce taxable income."},
    {"_id": "17", "title": "", "text": "Index funds beat most active managers."},
    {"_id": "42", "title": None, "text": "  Compound interest is exponential.  "},
]

QUERIES: list[dict[str, str]] = [
    {"_id": "q1", "text": "how do deductions work"},
    {"_id": "q2", "text": "are index funds better"},
]

TRAIN_TSV = "query-id\tcorpus-id\tscore\nq1\t3\t1\nq1\t17\t0\n"
TEST_TSV = "query-id\tcorpus-id\tscore\nq2\t17\t1\nq2\t42\t2\n"


def write_corpus(path: Path, rows: list[dict[str, str | None]] | None = None) -> Path:
    rows = DOCS if rows is None else rows
    table = pa.table(
        {
            "_id": pa.array([r["_id"] for r in rows], pa.string()),
            "title": pa.array([r["title"] for r in rows], pa.string()),
            "text": pa.array([r["text"] for r in rows], pa.string()),
        }
    )
    pq.write_table(table, path)
    return path


def write_queries(path: Path, rows: list[dict[str, str]] | None = None) -> Path:
    rows = QUERIES if rows is None else rows
    table = pa.table(
        {
            "_id": pa.array([r["_id"] for r in rows], pa.string()),
            "text": pa.array([r["text"] for r in rows], pa.string()),
        }
    )
    pq.write_table(table, path)
    return path


def write_tsv(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture
def corpus_path(tmp_path: Path) -> Path:
    return write_corpus(tmp_path / "corpus.parquet")


@pytest.fixture
def queries_path(tmp_path: Path) -> Path:
    return write_queries(tmp_path / "queries.parquet")


class TestDocContent:
    def test_beir_concatenation(self) -> None:
        doc = Doc("1", "Tax Basics", "Deductions reduce taxable income.")
        assert doc.content() == "Tax Basics Deductions reduce taxable income."

    def test_empty_title_leaves_no_leading_separator(self) -> None:
        # The BEIR formula inserts sep unconditionally; the trailing strip is
        # what removes it. A doc must not start with a space.
        assert Doc("1", "", "Body text.").content() == "Body text."

    def test_whitespace_only_title(self) -> None:
        assert Doc("1", "   ", "Body text.").content() == "Body text."

    def test_text_is_stripped(self) -> None:
        assert Doc("1", "", "  Body text.  ").content() == "Body text."

    def test_custom_separator(self) -> None:
        assert Doc("1", "Title", "Body").content(sep=" | ") == "Title | Body"

    def test_concat_title_false_drops_title(self) -> None:
        assert Doc("1", "Title", "Body").content(concat_title=False) == "Body"

    def test_interior_whitespace_untouched(self) -> None:
        # Only the ends are stripped - BEIR does not normalize inner whitespace,
        # and doing so would change the embedded text.
        assert Doc("1", "A  B", "C\nD").content() == "A  B C\nD"

    def test_frozen(self) -> None:
        doc = Doc("1", "Title", "Body")
        with pytest.raises(AttributeError):
            doc.title = "other"  # type: ignore[misc]


class TestLoadCorpus:
    def test_streams_all_docs_in_order(self, corpus_path: Path) -> None:
        docs = list(load_corpus(corpus_path))
        assert [d.doc_id for d in docs] == ["3", "17", "42"]
        assert docs[0].title == "Tax Basics"

    def test_null_title_becomes_empty_string(self, corpus_path: Path) -> None:
        # Not None: content() concatenates, so a null would raise TypeError
        # thousands of documents into an ingest.
        doc = next(d for d in load_corpus(corpus_path) if d.doc_id == "42")
        assert doc.title == ""
        assert doc.content() == "Compound interest is exponential."

    def test_limit_truncates(self, corpus_path: Path) -> None:
        assert [d.doc_id for d in load_corpus(corpus_path, limit=2)] == ["3", "17"]

    def test_limit_above_corpus_size(self, corpus_path: Path) -> None:
        assert len(list(load_corpus(corpus_path, limit=99))) == 3

    def test_limit_zero_yields_nothing(self, corpus_path: Path) -> None:
        assert list(load_corpus(corpus_path, limit=0)) == []

    def test_negative_limit_rejected(self, corpus_path: Path) -> None:
        with pytest.raises(ValueError, match="limit must be >= 0"):
            list(load_corpus(corpus_path, limit=-1))

    def test_ids_are_strings(self, tmp_path: Path) -> None:
        # Some BEIR mirrors store _id as int64; downstream keys (qrels, point
        # ids) are strings, so "3" and 3 must not become different documents.
        path = tmp_path / "int_ids.parquet"
        pq.write_table(
            pa.table(
                {"_id": pa.array([3, 17], pa.int64()), "title": ["a", "b"], "text": ["x", "y"]}
            ),
            path,
        )
        assert [d.doc_id for d in load_corpus(path)] == ["3", "17"]

    def test_is_lazy(self, corpus_path: Path) -> None:
        it = load_corpus(corpus_path)
        assert next(it).doc_id == "3"  # no full materialization needed to start


class TestLoadQueries:
    def test_maps_id_to_text(self, queries_path: Path) -> None:
        assert load_queries(queries_path) == {
            "q1": "how do deductions work",
            "q2": "are index funds better",
        }

    def test_duplicate_ids_rejected(self, tmp_path: Path) -> None:
        path = write_queries(
            tmp_path / "dupes.parquet",
            [{"_id": "q1", "text": "first"}, {"_id": "q1", "text": "second"}],
        )
        with pytest.raises(ValueError, match="duplicate query ids"):
            load_queries(path)


class TestLoadQrels:
    def test_parses_header_and_rows(self, tmp_path: Path) -> None:
        qrels = load_qrels(write_tsv(tmp_path / "train.tsv", TRAIN_TSV))
        assert qrels == {"q1": {"3": 1, "17": 0}}

    def test_header_row_is_not_a_judgment(self, tmp_path: Path) -> None:
        qrels = load_qrels(write_tsv(tmp_path / "train.tsv", TRAIN_TSV))
        assert "query-id" not in qrels

    def test_zero_scores_are_kept(self, tmp_path: Path) -> None:
        # Judged-non-relevant is information; dropping it overstates precision.
        qrels = load_qrels(write_tsv(tmp_path / "train.tsv", TRAIN_TSV))
        assert qrels["q1"]["17"] == 0

    def test_graded_scores_stay_ints(self, tmp_path: Path) -> None:
        qrels = load_qrels(write_tsv(tmp_path / "test.tsv", TEST_TSV))
        assert qrels["q2"] == {"17": 1, "42": 2}
        assert all(isinstance(v, int) for v in qrels["q2"].values())

    def test_trailing_blank_line_tolerated(self, tmp_path: Path) -> None:
        qrels = load_qrels(write_tsv(tmp_path / "t.tsv", TEST_TSV + "\n"))
        assert len(qrels["q2"]) == 2

    def test_missing_header_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="expected header"):
            load_qrels(write_tsv(tmp_path / "t.tsv", "q1\t3\t1\n"))

    def test_empty_file_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="file is empty"):
            load_qrels(write_tsv(tmp_path / "t.tsv", ""))

    def test_wrong_column_count_rejected(self, tmp_path: Path) -> None:
        bad = "\t".join(QRELS_HEADER) + "\nq1\t3\n"
        with pytest.raises(ValueError, match="columns"):
            load_qrels(write_tsv(tmp_path / "t.tsv", bad))

    def test_non_integer_score_rejected(self, tmp_path: Path) -> None:
        bad = "\t".join(QRELS_HEADER) + "\nq1\t3\trelevant\n"
        with pytest.raises(ValueError, match="non-integer score"):
            load_qrels(write_tsv(tmp_path / "t.tsv", bad))

    def test_conflicting_duplicate_rejected(self, tmp_path: Path) -> None:
        # Last-write-wins would pick a relevance level at random.
        bad = "\t".join(QRELS_HEADER) + "\nq1\t3\t1\nq1\t3\t2\n"
        with pytest.raises(ValueError, match="conflicting scores"):
            load_qrels(write_tsv(tmp_path / "t.tsv", bad))

    def test_identical_duplicate_allowed(self, tmp_path: Path) -> None:
        dupe = "\t".join(QRELS_HEADER) + "\nq1\t3\t1\nq1\t3\t1\n"
        assert load_qrels(write_tsv(tmp_path / "t.tsv", dupe)) == {"q1": {"3": 1}}


class TestLoadAllQrels:
    def test_splits_stay_separate(self, tmp_path: Path) -> None:
        paths = FiqaPaths(
            corpus=tmp_path / "corpus.parquet",
            queries=tmp_path / "queries.parquet",
            qrels={
                "train": write_tsv(tmp_path / "train.tsv", TRAIN_TSV),
                "dev": write_tsv(tmp_path / "dev.tsv", "\t".join(QRELS_HEADER) + "\n"),
                "test": write_tsv(tmp_path / "test.tsv", TEST_TSV),
            },
        )
        all_qrels = load_all_qrels(paths)
        assert set(all_qrels) == set(SPLITS)
        assert set(all_qrels["train"]) == {"q1"}
        assert set(all_qrels["test"]) == {"q2"}
        assert all_qrels["dev"] == {}  # header only: no judgments, not an error


class TestCorpusFingerprint:
    def test_matches_sha256_of_file(self, corpus_path: Path) -> None:
        expected = hashlib.sha256(corpus_path.read_bytes()).hexdigest()
        assert corpus_fingerprint(corpus_path) == expected

    def test_stable_across_calls(self, corpus_path: Path) -> None:
        assert corpus_fingerprint(corpus_path) == corpus_fingerprint(corpus_path)

    def test_changes_with_content(self, tmp_path: Path) -> None:
        other = write_corpus(
            tmp_path / "other.parquet",
            [{"_id": "3", "title": "Tax Basics", "text": "Different body."}],
        )
        assert corpus_fingerprint(other) != corpus_fingerprint(
            write_corpus(tmp_path / "base.parquet")
        )
