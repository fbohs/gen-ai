"""Collection naming and ingest fingerprinting.

The hash tests are the load-bearing ones: if config_hash drifts between
processes, every ingest looks stale and gets needlessly redone; if it *fails* to
move when an ingest param changes, two incompatible corpora share a collection
and every downstream metric is quietly wrong.
"""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr, ValidationError

# _dotenv_keys is private but decides whether a stale .env key gets caught at
# all, so its parsing is worth pinning down directly.
from config import MAX_COLLECTION_NAME_LEN, Settings, _dotenv_keys, sanitize_name


class TestSanitizeName:
    def test_model_id_slash_becomes_double_dash(self) -> None:
        assert sanitize_name("BAAI/bge-m3") == "baai--bge-m3"

    def test_long_hyphenated_model_id(self) -> None:
        assert (
            sanitize_name("snowflake/snowflake-arctic-embed-m-long")
            == "snowflake--snowflake-arctic-embed-m-long"
        )

    def test_slash_boundary_survives_dash_collapse(self) -> None:
        # The "--" from "/" must not be eaten by the run collapse, or "a/b" and
        # "a-b" would map to the same name.
        assert sanitize_name("a/b") != sanitize_name("a-b")
        assert sanitize_name("a--b") == "a-b"

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Qdrant/bm25", "qdrant--bm25"),
            ("intfloat/multilingual-e5-large", "intfloat--multilingual-e5-large"),
            ("model@v1.5", "model-v1.5"),  # "." is allowed, "@" is not
            ("  spaced  name  ", "spaced-name"),  # leading/trailing dashes stripped
            ("a//b", "a--b"),  # empty segment dropped, not doubled
        ],
    )
    def test_cases(self, raw: str, expected: str) -> None:
        assert sanitize_name(raw) == expected

    def test_output_charset(self) -> None:
        out = sanitize_name("Weird/Model Name!!_v2")
        assert all(c.isalnum() or c in "._-" for c in out), out

    def test_no_usable_characters_rejected(self) -> None:
        with pytest.raises(ValueError, match="no usable characters"):
            sanitize_name("///")

    def test_not_truncated(self) -> None:
        raw = "org/" + "x" * 300
        assert len(sanitize_name(raw)) == len("org--") + 300


class TestConfigHash:
    def test_stable_across_instances(self) -> None:
        assert Settings().config_hash == Settings().config_hash

    def test_length_and_charset(self) -> None:
        h = Settings().config_hash
        assert len(h) == 8
        int(h, 16)  # raises if not hex

    def test_chunk_size_changes_hash(self) -> None:
        assert Settings(chunk_size=256).config_hash != Settings().config_hash

    def test_query_time_settings_do_not_change_hash(self) -> None:
        # Critical: retuning the retrieval funnel must not invalidate an ingest.
        baseline = Settings().config_hash
        assert Settings(dense_k=25).config_hash == baseline
        assert Settings(sparse_k=25).config_hash == baseline
        assert Settings(rerank_top_n=20).config_hash == baseline
        assert Settings(final_k=10).config_hash == baseline
        assert Settings(use_reranker=False).config_hash == baseline

    @pytest.mark.parametrize(
        "override",
        [
            {"dataset": "nfcorpus"},
            {"dense_model": "BAAI/bge-large-en-v1.5"},
            {"distance": "dot"},
            {"normalize_embeddings": False},
            {"sparse_models": ["Qdrant/bm25", "prithivida/Splade_PP_en_v1"]},
            {"chunk_overlap": 32},
            {"chunk_threshold_tokens": 256},
            {"concat_title": False},
            {"title_separator": " | "},
            {"tokenizer_model": "bert-base-uncased"},
        ],
    )
    def test_ingest_settings_change_hash(self, override: dict[str, Any]) -> None:
        assert Settings(**override).config_hash != Settings().config_hash

    def test_sparse_model_order_does_not_matter(self) -> None:
        # Same set of encoders => same stored vectors => same hash.
        a = Settings(sparse_models=["Qdrant/bm25", "prithivida/Splade_PP_en_v1"])
        b = Settings(sparse_models=["prithivida/Splade_PP_en_v1", "Qdrant/bm25"])
        assert a.config_hash == b.config_hash

    def test_excludes_query_time_keys(self) -> None:
        keys = Settings().ingest_config().keys()
        assert not keys & {"dense_k", "sparse_k", "rerank_top_n", "final_k", "use_reranker"}

    def test_excludes_paths(self) -> None:
        # Paths say where bytes live, not what is computed from them. In the
        # hash they would change the collection name on a machine that merely
        # caches its weights elsewhere, orphaning a valid collection.
        keys = Settings().ingest_config().keys()
        assert not keys & {"data_dir", "fastembed_cache_dir"}

    def test_cache_dir_does_not_change_hash(self) -> None:
        # A literal path, not tmp_path: pytest puts that under system temp,
        # which trips the durability guard and is not what this test is about.
        other = Path("/opt/weights")
        assert Settings(fastembed_cache_dir=other).config_hash == Settings().config_hash

    def test_experiment_not_in_hash(self) -> None:
        # experiment is identity, not an ingest parameter: renaming the
        # experiment dir must not force a re-embed.
        assert Settings(experiment="02_rerank").config_hash == Settings().config_hash


class TestCollectionName:
    def test_shape(self) -> None:
        s = Settings()
        assert s.collection_name == (
            f"01_simple_rag_fiqa_baai--bge-m3_token512-64-thresh512_{s.config_hash}"
        )

    def test_chunker_id(self) -> None:
        assert Settings().chunker_id == "token512-64-thresh512"

    def test_no_slash(self) -> None:
        # A raw "/" would break Qdrant's REST routing.
        assert "/" not in Settings(dense_model="BAAI/bge-m3").collection_name

    def test_experiment_distinguishes_collections(self) -> None:
        assert Settings(experiment="02_rerank").collection_name != Settings().collection_name

    def test_rejects_disallowed_characters(self) -> None:
        with pytest.raises(ValueError, match="disallowed characters"):
            Settings(dataset="FiQA 2018")

    def test_rejects_overlong_name(self) -> None:
        with pytest.raises(ValueError, match="over the 255"):
            Settings(dataset="d" * MAX_COLLECTION_NAME_LEN)

    def test_no_free_form_collection_field(self) -> None:
        # A settable `collection` alongside `collection_name` lets a run write
        # to a name that does not encode its own config hash.
        assert "collection" not in Settings.model_fields


class TestUnknownSettings:
    """A silently ignored override is the worst failure mode here: the run uses
    the default, the numbers move, and nothing in the output points at why."""

    def test_retired_env_var_rejected_with_migration_hint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GENAI_COLLECTION", "docs")
        with pytest.raises(ValidationError, match="collection_name"):
            Settings()

    def test_retired_sparse_model_hint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GENAI_SPARSE_MODEL", "Qdrant/bm25")
        with pytest.raises(ValidationError, match="renamed to sparse_models"):
            Settings()

    def test_typo_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GENAI_DENSE_MODL", "BAAI/bge-m3")
        with pytest.raises(ValidationError, match="not a setting"):
            Settings()

    def test_lowercase_prefix_also_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # pydantic-settings reads env names case-insensitively, so the check
        # has to be case-insensitive too or it is trivially bypassed.
        monkeypatch.setenv("genai_collection", "docs")
        with pytest.raises(ValidationError, match="unknown setting"):
            Settings()

    def test_all_unknown_names_reported_at_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GENAI_COLLECTION", "docs")
        monkeypatch.setenv("GENAI_NONSENSE", "x")
        with pytest.raises(ValidationError) as exc_info:
            Settings()
        msg = str(exc_info.value)
        assert "GENAI_COLLECTION" in msg
        assert "GENAI_NONSENSE" in msg

    def test_stray_init_kwarg_rejected(self) -> None:
        # mypy flags this statically (hence the ignore); the runtime check is
        # what covers a **dict splat or any untyped caller.
        with pytest.raises(ValidationError, match="unknown setting"):
            Settings(collection="docs")  # type: ignore[call-arg]

    def test_valid_env_var_still_applies(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GENAI_DATASET", "nfcorpus")
        assert Settings().dataset == "nfcorpus"

    def test_explicit_alias_accepted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # qdrant_api_key declares its own AliasChoices; the known-name set must
        # include aliases, not just prefix + field name.
        monkeypatch.setenv("GENAI_QDRANT_API_KEY", "secret")
        assert Settings().qdrant_api_key is not None

    def test_aliased_field_accepts_its_own_name_as_a_kwarg(self) -> None:
        """pydantic-settings rekeys an aliased field to its FIRST alias before
        validators run, so this arrives as "GENAI_QDRANT_API_KEY" - not a field
        name. The stray-kwarg check used to reject it, which made every aliased
        field unusable.
        """
        s = Settings(qdrant_api_key=SecretStr("supersecret"))
        assert s.qdrant_api_key is not None
        assert s.qdrant_api_key.get_secret_value() == "supersecret"

    def test_unprefixed_alias_from_env_is_accepted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The entire point of the QDRANT_API_KEY alias: one value feeds both
        # docker-compose and the client. It was being rejected outright.
        monkeypatch.setenv("QDRANT_API_KEY", "from-compose")
        s = Settings()
        assert s.qdrant_api_key is not None
        assert s.qdrant_api_key.get_secret_value() == "from-compose"

    def test_typo_still_rejected_despite_the_alias_allowance(self) -> None:
        # The alias allowance must not become a hole in the stray check.
        with pytest.raises(ValidationError, match="not a setting"):
            Settings(dense_modl="BAAI/bge-m3")  # type: ignore[call-arg]  # the typo is the point

    def test_unprefixed_vars_left_alone(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # These belong to docker-compose; claiming them would be a regression.
        monkeypatch.setenv("QDRANT_LOG_LEVEL", "INFO")
        monkeypatch.setenv("COLLECTION", "docs")
        assert Settings().dataset == "fiqa"


class TestDotenvKeys:
    def test_extracts_assigned_names(self, tmp_path: Path) -> None:
        env = tmp_path / ".env"
        env.write_text(
            "# comment\n"
            "\n"
            "GENAI_DATASET=fiqa\n"
            "  export GENAI_COLLECTION = docs \n"
            "QDRANT_LOG_LEVEL=INFO\n"
            "lowercase_key=1\n"
            "NOT_AN_ASSIGNMENT\n",
            encoding="utf-8",
        )
        assert _dotenv_keys(env) == {
            "GENAI_DATASET",
            "GENAI_COLLECTION",
            "QDRANT_LOG_LEVEL",
            "LOWERCASE_KEY",
        }

    def test_missing_file_is_not_an_error(self, tmp_path: Path) -> None:
        assert _dotenv_keys(tmp_path / "absent.env") == set()


class TestPreservedValidators:
    def test_dim_model_mismatch_still_rejected(self) -> None:
        with pytest.raises(ValueError, match="contradicts dense_model"):
            Settings(dense_model="BAAI/bge-m3", dense_dim=768)

    def test_overlap_ge_size_still_rejected(self) -> None:
        with pytest.raises(ValueError, match="never advances"):
            Settings(chunk_size=128, chunk_overlap=128)

    def test_widening_funnel_still_rejected(self) -> None:
        with pytest.raises(ValueError, match="exceeds"):
            Settings(dense_k=5, sparse_k=5, rerank_top_n=50)

    def test_empty_sparse_models_rejected(self) -> None:
        with pytest.raises(ValueError, match="sparse_models is empty"):
            Settings(sparse_models=[])

    def test_duplicate_sparse_models_rejected(self) -> None:
        # Would move config_hash without changing a single stored vector.
        with pytest.raises(ValueError, match="duplicate entries"):
            Settings(sparse_models=["Qdrant/bm25", "Qdrant/bm25"])


class TestFastembedCacheDir:
    """fastembed's own default is tempfile.gettempdir()/fastembed_cache, which
    the OS evicts - making "no network after first download" false for every
    sparse model, BM25 included. These pin the replacement."""

    def test_default_is_durable_and_outside_temp(self) -> None:
        resolved = Settings().fastembed_cache_dir
        assert resolved == Path.home() / ".cache" / "fastembed"
        assert Path(tempfile.gettempdir()).resolve() not in resolved.resolve().parents

    def test_default_does_not_warn(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # any warning becomes a failure
            Settings()

    def test_temp_dir_warns(self) -> None:
        # The bug must not be reintroducible by an env var nobody reads.
        temp_path = Path(tempfile.gettempdir()) / "fastembed_cache"
        with pytest.warns(UserWarning, match="system temp directory"):
            Settings(fastembed_cache_dir=temp_path)

    def test_the_exact_fastembed_default_warns(self) -> None:
        from fastembed.common.utils import define_cache_dir

        with pytest.warns(UserWarning, match="re-downloaded"):
            Settings(fastembed_cache_dir=define_cache_dir())

    def test_fastembed_own_env_var_is_honoured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Someone with FASTEMBED_CACHE_PATH already set should keep it, rather
        # than have it silently replaced by our default.
        monkeypatch.setenv("FASTEMBED_CACHE_PATH", "/opt/weights")
        assert Settings().fastembed_cache_dir == Path("/opt/weights")

    def test_our_env_var_wins_over_fastembeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GENAI_FASTEMBED_CACHE_DIR", "/opt/ours")
        monkeypatch.setenv("FASTEMBED_CACHE_PATH", "/opt/theirs")
        assert Settings().fastembed_cache_dir == Path("/opt/ours")
