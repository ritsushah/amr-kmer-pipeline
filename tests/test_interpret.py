"""Unit tests for TreeSHAP k-mer ranking (no 20k-feature SHAP run)."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("matplotlib")

import numpy as np
import pandas as pd

from src.interpret import (  # noqa: E402
    InterpretError,
    load_selected_indices,
    load_vocab_rows,
    parse_args,
    rank_kmers,
    unpack_shap_values,
)


def test_unpack_shap_values_list_uses_last_class() -> None:
    class0 = np.ones((4, 3))
    class1 = np.arange(12, dtype=np.float64).reshape(4, 3)
    unpacked = unpack_shap_values([class0, class1], n_samples=4, n_features=3)
    np.testing.assert_array_equal(unpacked, class1)


def test_unpack_shap_values_rejects_shape() -> None:
    with pytest.raises(InterpretError, match="shape"):
        unpack_shap_values(np.zeros((2, 2)), n_samples=4, n_features=3)


def test_rank_kmers_top_n() -> None:
    shap_matrix = np.array(
        [
            [0.1, -2.0, 0.3],
            [0.1, -2.0, -0.1],
        ],
        dtype=np.float64,
    )
    vocab = pd.DataFrame(
        {
            "matrix_column": [10, 20, 30],
            "kmer": ["AAA", "CCC", "GGG"],
            "kmer_uint64": [1, 2, 3],
            "n_genomes": [2, 2, 1],
        }
    )
    top = rank_kmers(shap_matrix, vocab, top_n=2)
    assert list(top["kmer"]) == ["CCC", "GGG"]
    assert list(top["rank"]) == [1, 2]
    assert top.iloc[0]["mean_abs_shap"] == pytest.approx(2.0)


def test_load_selected_indices(tmp_path: Path) -> None:
    path = tmp_path / "selected_feature_indices.npy"
    np.save(path, np.array([3, 1, 4], dtype=np.int64))
    loaded = load_selected_indices(path)
    assert loaded.tolist() == [3, 1, 4]
    with pytest.raises(InterpretError, match="Missing"):
        load_selected_indices(tmp_path / "nope.npy")


def test_load_vocab_rows(tmp_path: Path) -> None:
    vocab = tmp_path / "kmer_vocab.csv"
    pd.DataFrame(
        {
            "kmer_uint64": [0, 1, 2, 3],
            "kmer": ["AAAA", "CCCC", "GGGG", "TTTT"],
            "n_genomes": [1, 2, 3, 4],
        }
    ).to_csv(vocab, index=False)
    rows = load_vocab_rows(vocab, np.array([3, 1], dtype=np.int64))
    assert list(rows["kmer"]) == ["TTTT", "CCCC"]
    assert list(rows["matrix_column"]) == [3, 1]


def test_parse_args_defaults() -> None:
    config = parse_args([])
    assert config.antibiotic == "isoniazid"
    assert config.top_n == 50


def test_parse_args_rejects_bad_top_n() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--top-n", "0"])
