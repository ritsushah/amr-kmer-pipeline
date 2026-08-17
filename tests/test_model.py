"""Unit tests for AMR model training (tiny synthetic matrices only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("scipy")
pytest.importorskip("sklearn")
pytest.importorskip("matplotlib")

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz

from src.model import (  # noqa: E402
    ModelConfig,
    ModelError,
    align_matrix_to_labels,
    canonicalize_antibiotic,
    clamp_n_splits,
    collapse_duplicate_labels,
    compute_metrics,
    extract_columns_dense,
    load_phenotype_labels,
    normalize_antibiotic_name,
    parse_args,
    run_training,
    select_top_variance_columns,
    slugify_antibiotic,
)


def test_normalize_antibiotic_name() -> None:
    assert normalize_antibiotic_name("Isoniazid") == "isoniazid"
    assert normalize_antibiotic_name("para_aminosalicylic_acid") == "para-aminosalicylic-acid"
    assert normalize_antibiotic_name("para-aminosalicylic acid") == "para-aminosalicylic-acid"


def test_canonicalize_rifampicin_alias() -> None:
    assert canonicalize_antibiotic("Rifampicin") == "rifampin"
    assert canonicalize_antibiotic("rifampin") == "rifampin"
    assert slugify_antibiotic("rifampicin") == "rifampin"


def test_slugify_antibiotic() -> None:
    assert slugify_antibiotic("isoniazid") == "isoniazid"


def test_collapse_duplicate_labels_majority_and_ties() -> None:
    frame = pd.DataFrame(
        {
            "genome_id": ["1.1", "1.1", "2.2", "2.2"],
            "y": [1, 1, 0, 1],
        }
    )
    labels, dropped = collapse_duplicate_labels(frame)
    assert labels["1.1"] == 1
    assert "2.2" in dropped
    assert "2.2" not in labels


def test_select_top_variance_columns() -> None:
    data = np.array(
        [
            [0.0, 0.0, 1.0, 5.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 5.0],
        ],
        dtype=np.float32,
    )
    selected = select_top_variance_columns(csr_matrix(data), max_features=2)
    assert selected.tolist() == [3, 2]
    all_cols = select_top_variance_columns(csr_matrix(data), max_features=0)
    assert all_cols.tolist() == [0, 1, 2, 3]


def test_extract_columns_dense_matches_numpy_slice() -> None:
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    columns = np.array([3, 1], dtype=np.int64)
    dense = extract_columns_dense(csr_matrix(data), columns)
    np.testing.assert_array_equal(dense, data[:, columns])
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    assert clamp_n_splits(10, y) == 3
    with pytest.raises(ModelError):
        clamp_n_splits(1, y)


def test_align_matrix_to_labels() -> None:
    matrix = csr_matrix(np.arange(12, dtype=np.float32).reshape(3, 4))
    X, y, ids = align_matrix_to_labels(
        matrix,
        ["a", "b", "c"],
        {"c": 1, "a": 0},
    )
    assert ids == ["a", "c"]
    assert y.tolist() == [0, 1]
    assert X.shape == (2, 4)
    np.testing.assert_array_equal(X.toarray()[0], np.arange(4, dtype=np.float32))


def test_compute_metrics_binary_keys() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    y_proba = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.1, 0.9]])
    metrics = compute_metrics(y_true, y_pred, y_proba, n_classes=2)
    for key in (
        "f1_micro",
        "f1_macro",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "precision",
        "recall",
        "roc_auc",
    ):
        assert key in metrics
        assert metrics[key] is not None


def test_load_phenotype_labels_filters_antibiotic(tmp_path: Path) -> None:
    path = tmp_path / "pheno.csv"
    pd.DataFrame(
        {
            "genome_id": ["1.1", "1.1", "2.2", "3.3"],
            "antibiotic": ["isoniazid", "isoniazid", "rifampin", "isoniazid"],
            "resistant_phenotype": ["Resistant", "Resistant", "Susceptible", "Susceptible"],
        }
    ).to_csv(path, index=False)
    labels, index_to_class, _counts = load_phenotype_labels(path, "Isoniazid")
    assert labels == {"1.1": 1, "3.3": 0}
    assert index_to_class[0] == "Susceptible"
    assert index_to_class[1] == "Resistant"


def test_load_phenotype_labels_accepts_rifampicin_alias(tmp_path: Path) -> None:
    path = tmp_path / "pheno.csv"
    pd.DataFrame(
        {
            "genome_id": ["1.1", "2.2"],
            "antibiotic": ["rifampin", "rifampin"],
            "resistant_phenotype": ["Resistant", "Susceptible"],
        }
    ).to_csv(path, index=False)
    labels, index_to_class, _counts = load_phenotype_labels(path, "Rifampicin")
    assert labels == {"1.1": 1, "2.2": 0}
    assert index_to_class[1] == "Resistant"


def test_load_phenotype_labels_rejects_single_class(tmp_path: Path) -> None:
    path = tmp_path / "pheno.csv"
    pd.DataFrame(
        {
            "genome_id": ["1.1", "2.2"],
            "antibiotic": ["linezolid", "linezolid"],
            "resistant_phenotype": ["Susceptible", "Susceptible"],
        }
    ).to_csv(path, index=False)
    with pytest.raises(ModelError, match="two phenotype classes"):
        load_phenotype_labels(path, "linezolid")


def _write_toy_dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(0)
    n_samples, n_features = 20, 8
    y = np.array([0] * 12 + [1] * 8, dtype=np.int32)
    X = rng.normal(size=(n_samples, n_features)).astype(np.float32)
    X[y == 1, :3] += 2.5
    matrix_path = tmp_path / "kmer_matrix.npz"
    save_npz(matrix_path, csr_matrix(X))
    genome_ids = [f"{100 + i}.1" for i in range(n_samples)]
    manifest_path = tmp_path / "feature_manifest.json"
    manifest_path.write_text(
        json.dumps({"k": 31, "genome_ids": genome_ids, "n_genomes": n_samples}),
        encoding="utf-8",
    )
    rows = []
    for genome_id, label in zip(genome_ids, y, strict=True):
        rows.append(
            {
                "genome_id": genome_id,
                "antibiotic": "isoniazid",
                "resistant_phenotype": "Resistant" if label == 1 else "Susceptible",
            }
        )
    # Duplicate row for first genome (same label) to exercise collapse.
    rows.append(dict(rows[0]))
    phenotypes_path = tmp_path / "phenotypes.csv"
    pd.DataFrame(rows).to_csv(phenotypes_path, index=False)
    return matrix_path, phenotypes_path, tmp_path / "outputs"


def _xgboost_importable() -> bool:
    try:
        import xgboost  # noqa: F401
    except Exception:
        return False
    return True


def test_run_training_writes_artifacts(tmp_path: Path) -> None:
    if not _xgboost_importable():
        pytest.skip("xgboost is not importable on this host (OpenMP/libomp missing)")
    matrix_path, phenotypes_path, out_dir = _write_toy_dataset(tmp_path)
    summary = run_training(
        ModelConfig(
            matrix_path=matrix_path,
            phenotypes_path=phenotypes_path,
            out_dir=out_dir,
            antibiotic="isoniazid",
            n_splits=5,
            threads=1,
            n_estimators=20,
            random_state=0,
        )
    )
    assert summary.n_samples == 20
    assert summary.n_features == 8
    assert (out_dir / "metrics_isoniazid.json").is_file()
    assert (out_dir / "cv_predictions_isoniazid.csv").is_file()
    assert (out_dir / "confusion_matrix_isoniazid.png").is_file()
    assert (out_dir / "label_map_isoniazid.json").is_file()
    assert summary.model_path.is_file()
    payload = json.loads((out_dir / "metrics_isoniazid.json").read_text(encoding="utf-8"))
    assert payload["antibiotic"] == "isoniazid"
    assert "f1_macro" in payload["metrics"]
    assert "roc_auc" in payload["metrics"]
    preds = pd.read_csv(out_dir / "cv_predictions_isoniazid.csv")
    assert len(preds) == 20
    assert "prob_Resistant" in preds.columns


def test_parse_args_defaults() -> None:
    config = parse_args([])
    assert config.antibiotic == "isoniazid"
    assert config.n_splits == 10


def test_parse_args_rejects_one_split() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--n-splits", "1"])
