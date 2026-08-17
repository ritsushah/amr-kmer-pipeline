"""Align AMR labels to the k-mer matrix and train XGBoost with stratified CV."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, issparse, load_npz, spmatrix
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from .ingestion import normalize_phenotype
from .logging_utils import configure_logging, get_logger, log_event

LOGGER = get_logger(__name__)

DEFAULT_MATRIX = Path("data/processed/kmer_matrix.npz")
DEFAULT_PHENOTYPES = Path("data/raw/phenotypes.csv")
DEFAULT_OUT_DIR = Path("data/outputs")
DEFAULT_ANTIBIOTIC = "isoniazid"
DEFAULT_N_SPLITS = 10
DEFAULT_THREADS = 4
DEFAULT_RANDOM_STATE = 42
DEFAULT_N_ESTIMATORS = 100
DEFAULT_MAX_DEPTH = 4
DEFAULT_LEARNING_RATE = 0.1
DEFAULT_MAX_FEATURES = 20_000
LABEL_ORDER = ("Susceptible", "Resistant", "Intermediate")
DENSE_DENSITY_THRESHOLD = 0.5
MAX_DENSE_BYTES = int(1.5 * 1024**3)


class ModelError(Exception):
    """Raised when label alignment or model training cannot proceed."""


@dataclass(frozen=True)
class ModelConfig:
    """User-facing training options."""

    matrix_path: Path = DEFAULT_MATRIX
    phenotypes_path: Path = DEFAULT_PHENOTYPES
    out_dir: Path = DEFAULT_OUT_DIR
    antibiotic: str = DEFAULT_ANTIBIOTIC
    n_splits: int = DEFAULT_N_SPLITS
    threads: int = DEFAULT_THREADS
    random_state: int = DEFAULT_RANDOM_STATE
    n_estimators: int = DEFAULT_N_ESTIMATORS
    max_depth: int = DEFAULT_MAX_DEPTH
    learning_rate: float = DEFAULT_LEARNING_RATE
    max_features: int = DEFAULT_MAX_FEATURES


@dataclass(frozen=True)
class TrainingSummary:
    """Key results from a completed training run."""

    antibiotic: str
    n_samples: int
    n_features: int
    n_splits: int
    metrics: dict[str, Any]
    model_path: Path


# BV-BRC uses US spellings; accept common clinical synonyms.
ANTIBIOTIC_ALIASES = {
    "rifampicin": "rifampin",
}


def normalize_antibiotic_name(name: str) -> str:
    """Lowercase and unify spaces/underscores to hyphens."""
    return " ".join(name.strip().lower().replace("_", "-").replace("-", " ").split()).replace(" ", "-")


def canonicalize_antibiotic(name: str) -> str:
    """Normalize spelling, then map synonyms onto BV-BRC antibiotic names."""
    normalized = normalize_antibiotic_name(name)
    return ANTIBIOTIC_ALIASES.get(normalized, normalized)


def slugify_antibiotic(name: str) -> str:
    """Filesystem-safe antibiotic token (after synonym mapping)."""
    slug = canonicalize_antibiotic(name)
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in slug) or "antibiotic"


def clamp_n_splits(n_splits: int, y: np.ndarray) -> int:
    """Reduce fold count so each class can appear in stratified folds."""
    if n_splits < 2:
        raise ModelError("n_splits must be >= 2")
    counts = np.bincount(y)
    positive_counts = counts[counts > 0]
    if positive_counts.size < 2:
        raise ModelError("Need at least two classes with >= 1 sample each")
    max_valid = int(min(int(positive_counts.min()), int(y.size)))
    if max_valid < 2:
        raise ModelError("Not enough samples per class for cross-validation")
    clamped = min(n_splits, max_valid)
    if clamped != n_splits:
        log_event(
            LOGGER,
            logging.WARNING,
            "Clamped CV folds for stratification",
            requested=n_splits,
            used=clamped,
            min_class_count=int(positive_counts.min()),
        )
    return clamped


def collapse_duplicate_labels(frame: pd.DataFrame) -> tuple[dict[str, int], list[str]]:
    """Majority-vote one class per genome; return labels and genomes dropped on ties."""
    dropped: list[str] = []
    labels: dict[str, int] = {}
    grouped = frame.groupby("genome_id", sort=True)["y"]
    for genome_id, series in grouped:
        counts = series.value_counts()
        top = int(counts.iloc[0])
        if int((counts == top).sum()) != 1:
            dropped.append(str(genome_id))
            continue
        labels[str(genome_id)] = int(counts.index[0])
    return labels, dropped


def load_phenotype_labels(phenotypes_path: Path, antibiotic: str) -> tuple[dict[str, int], dict[int, str], pd.Series]:
    """Load and collapse S/I/R labels for one antibiotic.

    Returns ``(genome_id -> class_index, class_index -> name, raw class counts)``.
    """
    try:
        frame = pd.read_csv(phenotypes_path)
    except OSError as exc:
        raise ModelError(f"Cannot read phenotypes: {phenotypes_path}: {exc}") from exc
    if "genome_id" not in frame.columns or "antibiotic" not in frame.columns:
        raise ModelError("phenotypes table must include genome_id and antibiotic columns")
    if "resistant_phenotype" not in frame.columns:
        raise ModelError("phenotypes table must include resistant_phenotype")

    target = canonicalize_antibiotic(antibiotic)
    names = frame["antibiotic"].astype(str).map(canonicalize_antibiotic)
    subset = frame.loc[names == target].copy()
    if subset.empty:
        available = sorted(set(names.dropna().tolist()))
        raise ModelError(
            f"No phenotype rows for antibiotic={antibiotic!r}. Available: {available[:20]}"
        )

    subset["genome_id"] = subset["genome_id"].astype(str)
    subset["canonical"] = subset["resistant_phenotype"].map(normalize_phenotype)
    subset = subset.loc[subset["canonical"].notna()].copy()
    present = [name for name in LABEL_ORDER if name in set(subset["canonical"])]
    if len(present) < 2:
        counts = subset["canonical"].value_counts().to_dict()
        raise ModelError(
            f"Antibiotic {antibiotic!r} does not have at least two phenotype classes: {counts}"
        )
    class_to_index = {name: idx for idx, name in enumerate(present)}
    subset["y"] = subset["canonical"].map(class_to_index)
    labels, dropped = collapse_duplicate_labels(subset)
    if dropped:
        log_event(
            LOGGER,
            logging.WARNING,
            "Dropped genomes with tied phenotype votes",
            n_dropped=len(dropped),
            genome_ids=",".join(dropped[:10]),
        )
    if not labels:
        raise ModelError(f"No genomes remained after collapsing duplicates for {antibiotic!r}")
    index_to_class = {idx: name for name, idx in class_to_index.items()}
    y_series = pd.Series(labels, dtype=int)
    log_event(
        LOGGER,
        logging.INFO,
        "Loaded phenotype labels",
        antibiotic=antibiotic,
        n_genomes=len(labels),
        classes={index_to_class[i]: int((y_series == i).sum()) for i in sorted(index_to_class)},
    )
    return labels, index_to_class, y_series.value_counts().sort_index()


def load_feature_matrix(matrix_path: Path, manifest_path: Path | None = None) -> tuple[csr_matrix, list[str], dict[str, Any]]:
    """Load the CSR k-mer matrix and row-aligned genome IDs."""
    if not matrix_path.is_file():
        raise ModelError(f"Missing k-mer matrix: {matrix_path}")
    sidecar = manifest_path or matrix_path.with_name("feature_manifest.json")
    try:
        matrix = load_npz(matrix_path)
    except OSError as exc:
        raise ModelError(f"Cannot load matrix {matrix_path}: {exc}") from exc
    if not issparse(matrix):
        raise ModelError("Expected a SciPy sparse matrix in kmer_matrix.npz")
    matrix = matrix.tocsr()
    manifest: dict[str, Any] = {}
    if sidecar.is_file():
        try:
            loaded = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelError(f"Cannot read {sidecar}: {exc}") from exc
        if isinstance(loaded, dict):
            manifest = loaded
    genome_ids = manifest.get("genome_ids")
    if not isinstance(genome_ids, list) or len(genome_ids) != matrix.shape[0]:
        raise ModelError(
            f"feature_manifest.json genome_ids must have length {matrix.shape[0]}"
        )
    ids = [str(item) for item in genome_ids]
    log_event(
        LOGGER,
        logging.INFO,
        "Loaded k-mer matrix",
        path=str(matrix_path),
        shape=f"{matrix.shape[0]}x{matrix.shape[1]}",
        nnz=int(matrix.nnz),
    )
    return matrix, ids, manifest


def align_matrix_to_labels(
    matrix: spmatrix,
    genome_ids: list[str],
    labels: dict[str, int],
) -> tuple[csr_matrix, np.ndarray, list[str]]:
    """Inner-join matrix rows with labeled genomes, preserving matrix order."""
    keep_idx: list[int] = []
    y_list: list[int] = []
    kept_ids: list[str] = []
    for index, genome_id in enumerate(genome_ids):
        if genome_id not in labels:
            continue
        keep_idx.append(index)
        y_list.append(labels[genome_id])
        kept_ids.append(genome_id)
    if not keep_idx:
        raise ModelError("No overlap between matrix genome_ids and phenotype labels")
    aligned = matrix.tocsr()[keep_idx]
    y = np.asarray(y_list, dtype=np.int32)
    missing_labels = sorted(set(labels) - set(kept_ids))
    log_event(
        LOGGER,
        logging.INFO,
        "Aligned labels to matrix",
        n_samples=int(y.size),
        n_features=int(aligned.shape[1]),
        unlabeled_in_matrix=int(matrix.shape[0] - len(keep_idx)),
        labels_without_matrix=len(missing_labels),
    )
    return aligned, y, kept_ids


def column_variances(matrix: csr_matrix) -> np.ndarray:
    """One-pass column variance; does not copy the CSR into float64."""
    csr = matrix.tocsr()
    n_rows = int(csr.shape[0])
    n_cols = int(csr.shape[1])
    if n_rows == 0 or n_cols == 0:
        return np.zeros(n_cols, dtype=np.float64)
    sum_x = np.zeros(n_cols, dtype=np.float64)
    sum_sq = np.zeros(n_cols, dtype=np.float64)
    data = csr.data
    indices = csr.indices
    indptr = csr.indptr
    for row in range(n_rows):
        start = int(indptr[row])
        end = int(indptr[row + 1])
        cols = indices[start:end]
        vals = data[start:end].astype(np.float64, copy=False)
        sum_x[cols] += vals
        sum_sq[cols] += vals * vals
    mean = sum_x / n_rows
    return np.maximum(sum_sq / n_rows - mean * mean, 0.0)


def extract_columns_dense(matrix: csr_matrix, columns: np.ndarray) -> np.ndarray:
    """Gather selected columns into a dense float32 array without CSR slicing."""
    csr = matrix.tocsr()
    n_rows = int(csr.shape[0])
    n_cols = int(csr.shape[1])
    selected = np.asarray(columns, dtype=np.int64)
    n_keep = int(selected.size)
    dense = np.zeros((n_rows, n_keep), dtype=np.float32)
    if n_keep == 0:
        return dense
    col_map = np.full(n_cols, -1, dtype=np.int32)
    col_map[selected] = np.arange(n_keep, dtype=np.int32)
    data = csr.data
    indices = csr.indices
    indptr = csr.indptr
    for row in range(n_rows):
        start = int(indptr[row])
        end = int(indptr[row + 1])
        mapped = col_map[indices[start:end]]
        keep = mapped >= 0
        if not np.any(keep):
            continue
        dense[row, mapped[keep]] = data[start:end][keep].astype(np.float32, copy=False)
    return dense


def select_top_variance_columns(matrix: csr_matrix, max_features: int) -> np.ndarray:
    """Return column indices with the highest variance (at most ``max_features``).

    ``max_features <= 0`` keeps every column.
    """
    n_cols = int(matrix.shape[1])
    if max_features <= 0 or max_features >= n_cols:
        return np.arange(n_cols, dtype=np.int64)
    log_event(
        LOGGER,
        logging.INFO,
        "Computing k-mer column variances",
        n_genomes=int(matrix.shape[0]),
        n_kmers=n_cols,
        nnz=int(matrix.nnz),
        max_features=max_features,
    )
    variance = column_variances(matrix)
    top = np.argpartition(variance, -max_features)[-max_features:]
    ordered = top[np.argsort(-variance[top], kind="stable")]
    log_event(
        LOGGER,
        logging.INFO,
        "Selected high-variance k-mers",
        n_original=n_cols,
        n_selected=int(ordered.size),
        min_variance=float(variance[ordered[-1]]) if ordered.size else 0.0,
        max_variance=float(variance[ordered[0]]) if ordered.size else 0.0,
    )
    return ordered.astype(np.int64)


def prepare_design_matrix(matrix: csr_matrix) -> csr_matrix | np.ndarray:
    """Use float32 dense arrays when the CSR is nearly dense and fits in RAM."""
    n_rows, n_cols = matrix.shape
    denom = max(n_rows * n_cols, 1)
    density = float(matrix.nnz) / float(denom)
    dense_bytes = n_rows * n_cols * 4
    if density >= DENSE_DENSITY_THRESHOLD and dense_bytes <= MAX_DENSE_BYTES:
        log_event(
            LOGGER,
            logging.INFO,
            "Converting CSR to dense float32 for XGBoost",
            density=round(density, 4),
            dense_mib=round(dense_bytes / (1024 * 1024), 2),
        )
        return np.ascontiguousarray(matrix.astype(np.float32).toarray())
    log_event(LOGGER, logging.INFO, "Keeping CSR float32 for XGBoost", density=round(density, 4))
    return matrix.astype(np.float32)


def _xgb_classifier() -> Any:
    """Import XGBClassifier lazily so unit tests can run without OpenMP."""
    try:
        from xgboost import XGBClassifier
    except Exception as exc:  # noqa: BLE001 — missing libomp on some macOS hosts
        raise ModelError(
            "xgboost could not be imported (often missing OpenMP: brew install libomp). "
            "Prefer: docker compose run --rm pipeline python -m src.model. "
            f"Original error: {exc}"
        ) from exc
    return XGBClassifier


def make_classifier(y: np.ndarray, config: ModelConfig) -> Any:
    """Build an XGBoost classifier configured for binary or multiclass y."""
    classes = np.unique(y)
    n_classes = int(classes.size)
    params: dict[str, Any] = {
        "n_estimators": config.n_estimators,
        "max_depth": config.max_depth,
        "learning_rate": config.learning_rate,
        "tree_method": "hist",
        "n_jobs": config.threads,
        "random_state": config.random_state,
        "verbosity": 0,
        "eval_metric": "logloss" if n_classes == 2 else "mlogloss",
    }
    if n_classes == 2:
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        if n_pos > 0:
            params["scale_pos_weight"] = float(n_neg) / float(n_pos)
        params["objective"] = "binary:logistic"
    else:
        params["objective"] = "multi:softprob"
        params["num_class"] = n_classes
    classifier_cls = _xgb_classifier()
    return classifier_cls(**params)


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if np.isnan(number) or np.isinf(number):
            return None
        return number
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    *,
    n_classes: int,
) -> dict[str, Any]:
    """Compute OOF classification metrics, using ``null`` JSON for undefined AUC."""
    metrics: dict[str, Any] = {
        "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if n_classes == 2:
        metrics["precision"] = float(precision_score(y_true, y_pred, average="binary", zero_division=0))
        metrics["recall"] = float(recall_score(y_true, y_pred, average="binary", zero_division=0))
        scores = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
        except ValueError:
            metrics["roc_auc"] = float("nan")
    else:
        metrics["precision"] = metrics["precision_macro"]
        metrics["recall"] = metrics["recall_macro"]
        try:
            metrics["roc_auc"] = float(
                roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
            )
        except ValueError:
            metrics["roc_auc"] = float("nan")
    return {key: _json_safe(val) for key, val in metrics.items()}


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    destination: Path,
    title: str = "Out-of-fold confusion matrix",
) -> None:
    """Write a confusion-matrix heatmap PNG."""
    labels = list(range(len(class_names)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=labels,
        yticks=labels,
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    thresh = float(matrix.max()) / 2.0 if matrix.size else 0.0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col,
                row,
                str(int(matrix[row, col])),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > thresh else "black",
            )
    fig.tight_layout()
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=150)
    except OSError as exc:
        raise ModelError(f"Failed to write {destination}: {exc}") from exc
    finally:
        plt.close(fig)


def stratified_oof_predict(
    X: csr_matrix | np.ndarray,
    y: np.ndarray,
    config: ModelConfig,
    n_splits: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return out-of-fold labels and class probabilities."""
    n_classes = int(np.unique(y).size)
    oof_pred = np.zeros(y.shape[0], dtype=np.int32)
    oof_proba = np.zeros((y.shape[0], n_classes), dtype=np.float64)
    splitter = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=config.random_state
    )
    for fold, (train_idx, test_idx) in enumerate(splitter.split(np.zeros(y.shape[0]), y), start=1):
        log_event(
            LOGGER,
            logging.INFO,
            "Fitting CV fold",
            fold=fold,
            n_folds=n_splits,
            n_train=int(train_idx.size),
            n_test=int(test_idx.size),
        )
        clf = make_classifier(y[train_idx], config)
        try:
            clf.fit(X[train_idx], y[train_idx])
            proba = np.asarray(clf.predict_proba(X[test_idx]))
            pred = np.asarray(clf.predict(X[test_idx]), dtype=np.int32)
        except Exception as exc:  # noqa: BLE001 — fold-level guard
            raise ModelError(f"XGBoost failed in fold {fold}: {exc}") from exc
        if proba.ndim != 2 or proba.shape[1] != n_classes:
            raise ModelError(
                f"Unexpected predict_proba shape {proba.shape} in fold {fold}; expected (*, {n_classes})"
            )
        oof_pred[test_idx] = pred
        oof_proba[test_idx] = proba
        log_event(LOGGER, logging.INFO, "Finished CV fold", fold=fold, n_test=int(test_idx.size))
    return oof_pred, oof_proba


def write_training_artifacts(
    *,
    out_dir: Path,
    antibiotic: str,
    genome_ids: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    metrics: dict[str, Any],
    index_to_class: dict[int, str],
    classifier: Any,
    n_splits: int,
    n_features: int,
    n_features_original: int,
    selected_columns: np.ndarray,
    manifest: dict[str, Any],
) -> dict[str, Path]:
    """Persist metrics, OOF predictions, confusion matrix, and the full-data model."""
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    slug = slugify_antibiotic(antibiotic)
    class_names = [index_to_class[i] for i in sorted(index_to_class)]
    paths = {
        "metrics": out_dir / f"metrics_{slug}.json",
        "predictions": out_dir / f"cv_predictions_{slug}.csv",
        "confusion_matrix": out_dir / f"confusion_matrix_{slug}.png",
        "label_map": out_dir / f"label_map_{slug}.json",
        "model": models_dir / f"xgb_{slug}.json",
        "selected_columns": out_dir / f"selected_feature_indices_{slug}.npy",
    }
    payload = {
        "antibiotic": canonicalize_antibiotic(antibiotic),
        "n_samples": int(y_true.size),
        "n_features": int(n_features),
        "n_features_original": int(n_features_original),
        "n_splits": n_splits,
        "class_counts": {
            index_to_class[i]: int((y_true == i).sum()) for i in sorted(index_to_class)
        },
        "label_map": {str(i): name for i, name in index_to_class.items()},
        "k": manifest.get("k"),
        "metrics": metrics,
        "note": (
            "n_samples << n_features; OOF metrics on this verification cohort "
            "are expected to be noisy and may overfit."
        ),
    }
    try:
        paths["metrics"].write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        paths["label_map"].write_text(
            json.dumps(
                {
                    "antibiotic": canonicalize_antibiotic(antibiotic),
                    "index_to_class": {str(i): n for i, n in index_to_class.items()},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        pred_frame = pd.DataFrame(
            {
                "genome_id": genome_ids,
                "y_true": y_true,
                "y_pred": y_pred,
                "y_true_label": [index_to_class[int(v)] for v in y_true],
                "y_pred_label": [index_to_class[int(v)] for v in y_pred],
            }
        )
        for class_index, name in index_to_class.items():
            pred_frame[f"prob_{name}"] = y_proba[:, class_index]
        pred_frame.to_csv(paths["predictions"], index=False)
        classifier.save_model(str(paths["model"]))
        np.save(paths["selected_columns"], selected_columns)
    except OSError as exc:
        raise ModelError(f"Failed to write training artifacts under {out_dir}: {exc}") from exc
    plot_confusion_matrix(
        y_true,
        y_pred,
        class_names,
        paths["confusion_matrix"],
        title=f"Out-of-fold confusion matrix ({canonicalize_antibiotic(antibiotic)})",
    )
    log_event(
        LOGGER,
        logging.INFO,
        "Wrote training artifacts",
        metrics=str(paths["metrics"]),
        model=str(paths["model"]),
        confusion_matrix=str(paths["confusion_matrix"]),
    )
    return paths


def run_training(config: ModelConfig) -> TrainingSummary:
    """Align labels, run stratified CV, fit a final booster, and write artifacts."""
    if config.threads < 1:
        raise ModelError("threads must be >= 1")
    if config.n_estimators < 1:
        raise ModelError("n_estimators must be >= 1")

    labels, index_to_class, _counts = load_phenotype_labels(
        config.phenotypes_path, config.antibiotic
    )
    matrix, genome_ids, manifest = load_feature_matrix(config.matrix_path)
    X_sparse, y, aligned_ids = align_matrix_to_labels(matrix, genome_ids, labels)
    n_classes = int(np.unique(y).size)
    if n_classes < 2:
        raise ModelError(f"Need at least two classes after alignment for {config.antibiotic!r}")
    class_counts = {index_to_class[i]: int((y == i).sum()) for i in sorted(np.unique(y))}
    if min(class_counts.values()) < 2:
        raise ModelError(
            f"Each class needs >= 2 samples after alignment; counts={class_counts}"
        )

    n_splits = clamp_n_splits(config.n_splits, y)
    n_features_original = int(X_sparse.shape[1])
    selected = select_top_variance_columns(X_sparse, config.max_features)
    if config.max_features <= 0 or selected.size >= n_features_original:
        log_event(
            LOGGER,
            logging.WARNING,
            "No feature cap; dense conversion of the full k-mer matrix may OOM",
            n_features=n_features_original,
        )
        X = prepare_design_matrix(X_sparse)
    else:
        log_event(
            LOGGER,
            logging.INFO,
            "Extracting selected k-mers into a dense design matrix",
            n_selected=int(selected.size),
        )
        X = extract_columns_dense(X_sparse, selected)
        X_sparse = csr_matrix(X)
    log_event(
        LOGGER,
        logging.INFO,
        "Starting stratified CV",
        antibiotic=config.antibiotic,
        n_splits=n_splits,
        n_samples=int(y.size),
        n_features=int(X.shape[1]),
        n_features_original=n_features_original,
        class_counts=class_counts,
    )
    oof_pred, oof_proba = stratified_oof_predict(X, y, config, n_splits)
    metrics = compute_metrics(y, oof_pred, oof_proba, n_classes=n_classes)
    log_event(LOGGER, logging.INFO, "OOF metrics", **{k: metrics[k] for k in metrics})

    final_clf = make_classifier(y, config)
    try:
        final_clf.fit(X, y)
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"Final XGBoost fit failed: {exc}") from exc

    paths = write_training_artifacts(
        out_dir=config.out_dir,
        antibiotic=config.antibiotic,
        genome_ids=aligned_ids,
        y_true=y,
        y_pred=oof_pred,
        y_proba=oof_proba,
        metrics=metrics,
        index_to_class=index_to_class,
        classifier=final_clf,
        n_splits=n_splits,
        n_features=int(X_sparse.shape[1]),
        n_features_original=n_features_original,
        selected_columns=selected,
        manifest=manifest,
    )
    return TrainingSummary(
        antibiotic=config.antibiotic,
        n_samples=int(y.size),
        n_features=int(X_sparse.shape[1]),
        n_splits=n_splits,
        metrics=metrics,
        model_path=paths["model"],
    )


def parse_args(argv: list[str] | None = None) -> ModelConfig:
    """Parse CLI arguments into a :class:`ModelConfig`."""
    parser = argparse.ArgumentParser(
        description="Train an XGBoost AMR classifier with stratified cross-validation."
    )
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--phenotypes", type=Path, default=DEFAULT_PHENOTYPES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--antibiotic", default=DEFAULT_ANTIBIOTIC)
    parser.add_argument("--n-splits", type=int, default=DEFAULT_N_SPLITS)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--n-estimators", type=int, default=DEFAULT_N_ESTIMATORS)
    parser.add_argument(
        "--max-features",
        type=int,
        default=DEFAULT_MAX_FEATURES,
        help="Keep this many highest-variance k-mers (0 = all). Default 20000 avoids OOM.",
    )
    args = parser.parse_args(argv)
    if args.n_splits < 2:
        parser.error("--n-splits must be >= 2")
    if args.threads < 1:
        parser.error("--threads must be >= 1")
    if args.n_estimators < 1:
        parser.error("--n-estimators must be >= 1")
    if args.max_features < 0:
        parser.error("--max-features must be >= 0")
    return ModelConfig(
        matrix_path=args.matrix,
        phenotypes_path=args.phenotypes,
        out_dir=args.out_dir,
        antibiotic=args.antibiotic.strip(),
        n_splits=args.n_splits,
        threads=args.threads,
        random_state=args.random_state,
        n_estimators=args.n_estimators,
        max_features=args.max_features,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m src.model``."""
    configure_logging("INFO")
    try:
        config = parse_args(argv)
        summary = run_training(config)
        log_event(
            LOGGER,
            logging.INFO,
            "Training complete",
            antibiotic=summary.antibiotic,
            n_samples=summary.n_samples,
            n_features=summary.n_features,
            n_splits=summary.n_splits,
            model=str(summary.model_path),
        )
    except KeyboardInterrupt:
        log_event(LOGGER, logging.WARNING, "Interrupted during training")
        return 130
    except ModelError as exc:
        log_event(LOGGER, logging.ERROR, "Training failed", error=str(exc))
        return 1
    except Exception as exc:  # noqa: BLE001 — top-level CLI guard
        LOGGER.exception("Unexpected training failure: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
