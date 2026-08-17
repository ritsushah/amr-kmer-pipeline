"""TreeSHAP attribution for XGBoost AMR k-mer models."""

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

from .logging_utils import configure_logging, get_logger, log_event
from .model import (
    ModelError,
    align_matrix_to_labels,
    extract_columns_dense,
    load_feature_matrix,
    load_phenotype_labels,
    slugify_antibiotic,
)

LOGGER = get_logger(__name__)

DEFAULT_MATRIX = Path("data/processed/kmer_matrix.npz")
DEFAULT_PHENOTYPES = Path("data/raw/phenotypes.csv")
DEFAULT_OUT_DIR = Path("data/outputs")
DEFAULT_VOCAB_PARQUET = Path("data/processed/kmer_vocab.parquet")
DEFAULT_VOCAB_CSV = Path("data/processed/kmer_vocab.csv")
DEFAULT_ANTIBIOTIC = "isoniazid"
DEFAULT_TOP_N = 50


class InterpretError(Exception):
    """Raised when SHAP interpretation cannot proceed."""


@dataclass(frozen=True)
class InterpretConfig:
    """User-facing TreeSHAP options."""

    matrix_path: Path = DEFAULT_MATRIX
    phenotypes_path: Path = DEFAULT_PHENOTYPES
    out_dir: Path = DEFAULT_OUT_DIR
    vocab_path: Path | None = None
    antibiotic: str = DEFAULT_ANTIBIOTIC
    top_n: int = DEFAULT_TOP_N


def _load_xgboost_model(path: Path) -> Any:
    try:
        from xgboost import XGBClassifier
    except Exception as exc:  # noqa: BLE001 — missing libomp on some macOS hosts
        raise InterpretError(
            "xgboost could not be imported (often missing OpenMP: brew install libomp). "
            "Prefer: docker compose run --rm pipeline python -m src.interpret. "
            f"Original error: {exc}"
        ) from exc
    if not path.is_file():
        raise InterpretError(f"Missing XGBoost model: {path}")
    classifier = XGBClassifier()
    try:
        classifier.load_model(str(path))
    except Exception as exc:  # noqa: BLE001
        raise InterpretError(f"Failed to load XGBoost model {path}: {exc}") from exc
    return classifier


def _tree_explainer(model: Any) -> Any:
    try:
        import shap
    except Exception as exc:  # noqa: BLE001
        raise InterpretError(
            "shap could not be imported. Install shap or run inside Docker. "
            f"Original error: {exc}"
        ) from exc
    try:
        return shap.TreeExplainer(model)
    except Exception as exc:  # noqa: BLE001
        raise InterpretError(f"TreeExplainer failed: {exc}") from exc


def unpack_shap_values(raw: Any, n_samples: int, n_features: int) -> np.ndarray:
    """Return an ``(n_samples, n_features)`` array for the positive (Resistant) class."""
    values: Any = raw.values if hasattr(raw, "values") else raw
    if isinstance(values, list):
        if not values:
            raise InterpretError("TreeSHAP returned an empty list")
        values = values[-1]
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 3:
        array = array[:, :, -1]
    if array.ndim != 2:
        raise InterpretError(f"Unexpected SHAP value ndim={array.ndim}")
    if array.shape != (n_samples, n_features):
        raise InterpretError(
            f"SHAP values shape {array.shape} != ({n_samples}, {n_features})"
        )
    return array


def load_selected_indices(path: Path) -> np.ndarray:
    """Load Phase 3 column indices into the full k-mer matrix."""
    if not path.is_file():
        raise InterpretError(f"Missing selected feature indices: {path}")
    try:
        indices = np.load(path)
    except OSError as exc:
        raise InterpretError(f"Cannot read {path}: {exc}") from exc
    if indices.ndim != 1 or indices.size == 0:
        raise InterpretError(f"{path} must be a non-empty 1-D integer array")
    return np.asarray(indices, dtype=np.int64)


def load_vocab_rows(vocab_path: Path, columns: np.ndarray) -> pd.DataFrame:
    """Return vocab rows for original matrix column indices (iloc order)."""
    if not vocab_path.is_file():
        raise InterpretError(f"Missing k-mer vocabulary: {vocab_path}")
    try:
        if vocab_path.suffix.lower() == ".parquet":
            frame = pd.read_parquet(vocab_path)
        else:
            frame = pd.read_csv(vocab_path)
    except Exception as exc:  # noqa: BLE001
        raise InterpretError(f"Cannot read vocabulary {vocab_path}: {exc}") from exc
    required = {"kmer", "kmer_uint64"}
    missing = required - set(frame.columns)
    if missing:
        raise InterpretError(f"Vocabulary missing columns {sorted(missing)}")
    max_index = int(columns.max()) if columns.size else -1
    if max_index >= len(frame):
        raise InterpretError(
            f"Selected column {max_index} is out of range for vocab with {len(frame)} rows"
        )
    subset = frame.iloc[columns].reset_index(drop=True)
    subset.insert(0, "matrix_column", columns)
    return subset


def rank_kmers(
    shap_matrix: np.ndarray,
    vocab: pd.DataFrame,
    top_n: int,
) -> pd.DataFrame:
    """Rank k-mers by mean |SHAP| and return the top ``top_n`` rows."""
    if top_n < 1:
        raise InterpretError("top_n must be >= 1")
    if shap_matrix.shape[1] != len(vocab):
        raise InterpretError(
            f"SHAP feature axis {shap_matrix.shape[1]} != vocab rows {len(vocab)}"
        )
    mean_signed = shap_matrix.mean(axis=0)
    mean_abs = np.abs(shap_matrix).mean(axis=0)
    ranked = vocab.copy()
    ranked["mean_shap"] = mean_signed
    ranked["mean_abs_shap"] = mean_abs
    ranked = ranked.sort_values("mean_abs_shap", ascending=False, kind="mergesort")
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    return ranked.head(top_n).reset_index(drop=True)


def plot_shap_bar(top: pd.DataFrame, destination: Path, antibiotic: str) -> None:
    """Write a horizontal bar chart of mean |SHAP| for the top k-mers."""
    if top.empty:
        raise InterpretError("No k-mers to plot")
    labels = top["kmer"].astype(str).tolist()
    scores = top["mean_abs_shap"].to_numpy(dtype=np.float64)
    fig_height = max(6.0, 0.28 * len(top) + 1.5)
    fig, ax = plt.subplots(figsize=(10.0, fig_height))
    y_pos = np.arange(len(top))
    ax.barh(y_pos, scores[::-1], color="#2a6f97")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels[::-1], fontsize=7, family="monospace")
    ax.set_xlabel("mean |SHAP|")
    ax.set_title(f"Top {len(top)} k-mers by TreeSHAP ({antibiotic})")
    fig.tight_layout()
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=150)
    except OSError as exc:
        raise InterpretError(f"Failed to write {destination}: {exc}") from exc
    finally:
        plt.close(fig)


def rebuild_design_matrix(
    config: InterpretConfig,
    selected: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """Rebuild the Phase 3 dense matrix (same genomes and selected columns)."""
    try:
        labels, _index_to_class, _counts = load_phenotype_labels(
            config.phenotypes_path, config.antibiotic
        )
        matrix, genome_ids, _manifest = load_feature_matrix(config.matrix_path)
        aligned, _y, kept_ids = align_matrix_to_labels(matrix, genome_ids, labels)
    except ModelError as exc:
        raise InterpretError(str(exc)) from exc
    log_event(
        LOGGER,
        logging.INFO,
        "Extracting selected columns for SHAP",
        n_samples=len(kept_ids),
        n_selected=int(selected.size),
    )
    design = extract_columns_dense(aligned, selected)
    if design.shape != (len(kept_ids), int(selected.size)):
        raise InterpretError(
            f"Design matrix shape {design.shape} != ({len(kept_ids)}, {int(selected.size)})"
        )
    return design, kept_ids


def run_interpretation(config: InterpretConfig) -> Path:
    """Compute TreeSHAP, write the top-N k-mer table and bar plot."""
    if config.top_n < 1:
        raise InterpretError("top_n must be >= 1")
    slug = slugify_antibiotic(config.antibiotic)
    out_dir = config.out_dir
    model_path = out_dir / "models" / f"xgb_{slug}.json"
    selected_path = out_dir / f"selected_feature_indices_{slug}.npy"
    if not selected_path.is_file():
        selected_path = out_dir / "selected_feature_indices.npy"
    vocab_path = config.vocab_path
    if vocab_path is None:
        vocab_path = DEFAULT_VOCAB_PARQUET if DEFAULT_VOCAB_PARQUET.is_file() else DEFAULT_VOCAB_CSV

    selected = load_selected_indices(selected_path)
    vocab = load_vocab_rows(vocab_path, selected)
    design, genome_ids = rebuild_design_matrix(config, selected)
    model = _load_xgboost_model(model_path)
    explainer = _tree_explainer(model)
    log_event(
        LOGGER,
        logging.INFO,
        "Computing TreeSHAP values",
        n_samples=design.shape[0],
        n_features=design.shape[1],
        antibiotic=config.antibiotic,
    )
    try:
        if hasattr(explainer, "shap_values"):
            raw = explainer.shap_values(design)
        else:
            raw = explainer(design)
    except Exception as exc:  # noqa: BLE001
        raise InterpretError(f"shap_values failed: {exc}") from exc
    shap_matrix = unpack_shap_values(raw, design.shape[0], design.shape[1])
    top = rank_kmers(shap_matrix, vocab, config.top_n)
    csv_path = out_dir / f"shap_top{config.top_n}_{slug}.csv"
    plot_path = out_dir / f"shap_summary_{slug}.png"
    npz_path = out_dir / f"shap_values_{slug}.npz"
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        top.to_csv(csv_path, index=False)
        np.savez_compressed(
            npz_path,
            shap_values=shap_matrix,
            genome_ids=np.asarray(genome_ids, dtype=object),
            selected_columns=selected,
        )
    except OSError as exc:
        raise InterpretError(f"Failed to write SHAP artifacts: {exc}") from exc
    plot_shap_bar(top, plot_path, config.antibiotic)
    log_event(
        LOGGER,
        logging.INFO,
        "Wrote SHAP artifacts",
        table=str(csv_path),
        plot=str(plot_path),
        values=str(npz_path),
        top_kmer=str(top.iloc[0]["kmer"]) if not top.empty else None,
        note="n=20 POC; top k-mers are illustrative, not confirmed AMR markers",
    )
    return csv_path


def parse_args(argv: list[str] | None = None) -> InterpretConfig:
    """Parse CLI arguments into an :class:`InterpretConfig`."""
    parser = argparse.ArgumentParser(
        description="Rank k-mers by TreeSHAP values from a trained XGBoost AMR model."
    )
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--phenotypes", type=Path, default=DEFAULT_PHENOTYPES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--vocab", type=Path, default=None, help="kmer_vocab.parquet or .csv")
    parser.add_argument("--antibiotic", default=DEFAULT_ANTIBIOTIC)
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    args = parser.parse_args(argv)
    if args.top_n < 1:
        parser.error("--top-n must be >= 1")
    return InterpretConfig(
        matrix_path=args.matrix,
        phenotypes_path=args.phenotypes,
        out_dir=args.out_dir,
        vocab_path=args.vocab,
        antibiotic=args.antibiotic.strip(),
        top_n=args.top_n,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m src.interpret``."""
    configure_logging("INFO")
    try:
        config = parse_args(argv)
        run_interpretation(config)
    except KeyboardInterrupt:
        log_event(LOGGER, logging.WARNING, "Interrupted during SHAP interpretation")
        return 130
    except InterpretError as exc:
        log_event(LOGGER, logging.ERROR, "Interpretation failed", error=str(exc))
        return 1
    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Unexpected interpretation failure: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
