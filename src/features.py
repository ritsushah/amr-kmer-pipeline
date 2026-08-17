"""Extract canonical k-mer features from genome FASTA files using KMC."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz, vstack

from .logging_utils import configure_logging, get_logger, log_event

LOGGER = get_logger(__name__)

DEFAULT_FASTA_DIR = Path("data/raw/fasta")
DEFAULT_OUT_DIR = Path("data/processed")
DEFAULT_K = 31
DEFAULT_MIN_COUNT = 1
DEFAULT_MIN_GENOMES = 1
DEFAULT_THREADS = 4
DEFAULT_MEMORY_GB = 4
MAX_KMER_K = 32
KMC_COUNTER_MAX = 1_000_000_000
BASE_TO_BITS: dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3, "a": 0, "c": 1, "g": 2, "t": 3}
BITS_TO_BASE = "ACGT"


class FeatureExtractionError(Exception):
    """Base error for k-mer feature extraction failures."""


class KMCNotFoundError(FeatureExtractionError):
    """Raised when ``kmc`` or ``kmc_tools`` is missing from PATH."""


@dataclass(frozen=True)
class FeatureConfig:
    """User-facing k-mer extraction options."""

    fasta_dir: Path = DEFAULT_FASTA_DIR
    out_dir: Path = DEFAULT_OUT_DIR
    k: int = DEFAULT_K
    min_count: int = DEFAULT_MIN_COUNT
    min_genomes: int = DEFAULT_MIN_GENOMES
    threads: int = DEFAULT_THREADS
    memory_gb: int = DEFAULT_MEMORY_GB
    max_genomes: int | None = None
    inspect_only: bool = False


@dataclass(frozen=True)
class FeatureSummary:
    """Counts and matrix statistics from a completed extraction run."""

    n_genomes: int
    n_kmers: int
    nnz: int
    n_dumps_created: int
    n_dumps_skipped: int
    n_dumps_failed: int
    csr_nbytes: int


def encode_kmer(kmer: str) -> int:
    """Pack an ACGT k-mer into a 2-bit-per-base integer (fits in uint64 for k<=32)."""
    if not kmer:
        raise ValueError("k-mer must be non-empty")
    value = 0
    for base in kmer:
        bits = BASE_TO_BITS.get(base)
        if bits is None:
            raise ValueError(f"Non-ACGT base in k-mer: {kmer!r}")
        value = (value << 2) | bits
    return value


def decode_kmer(code: int, k: int) -> str:
    """Decode a 2-bit-packed integer back to an ACGT k-mer of length ``k``."""
    if k < 1:
        raise ValueError("k must be >= 1")
    chars: list[str] = []
    remaining = int(code)
    for _ in range(k):
        chars.append(BITS_TO_BASE[remaining & 3])
        remaining >>= 2
    if remaining:
        raise ValueError(f"Integer {code} has leftover bits for k={k}")
    return "".join(reversed(chars))


def kmc_count_argv(
    fasta: Path,
    db_prefix: Path,
    tmp_dir: Path,
    *,
    k: int,
    min_count: int,
    threads: int,
    memory_gb: int,
) -> list[str]:
    """Return the argv for a canonical KMC count (no ``-b``)."""
    return [
        "kmc",
        f"-k{k}",
        "-fm",
        f"-ci{min_count}",
        f"-cs{KMC_COUNTER_MAX}",
        f"-t{threads}",
        f"-m{memory_gb}",
        str(fasta),
        str(db_prefix),
        str(tmp_dir),
    ]


def kmc_dump_argv(db_prefix: Path, dump_path: Path) -> list[str]:
    """Return the argv for ``kmc_tools transform … dump``."""
    return ["kmc_tools", "transform", str(db_prefix), "dump", str(dump_path)]


def dump_is_usable(path: Path) -> bool:
    """Return True if ``path`` looks like a non-empty KMC dump."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with path.open("rt", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                return len(parts) == 2 and parts[0].isalpha() and parts[1].lstrip("+-").isdigit()
        return False
    except OSError as exc:
        LOGGER.warning("Could not validate KMC dump %s: %s", path, exc)
        return False


def parse_kmc_dump(path: Path, k: int) -> Iterator[tuple[str, int]]:
    """Yield ``(kmer, count)`` rows from a KMC dump file."""
    try:
        handle = path.open("rt", encoding="utf-8")
    except OSError as exc:
        raise FeatureExtractionError(f"Cannot read KMC dump {path}: {exc}") from exc
    with handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                raise FeatureExtractionError(
                    f"Malformed KMC dump {path} line {line_no}: {line!r}"
                )
            kmer, count_text = parts
            if len(kmer) != k:
                raise FeatureExtractionError(
                    f"k-mer length {len(kmer)} != k={k} in {path} line {line_no}"
                )
            try:
                count = int(count_text)
            except ValueError as exc:
                raise FeatureExtractionError(
                    f"Non-integer count in {path} line {line_no}: {count_text!r}"
                ) from exc
            if count < 0:
                raise FeatureExtractionError(f"Negative count in {path} line {line_no}")
            yield kmer, count


def discover_fasta_files(fasta_dir: Path, max_genomes: int | None = None) -> list[Path]:
    """Return sorted ``*.fna`` paths, optionally capped."""
    if not fasta_dir.is_dir():
        raise FeatureExtractionError(f"FASTA directory does not exist: {fasta_dir}")
    files = sorted(path for path in fasta_dir.glob("*.fna") if path.is_file())
    if not files:
        raise FeatureExtractionError(f"No .fna files found in {fasta_dir}")
    if max_genomes is not None:
        files = files[:max_genomes]
    return files


def require_kmc() -> tuple[str, str]:
    """Return resolved ``kmc`` and ``kmc_tools`` paths or raise."""
    kmc_path = shutil.which("kmc")
    tools_path = shutil.which("kmc_tools")
    if kmc_path is None or tools_path is None:
        raise KMCNotFoundError(
            "kmc and kmc_tools must be on PATH. Install via Bioconda "
            "(environment.yml) or run: docker compose run --rm pipeline python -m src.features"
        )
    probe = probe_kmc_version() or ""
    if "GLIBCXX" in probe:
        raise KMCNotFoundError(
            "KMC cannot load libstdc++ (GLIBCXX ABI mismatch). Rebuild the "
            "container so conda-forge libstdc++ is shipped with KMC: "
            "docker compose build --no-cache && docker compose run --rm pipeline python -m src.features --k 31"
        )
    return kmc_path, tools_path


def probe_kmc_version() -> str | None:
    """Best-effort KMC version string from ``kmc`` stderr/stdout."""
    try:
        completed = subprocess.run(
            ["kmc"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    text = (completed.stderr or "") + "\n" + (completed.stdout or "")
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:200]
    return None


def run_command(argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run ``argv`` without a shell; raise on missing binary or non-zero exit."""
    log_event(LOGGER, logging.INFO, "Running subprocess", argv=" ".join(argv))
    try:
        completed = subprocess.run(
            list(argv),
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise KMCNotFoundError(f"Executable not found: {argv[0]}") from exc
    except OSError as exc:
        raise FeatureExtractionError(f"Failed to execute {argv[0]}: {exc}") from exc
    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()[:2000]
        stdout = (completed.stdout or "").strip()[:500]
        raise FeatureExtractionError(
            f"Command failed (exit {completed.returncode}): {' '.join(argv)}\n"
            f"stderr: {stderr}\nstdout: {stdout}"
        )
    return completed


def kmc_paths_for(out_dir: Path, genome_id: str) -> tuple[Path, Path, Path]:
    """Return ``(work_dir, db_prefix, dump_path)`` for a genome."""
    work_dir = out_dir / "kmc" / genome_id
    db_prefix = work_dir / "kmers"
    dump_path = work_dir / "kmers.dump.txt"
    return work_dir, db_prefix, dump_path


def run_kmc_for_genome(
    fasta: Path,
    out_dir: Path,
    *,
    k: int,
    min_count: int,
    threads: int,
    memory_gb: int,
    runner: Any = run_command,
) -> tuple[Path, bool]:
    """Count and dump k-mers for one FASTA. Returns ``(dump_path, skipped)``."""
    genome_id = fasta.stem
    work_dir, db_prefix, dump_path = kmc_paths_for(out_dir, genome_id)
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = work_dir / "tmp"
        tmp_dir.mkdir(exist_ok=True)
    except OSError as exc:
        raise FeatureExtractionError(f"Cannot create KMC work dir {work_dir}: {exc}") from exc

    if dump_is_usable(dump_path):
        log_event(
            LOGGER,
            logging.INFO,
            "Skipping existing KMC dump",
            genome_id=genome_id,
            path=str(dump_path),
        )
        return dump_path, True

    count_cmd = kmc_count_argv(
        fasta,
        db_prefix,
        tmp_dir,
        k=k,
        min_count=min_count,
        threads=threads,
        memory_gb=memory_gb,
    )
    dump_cmd = kmc_dump_argv(db_prefix, dump_path)
    try:
        runner(count_cmd)
        runner(dump_cmd)
    except FeatureExtractionError:
        LOGGER.exception("KMC failed for genome %s", genome_id)
        raise
    if not dump_is_usable(dump_path):
        raise FeatureExtractionError(f"KMC dump missing or invalid after run: {dump_path}")
    return dump_path, False


def _document_frequencies(
    dumps: Sequence[tuple[str, Path]],
    k: int,
) -> dict[int, int]:
    df: dict[int, int] = {}
    for genome_id, dump_path in dumps:
        seen: set[int] = set()
        n_rows = 0
        try:
            for kmer, _count in parse_kmc_dump(dump_path, k):
                n_rows += 1
                try:
                    code = encode_kmer(kmer)
                except ValueError as exc:
                    raise FeatureExtractionError(
                        f"Invalid k-mer in {dump_path} ({genome_id}): {exc}"
                    ) from exc
                if code in seen:
                    continue
                seen.add(code)
                df[code] = df.get(code, 0) + 1
        except FeatureExtractionError:
            raise
        log_event(
            LOGGER,
            logging.INFO,
            "Scanned KMC dump",
            genome_id=genome_id,
            rows=n_rows,
            unique=len(seen),
        )
    return df


def build_csr_from_dumps(
    dumps: Sequence[tuple[str, Path]],
    k: int,
    min_genomes: int,
) -> tuple[csr_matrix, list[str], np.ndarray, np.ndarray]:
    """Build a genomes × k-mers CSR count matrix from KMC dump files.

    Returns ``(matrix, genome_ids, vocab_uint64, n_genomes_per_kmer)``.
    """
    if not dumps:
        raise FeatureExtractionError("No KMC dumps to assemble into a matrix")
    if min_genomes < 1:
        raise FeatureExtractionError("min_genomes must be >= 1")

    log_event(LOGGER, logging.INFO, "Pass 1: k-mer document frequencies", n_dumps=len(dumps))
    df = _document_frequencies(dumps, k)
    vocab_codes = sorted(code for code, support in df.items() if support >= min_genomes)
    if not vocab_codes:
        raise FeatureExtractionError(
            f"No k-mers present in at least {min_genomes} genome(s)"
        )
    col_index = {code: idx for idx, code in enumerate(vocab_codes)}
    n_kmers = len(vocab_codes)
    log_event(
        LOGGER,
        logging.INFO,
        "Vocab after min-genomes filter",
        n_kmers=n_kmers,
        min_genomes=min_genomes,
        raw_unique=len(df),
    )

    log_event(LOGGER, logging.INFO, "Pass 2: filling CSR rows")
    rows: list[csr_matrix] = []
    genome_ids: list[str] = []
    for genome_id, dump_path in dumps:
        cols: list[int] = []
        data: list[int] = []
        for kmer, count in parse_kmc_dump(dump_path, k):
            code = encode_kmer(kmer)
            column = col_index.get(code)
            if column is None:
                continue
            cols.append(column)
            data.append(count)
        n_nz = len(cols)
        row = csr_matrix(
            (np.asarray(data, dtype=np.uint32), (np.zeros(n_nz, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
            shape=(1, n_kmers),
            dtype=np.uint32,
        )
        rows.append(row)
        genome_ids.append(genome_id)
        log_event(LOGGER, logging.INFO, "Built sparse row", genome_id=genome_id, nnz=int(row.nnz))

    matrix = vstack(rows, format="csr")
    vocab = np.asarray(vocab_codes, dtype=np.uint64)
    n_genomes_per_kmer = np.asarray([df[code] for code in vocab_codes], dtype=np.int32)
    return matrix, genome_ids, vocab, n_genomes_per_kmer


def csr_nbytes(matrix: csr_matrix) -> int:
    """Approximate in-memory bytes of CSR arrays."""
    return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)


def write_vocab_table(
    vocab: np.ndarray,
    n_genomes_per_kmer: np.ndarray,
    k: int,
    out_dir: Path,
) -> tuple[Path, Path | None]:
    """Write k-mer vocabulary as CSV plus Parquet when possible."""
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise FeatureExtractionError("pandas is required to write the k-mer vocabulary") from exc

    decoded = [decode_kmer(int(code), k) for code in vocab]
    frame = pd.DataFrame(
        {
            "kmer_uint64": vocab.astype("uint64", copy=False),
            "kmer": decoded,
            "n_genomes": n_genomes_per_kmer,
        }
    )
    csv_path = out_dir / "kmer_vocab.csv"
    parquet_path = out_dir / "kmer_vocab.parquet"
    frame.to_csv(csv_path, index=False)
    written_parquet: Path | None
    try:
        frame.to_parquet(parquet_path, index=False)
        written_parquet = parquet_path
    except Exception as exc:  # noqa: BLE001 — parquet engine is optional
        written_parquet = None
        log_event(
            LOGGER,
            logging.WARNING,
            "Parquet vocab export skipped",
            error=str(exc),
        )
    return csv_path, written_parquet


def write_feature_artifacts(
    matrix: csr_matrix,
    genome_ids: list[str],
    vocab: np.ndarray,
    n_genomes_per_kmer: np.ndarray,
    config: FeatureConfig,
    *,
    kmc_version: str | None,
    n_dumps_created: int,
    n_dumps_skipped: int,
    n_dumps_failed: int,
) -> dict[str, Any]:
    """Persist CSR matrix, vocabulary, and a JSON manifest."""
    out_dir = config.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = out_dir / "kmer_matrix.npz"
    save_npz(matrix_path, matrix)
    csv_path, parquet_path = write_vocab_table(vocab, n_genomes_per_kmer, config.k, out_dir)
    nbytes = csr_nbytes(matrix)
    n_genomes, n_kmers = matrix.shape
    density = float(matrix.nnz) / float(n_genomes * n_kmers) if n_genomes * n_kmers else 0.0
    manifest: dict[str, Any] = {
        "k": config.k,
        "canonical": True,
        "min_count": config.min_count,
        "min_genomes": config.min_genomes,
        "n_genomes": int(n_genomes),
        "n_kmers": int(n_kmers),
        "nnz": int(matrix.nnz),
        "density": density,
        "csr_nbytes": nbytes,
        "csr_mib": round(nbytes / (1024 * 1024), 3),
        "estimated_vocab_mib": round((n_kmers * (config.k + 8)) / (1024 * 1024), 3),
        "shape": [int(n_genomes), int(n_kmers)],
        "genome_ids": genome_ids,
        "matrix_path": str(matrix_path),
        "vocab_csv": str(csv_path),
        "vocab_parquet": str(parquet_path) if parquet_path else None,
        "kmc_version": kmc_version,
        "n_dumps_created": n_dumps_created,
        "n_dumps_skipped": n_dumps_skipped,
        "n_dumps_failed": n_dumps_failed,
    }
    manifest_path = out_dir / "feature_manifest.json"
    try:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        raise FeatureExtractionError(f"Failed to write manifest {manifest_path}: {exc}") from exc
    log_event(
        LOGGER,
        logging.INFO,
        "Wrote feature artifacts",
        matrix=str(matrix_path),
        shape=f"{n_genomes}x{n_kmers}",
        nnz=int(matrix.nnz),
        csr_mib=manifest["csr_mib"],
    )
    return manifest


def inspect_matrix(processed_dir: Path | str) -> dict[str, Any]:
    """Load artifacts and log shape / nnz / approximate RAM."""
    directory = Path(processed_dir)
    matrix_path = directory / "kmer_matrix.npz"
    manifest_path = directory / "feature_manifest.json"
    if not matrix_path.is_file():
        raise FeatureExtractionError(f"Missing matrix: {matrix_path}")
    try:
        matrix = load_npz(matrix_path)
    except OSError as exc:
        raise FeatureExtractionError(f"Cannot load {matrix_path}: {exc}") from exc
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FeatureExtractionError(f"Cannot read {manifest_path}: {exc}") from exc
        if isinstance(loaded, dict):
            manifest = loaded
    nbytes = csr_nbytes(matrix)
    stats = {
        "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "nnz": int(matrix.nnz),
        "dtype": str(matrix.dtype),
        "csr_nbytes": nbytes,
        "csr_mib": round(nbytes / (1024 * 1024), 3),
        "density": float(matrix.nnz) / float(matrix.shape[0] * matrix.shape[1])
        if matrix.shape[0] * matrix.shape[1]
        else 0.0,
        "k": manifest.get("k"),
        "genome_ids": manifest.get("genome_ids"),
        "n_genomes_manifest": manifest.get("n_genomes"),
    }
    log_event(
        LOGGER,
        logging.INFO,
        "Feature matrix inspection",
        shape=f"{stats['shape'][0]}x{stats['shape'][1]}",
        nnz=stats["nnz"],
        csr_mib=stats["csr_mib"],
        density=round(float(stats["density"]), 6),
        k=stats["k"],
    )
    return stats


def run_feature_extraction(
    config: FeatureConfig,
    *,
    runner: Any = run_command,
    require_binaries: bool = True,
) -> FeatureSummary:
    """Run KMC over FASTA files and write the sparse k-mer matrix."""
    if config.inspect_only:
        inspect_matrix(config.out_dir)
        matrix = load_npz(config.out_dir / "kmer_matrix.npz")
        return FeatureSummary(
            n_genomes=int(matrix.shape[0]),
            n_kmers=int(matrix.shape[1]),
            nnz=int(matrix.nnz),
            n_dumps_created=0,
            n_dumps_skipped=0,
            n_dumps_failed=0,
            csr_nbytes=csr_nbytes(matrix),
        )

    if not 1 <= config.k <= MAX_KMER_K:
        raise FeatureExtractionError(f"k must be in 1..{MAX_KMER_K} (uint64 packing)")
    if config.min_count < 1:
        raise FeatureExtractionError("min_count must be >= 1")
    if config.threads < 1:
        raise FeatureExtractionError("threads must be >= 1")
    if config.memory_gb < 1:
        raise FeatureExtractionError("memory_gb must be >= 1")

    fasta_files = discover_fasta_files(config.fasta_dir, config.max_genomes)
    kmc_version: str | None = None
    if require_binaries:
        require_kmc()
        kmc_version = probe_kmc_version()
        log_event(LOGGER, logging.INFO, "KMC binaries available", version=kmc_version)

    dumps: list[tuple[str, Path]] = []
    created = 0
    skipped = 0
    failed = 0
    for fasta in fasta_files:
        genome_id = fasta.stem
        try:
            dump_path, was_skipped = run_kmc_for_genome(
                fasta,
                config.out_dir,
                k=config.k,
                min_count=config.min_count,
                threads=config.threads,
                memory_gb=config.memory_gb,
                runner=runner,
            )
        except FeatureExtractionError as exc:
            failed += 1
            log_event(
                LOGGER,
                logging.ERROR,
                "KMC failed for genome",
                genome_id=genome_id,
                error=str(exc),
            )
            continue
        dumps.append((genome_id, dump_path))
        if was_skipped:
            skipped += 1
        else:
            created += 1

    if not dumps:
        raise FeatureExtractionError("No usable KMC dumps were produced")

    matrix, genome_ids, vocab, n_genomes_per_kmer = build_csr_from_dumps(
        dumps, config.k, config.min_genomes
    )
    manifest = write_feature_artifacts(
        matrix,
        genome_ids,
        vocab,
        n_genomes_per_kmer,
        config,
        kmc_version=kmc_version,
        n_dumps_created=created,
        n_dumps_skipped=skipped,
        n_dumps_failed=failed,
    )
    summary = FeatureSummary(
        n_genomes=int(manifest["n_genomes"]),
        n_kmers=int(manifest["n_kmers"]),
        nnz=int(manifest["nnz"]),
        n_dumps_created=created,
        n_dumps_skipped=skipped,
        n_dumps_failed=failed,
        csr_nbytes=int(manifest["csr_nbytes"]),
    )
    log_event(
        LOGGER,
        logging.INFO,
        "Feature extraction complete",
        n_genomes=summary.n_genomes,
        n_kmers=summary.n_kmers,
        nnz=summary.nnz,
        csr_mib=round(summary.csr_nbytes / (1024 * 1024), 3),
        dumps_created=created,
        dumps_skipped=skipped,
        dumps_failed=failed,
    )
    inspect_matrix(config.out_dir)
    return summary


def parse_args(argv: list[str] | None = None) -> FeatureConfig:
    """Parse CLI arguments into a :class:`FeatureConfig`."""
    parser = argparse.ArgumentParser(
        description="Extract canonical k-mers with KMC and write a sparse count matrix."
    )
    parser.add_argument("--fasta-dir", type=Path, default=DEFAULT_FASTA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="k-mer length (1-32)")
    parser.add_argument("--min-count", type=int, default=DEFAULT_MIN_COUNT, help="KMC -ci")
    parser.add_argument(
        "--min-genomes",
        type=int,
        default=DEFAULT_MIN_GENOMES,
        help="Drop k-mers seen in fewer than this many genomes",
    )
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="KMC -t")
    parser.add_argument("--memory-gb", type=int, default=DEFAULT_MEMORY_GB, help="KMC -m")
    parser.add_argument(
        "--max-genomes",
        type=int,
        default=None,
        help="Optional cap on FASTA files (sorted by name)",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Only load and log an existing matrix under --out-dir",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.k <= MAX_KMER_K:
        parser.error(f"--k must be in 1..{MAX_KMER_K}")
    if args.min_count < 1:
        parser.error("--min-count must be >= 1")
    if args.min_genomes < 1:
        parser.error("--min-genomes must be >= 1")
    if args.threads < 1:
        parser.error("--threads must be >= 1")
    if args.memory_gb < 1:
        parser.error("--memory-gb must be >= 1")
    if args.max_genomes is not None and args.max_genomes < 1:
        parser.error("--max-genomes must be >= 1")
    return FeatureConfig(
        fasta_dir=args.fasta_dir,
        out_dir=args.out_dir,
        k=args.k,
        min_count=args.min_count,
        min_genomes=args.min_genomes,
        threads=args.threads,
        memory_gb=args.memory_gb,
        max_genomes=args.max_genomes,
        inspect_only=bool(args.inspect),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m src.features``."""
    configure_logging("INFO")
    try:
        config = parse_args(argv)
        run_feature_extraction(config)
    except KeyboardInterrupt:
        log_event(
            LOGGER,
            logging.WARNING,
            "Interrupted; re-run the same command to resume completed KMC dumps",
        )
        return 130
    except FeatureExtractionError as exc:
        log_event(LOGGER, logging.ERROR, "Feature extraction failed", error=str(exc))
        return 1
    except Exception as exc:  # noqa: BLE001 — top-level CLI guard
        LOGGER.exception("Unexpected feature extraction failure: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
