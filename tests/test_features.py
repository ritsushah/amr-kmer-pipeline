"""Unit tests for KMC feature extraction (KMC subprocess mocked)."""

from __future__ import annotations

import json
from pathlib import Path
from subprocess import CompletedProcess
from typing import Any
from unittest.mock import MagicMock

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("pandas")

from src.features import (  # noqa: E402
    FeatureConfig,
    FeatureExtractionError,
    KMCNotFoundError,
    build_csr_from_dumps,
    decode_kmer,
    discover_fasta_files,
    dump_is_usable,
    encode_kmer,
    inspect_matrix,
    kmc_count_argv,
    kmc_dump_argv,
    parse_args,
    parse_kmc_dump,
    require_kmc,
    run_command,
    run_feature_extraction,
    run_kmc_for_genome,
)


def _write_dump(path: Path, rows: list[tuple[str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{kmer}\t{count}\n" for kmer, count in rows), encoding="utf-8")


def test_encode_decode_roundtrip() -> None:
    kmer = "ACGTACGTACGTACGTACGTACGTACGTA"
    assert len(kmer) == 29
    assert decode_kmer(encode_kmer(kmer), 29) == kmer
    k31 = "ACGTACGTACGTACGTACGTACGTACGTACG"
    assert len(k31) == 31
    assert decode_kmer(encode_kmer(k31), 31) == k31


def test_encode_rejects_non_acgt() -> None:
    with pytest.raises(ValueError, match="Non-ACGT"):
        encode_kmer("ACGN")


def test_kmc_count_argv_is_canonical_fasta() -> None:
    argv = kmc_count_argv(
        Path("g.fna"),
        Path("db"),
        Path("tmp"),
        k=31,
        min_count=1,
        threads=4,
        memory_gb=4,
    )
    assert argv[0] == "kmc"
    assert "-k31" in argv
    assert "-fm" in argv
    assert "-ci1" in argv
    assert "-t4" in argv
    assert "-m4" in argv
    assert "-b" not in argv
    assert argv[-3:] == ["g.fna", "db", "tmp"]


def test_kmc_dump_argv() -> None:
    argv = kmc_dump_argv(Path("db"), Path("out.txt"))
    assert argv == ["kmc_tools", "transform", "db", "dump", "out.txt"]


def test_parse_kmc_dump(tmp_path: Path) -> None:
    dump = tmp_path / "kmers.dump.txt"
    _write_dump(dump, [("AAA", 4), ("AAC", 1)])
    rows = list(parse_kmc_dump(dump, k=3))
    assert rows == [("AAA", 4), ("AAC", 1)]


def test_parse_kmc_dump_rejects_wrong_k(tmp_path: Path) -> None:
    dump = tmp_path / "kmers.dump.txt"
    _write_dump(dump, [("AAAA", 1)])
    with pytest.raises(FeatureExtractionError, match="k-mer length"):
        list(parse_kmc_dump(dump, k=3))


def test_dump_is_usable(tmp_path: Path) -> None:
    good = tmp_path / "good.txt"
    _write_dump(good, [("AAA", 1)])
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    junk = tmp_path / "junk.txt"
    junk.write_text("hello world\n", encoding="utf-8")
    assert dump_is_usable(good) is True
    assert dump_is_usable(empty) is False
    assert dump_is_usable(junk) is False


def test_discover_fasta_files(tmp_path: Path) -> None:
    (tmp_path / "b.fna").write_text(">b\nACGT\n", encoding="utf-8")
    (tmp_path / "a.fna").write_text(">a\nACGT\n", encoding="utf-8")
    files = discover_fasta_files(tmp_path, max_genomes=1)
    assert [path.name for path in files] == ["a.fna"]
    with pytest.raises(FeatureExtractionError, match="does not exist"):
        discover_fasta_files(tmp_path / "missing")


def test_build_csr_from_dumps_shape_and_counts(tmp_path: Path) -> None:
    d1 = tmp_path / "g1.dump"
    d2 = tmp_path / "g2.dump"
    _write_dump(d1, [("AAA", 5), ("AAC", 2)])
    _write_dump(d2, [("AAA", 1), ("AAG", 9)])
    matrix, genome_ids, vocab, n_genomes = build_csr_from_dumps(
        [("g1", d1), ("g2", d2)], k=3, min_genomes=1
    )
    assert genome_ids == ["g1", "g2"]
    assert matrix.shape == (2, 3)
    assert matrix.dtype == "uint32"
    decoded = [decode_kmer(int(code), 3) for code in vocab]
    aaa_col = decoded.index("AAA")
    aac_col = decoded.index("AAC")
    aag_col = decoded.index("AAG")
    dense = matrix.toarray()
    assert dense[0, aaa_col] == 5
    assert dense[0, aac_col] == 2
    assert dense[1, aaa_col] == 1
    assert dense[1, aag_col] == 9
    assert int(n_genomes[aaa_col]) == 2
    assert int(n_genomes[aac_col]) == 1


def test_build_csr_min_genomes_filters(tmp_path: Path) -> None:
    d1 = tmp_path / "g1.dump"
    d2 = tmp_path / "g2.dump"
    _write_dump(d1, [("AAA", 5), ("AAC", 2)])
    _write_dump(d2, [("AAA", 1), ("AAG", 9)])
    matrix, _ids, vocab, _df = build_csr_from_dumps(
        [("g1", d1), ("g2", d2)], k=3, min_genomes=2
    )
    assert matrix.shape == (2, 1)
    assert decode_kmer(int(vocab[0]), 3) == "AAA"


def test_run_kmc_skips_existing_dump(tmp_path: Path) -> None:
    fasta = tmp_path / "raw" / "111.1.fna"
    fasta.parent.mkdir()
    fasta.write_text(">g\nACGTACGTACGT\n", encoding="utf-8")
    dump = tmp_path / "kmc" / "111.1" / "kmers.dump.txt"
    _write_dump(dump, [("AAA", 1)])
    runner = MagicMock()
    path, skipped = run_kmc_for_genome(
        fasta,
        tmp_path,
        k=3,
        min_count=1,
        threads=1,
        memory_gb=1,
        runner=runner,
    )
    assert skipped is True
    assert path == dump
    runner.assert_not_called()


def test_run_kmc_invokes_count_then_dump(tmp_path: Path) -> None:
    fasta = tmp_path / "111.1.fna"
    fasta.write_text(">g\nACGT\n", encoding="utf-8")
    calls: list[list[str]] = []

    def runner(argv: list[str]) -> CompletedProcess[str]:
        calls.append(argv)
        if argv[0] == "kmc_tools":
            dump_path = Path(argv[-1])
            _write_dump(dump_path, [("AAA", 2)])
        return CompletedProcess(argv, 0, "", "")

    dump_path, skipped = run_kmc_for_genome(
        fasta,
        tmp_path,
        k=3,
        min_count=1,
        threads=2,
        memory_gb=1,
        runner=runner,
    )
    assert skipped is False
    assert dump_is_usable(dump_path)
    assert calls[0][0] == "kmc"
    assert "-k3" in calls[0]
    assert "-b" not in calls[0]
    assert calls[1][0] == "kmc_tools"


def test_run_command_raises_on_nonzero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "src.features.subprocess.run",
        lambda *args, **kwargs: CompletedProcess(["kmc"], 1, "", "boom"),
    )
    with pytest.raises(FeatureExtractionError, match="Command failed"):
        run_command(["kmc", "-k31"])


def test_run_command_missing_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_missing(*_args: Any, **_kwargs: Any) -> None:
        raise FileNotFoundError("kmc")

    monkeypatch.setattr("src.features.subprocess.run", raise_missing)
    with pytest.raises(KMCNotFoundError):
        run_command(["kmc"])


def test_require_kmc_rejects_glibcxx_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.features.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        "src.features.probe_kmc_version",
        lambda: "kmc: /lib/aarch64-linux-gnu/libstdc++.so.6: version `GLIBCXX_3.4.32' not found",
    )
    with pytest.raises(KMCNotFoundError, match="GLIBCXX"):
        require_kmc()


def test_run_feature_extraction_end_to_end_mocked(tmp_path: Path) -> None:
    fasta_dir = tmp_path / "fasta"
    fasta_dir.mkdir()
    (fasta_dir / "g1.fna").write_text(">g1\nACGT\n", encoding="utf-8")
    (fasta_dir / "g2.fna").write_text(">g2\nACGT\n", encoding="utf-8")
    out_dir = tmp_path / "processed"

    def runner(argv: list[str]) -> CompletedProcess[str]:
        if argv[0] == "kmc_tools":
            dump_path = Path(argv[-1])
            genome_id = dump_path.parent.name
            if genome_id == "g1":
                _write_dump(dump_path, [("AAA", 3), ("CCC", 1)])
            else:
                _write_dump(dump_path, [("AAA", 2)])
        return CompletedProcess(argv, 0, "", "")

    summary = run_feature_extraction(
        FeatureConfig(fasta_dir=fasta_dir, out_dir=out_dir, k=3, threads=1, memory_gb=1),
        runner=runner,
        require_binaries=False,
    )
    assert summary.n_genomes == 2
    assert summary.n_kmers == 2
    assert summary.nnz == 3
    assert (out_dir / "kmer_matrix.npz").is_file()
    assert (out_dir / "kmer_vocab.csv").is_file()
    manifest = json.loads((out_dir / "feature_manifest.json").read_text(encoding="utf-8"))
    assert manifest["shape"] == [2, 2]
    assert manifest["k"] == 3
    stats = inspect_matrix(out_dir)
    assert stats["shape"] == [2, 2]


def test_run_feature_extraction_continues_after_one_failure(tmp_path: Path) -> None:
    fasta_dir = tmp_path / "fasta"
    fasta_dir.mkdir()
    (fasta_dir / "bad.fna").write_text(">b\nACGT\n", encoding="utf-8")
    (fasta_dir / "ok.fna").write_text(">o\nACGT\n", encoding="utf-8")
    out_dir = tmp_path / "processed"

    def runner(argv: list[str]) -> CompletedProcess[str]:
        dump_path = Path(argv[-1]) if argv[0] == "kmc_tools" else None
        if argv[0] == "kmc" and any(part.endswith("bad.fna") for part in argv):
            raise FeatureExtractionError("kmc boom")
        if argv[0] == "kmc_tools" and dump_path is not None:
            _write_dump(dump_path, [("AAA", 1)])
        return CompletedProcess(argv, 0, "", "")

    summary = run_feature_extraction(
        FeatureConfig(fasta_dir=fasta_dir, out_dir=out_dir, k=3, threads=1, memory_gb=1),
        runner=runner,
        require_binaries=False,
    )
    assert summary.n_dumps_failed == 1
    assert summary.n_genomes == 1


def test_parse_args_rejects_k_above_32() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--k", "33"])


def test_parse_args_defaults() -> None:
    config = parse_args([])
    assert config.k == 31
    assert config.min_genomes == 1
    assert config.inspect_only is False
