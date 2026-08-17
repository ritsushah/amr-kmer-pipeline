"""Unit tests for BV-BRC ingestion (HTTP fully mocked)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

pytest.importorskip("requests")
pytest.importorskip("pandas")

from src.ingestion import (  # noqa: E402
    BVBRCAPIError,
    BVBRCClient,
    DownloadError,
    IngestionConfig,
    TokenBucketRateLimiter,
    build_amr_rql,
    collect_unique_genome_ids,
    encode_rql_value,
    iter_fasta_sources,
    is_valid_fasta,
    normalize_phenotype,
    normalize_records,
    parse_amr_payload,
    parse_args,
    run_ingestion,
    write_phenotype_tables,
)
from src.logging_utils import configure_logging, log_event


def _json_response(
    payload: object,
    status: int = 200,
    headers: dict[str, str] | None = None,
) -> MagicMock:
    response = MagicMock()
    response.status_code = status
    response.headers = headers or {}
    response.text = json.dumps(payload)
    response.json.return_value = payload
    response.iter_content.return_value = []
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    return response


def _fasta_response(body: bytes, status: int = 200) -> MagicMock:
    response = MagicMock()
    response.status_code = status
    response.headers = {}
    response.text = body.decode("utf-8", errors="replace")
    response.iter_content.return_value = [body]
    response.__enter__.return_value = response
    response.__exit__.return_value = False
    return response


def _client_with_request(mock_request: MagicMock, **kwargs: Any) -> BVBRCClient:
    limiter = TokenBucketRateLimiter(rate_per_sec=1_000.0)
    client = BVBRCClient(rate_limiter=limiter, max_retries=kwargs.pop("max_retries", 3), **kwargs)
    client.request = mock_request  # type: ignore[method-assign]
    return client


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Resistant", "Resistant"),
        ("resistant", "Resistant"),
        ("R", "Resistant"),
        ("Susceptible", "Susceptible"),
        ("s", "Susceptible"),
        ("Sensitive", "Susceptible"),
        ("Intermediate", "Intermediate"),
        ("I", "Intermediate"),
        ("Non-susceptible", None),
        ("", None),
        (None, None),
        ("unknown", None),
    ],
)
def test_normalize_phenotype(raw: object, expected: str | None) -> None:
    assert normalize_phenotype(raw) == expected


def test_build_amr_rql_includes_species_wildcard_and_optional_drug() -> None:
    query = build_amr_rql("Mycobacterium tuberculosis", antibiotic="isoniazid")
    assert "eq(genome_name,Mycobacterium%20tuberculosis*)" in query
    assert "eq(antibiotic,isoniazid)" in query
    assert "Susceptible" in query
    assert "Resistant" in query


def test_encode_rql_value_keeps_wildcard() -> None:
    assert encode_rql_value("Staphylococcus aureus*") == "Staphylococcus%20aureus*"


def test_parse_amr_payload_list_and_solr() -> None:
    rows = parse_amr_payload([{"genome_id": "1.1"}])
    assert rows[0]["genome_id"] == "1.1"
    solr_rows = parse_amr_payload({"response": {"docs": [{"genome_id": "2.2"}]}})
    assert solr_rows[0]["genome_id"] == "2.2"
    with pytest.raises(BVBRCAPIError):
        parse_amr_payload("nope")


def test_collect_unique_genome_ids_caps_and_skips_empty() -> None:
    records = [
        {"genome_id": "1.1"},
        {"genome_id": "1.1"},
        {"genome_id": ""},
        {"genome_id": "2.2"},
        {"genome_id": "3.3"},
    ]
    assert collect_unique_genome_ids(records, max_genomes=2) == ["1.1", "2.2"]


def test_is_valid_fasta(tmp_path: Path) -> None:
    good = tmp_path / "ok.fna"
    good.write_text(">g\nACGT\n", encoding="utf-8")
    empty = tmp_path / "empty.fna"
    empty.write_text("", encoding="utf-8")
    junk = tmp_path / "junk.fna"
    junk.write_text("not fasta\n", encoding="utf-8")
    assert is_valid_fasta(good) is True
    assert is_valid_fasta(empty) is False
    assert is_valid_fasta(junk) is False
    assert is_valid_fasta(tmp_path / "missing.fna") is False


def test_rate_limiter_rejects_non_positive() -> None:
    with pytest.raises(ValueError):
        TokenBucketRateLimiter(0)
    with pytest.raises(ValueError):
        TokenBucketRateLimiter(-1)


def test_rate_limiter_sleeps_when_tokens_exhausted(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    clock = {"t": 0.0}

    monkeypatch.setattr("src.ingestion.time.monotonic", lambda: clock["t"])

    def fake_sleep(duration: float) -> None:
        slept.append(duration)
        clock["t"] += duration

    monkeypatch.setattr("src.ingestion.time.sleep", fake_sleep)
    limiter = TokenBucketRateLimiter(rate_per_sec=2.0)
    limiter._tokens = 0.0
    limiter._last = 0.0
    limiter.acquire()
    assert slept
    assert slept[0] > 0


def test_pagination_stops_when_cursor_repeats() -> None:
    pages = [
        _json_response(
            [{"genome_id": "1.1", "resistant_phenotype": "Resistant"}],
            headers={"X-Cursor-Mark": "cursor-b"},
        ),
        _json_response(
            [{"genome_id": "2.2", "resistant_phenotype": "Susceptible"}],
            headers={"X-Cursor-Mark": "cursor-b"},
        ),
    ]
    mock_request = MagicMock(side_effect=pages)
    client = _client_with_request(mock_request)
    records = client.fetch_amr_records("eq(genome_name,x*)")
    assert [row["genome_id"] for row in records] == ["1.1", "2.2"]
    assert mock_request.call_count == 2


def test_pagination_stops_at_unique_genome_cap() -> None:
    page = _json_response(
        [
            {"genome_id": "1.1", "resistant_phenotype": "Resistant"},
            {"genome_id": "2.2", "resistant_phenotype": "Susceptible"},
        ],
        headers={"X-Cursor-Mark": "cursor-next"},
    )
    mock_request = MagicMock(return_value=page)
    client = _client_with_request(mock_request)
    records = client.fetch_amr_records("eq(genome_name,x*)", max_unique_genomes=1)
    assert len(records) == 2
    assert mock_request.call_count == 1


def test_request_retries_on_429(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.ingestion.time.sleep", lambda _s: None)
    limiter = TokenBucketRateLimiter(rate_per_sec=1_000.0)
    client = BVBRCClient(rate_limiter=limiter, max_retries=2)
    busy = _json_response([], status=429, headers={"Retry-After": "0"})
    ok = _json_response([{"genome_id": "1.1"}])
    client.session.request = MagicMock(side_effect=[busy, ok])  # type: ignore[method-assign]
    response = client.request("GET", "https://www.bv-brc.org/api/genome_amr/")
    assert response.status_code == 200
    assert client.session.request.call_count == 2


def test_request_raises_after_retries_exhausted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.ingestion.time.sleep", lambda _s: None)
    limiter = TokenBucketRateLimiter(rate_per_sec=1_000.0)
    client = BVBRCClient(rate_limiter=limiter, max_retries=1)
    busy = _json_response([], status=503)
    client.session.request = MagicMock(return_value=busy)  # type: ignore[method-assign]
    with pytest.raises(BVBRCAPIError, match="Exhausted retries"):
        client.request("GET", "https://www.bv-brc.org/api/genome_amr/")


def test_request_does_not_retry_connect_timeout() -> None:
    from requests.exceptions import ConnectTimeout

    limiter = TokenBucketRateLimiter(rate_per_sec=1_000.0)
    client = BVBRCClient(rate_limiter=limiter, max_retries=5)
    client.session.request = MagicMock(side_effect=ConnectTimeout("timed out"))  # type: ignore[method-assign]
    with pytest.raises(BVBRCAPIError, match="ConnectTimeout"):
        client.request("GET", "https://ftp.bv-brc.org/genomes/1.1/1.1.fna")
    assert client.session.request.call_count == 1


def test_iter_fasta_sources_prefers_genome_sequence_api() -> None:
    sources = iter_fasta_sources("1010834.3")
    assert "genome_sequence" in sources[0][0]
    assert sources[0][1] == "application/dna+fasta"
    assert any("ftp.bv-brc.org" in url for url, _accept in sources)


def test_download_fasta_uses_api_first(tmp_path: Path) -> None:
    dest = tmp_path / "fasta" / "1.1.fna"
    mock_request = MagicMock(return_value=_fasta_response(b">contig\nACGTACGT\n"))
    client = _client_with_request(mock_request)
    client.download_fasta("1.1", dest)
    called_url = mock_request.call_args[0][1]
    assert "genome_sequence" in called_url
    assert mock_request.call_count == 1


def test_download_fasta_writes_atomically(tmp_path: Path) -> None:
    dest = tmp_path / "fasta" / "1.1.fna"
    mock_request = MagicMock(return_value=_fasta_response(b">contig\nACGTACGT\n"))
    client = _client_with_request(mock_request)
    nbytes = client.download_fasta("1.1", dest)
    assert nbytes > 0
    assert dest.read_text(encoding="utf-8").startswith(">")
    assert not dest.with_name(dest.name + ".part").exists()


def test_download_fasta_rejects_non_fasta(tmp_path: Path) -> None:
    dest = tmp_path / "1.1.fna"

    def bad_fasta(*_args: Any, **_kwargs: Any) -> MagicMock:
        return _fasta_response(b"not a fasta")

    mock_request = MagicMock(side_effect=bad_fasta)
    client = _client_with_request(mock_request)
    with pytest.raises(DownloadError):
        client.download_fasta("1.1", dest)
    assert not dest.exists()


def test_run_ingestion_skips_valid_existing_fasta(tmp_path: Path) -> None:
    genome_id = "83332.12"
    fasta = tmp_path / "fasta" / f"{genome_id}.fna"
    fasta.parent.mkdir(parents=True)
    fasta.write_text(">g\nACGT\n", encoding="utf-8")

    records = [
        {
            "id": "a",
            "genome_id": genome_id,
            "genome_name": "Mycobacterium tuberculosis H37Rv",
            "antibiotic": "isoniazid",
            "resistant_phenotype": "Resistant",
            "evidence": "Phenotype",
        }
    ]
    client = MagicMock(spec=BVBRCClient)
    client.fetch_amr_records.return_value = records
    config = IngestionConfig(out_dir=tmp_path, max_genomes=1, rate_limit=100.0)
    summary = run_ingestion(config, client=client)
    assert summary.n_fasta_skipped == 1
    assert summary.n_fasta_downloaded == 0
    client.download_fasta.assert_not_called()
    assert (tmp_path / "phenotypes.csv").is_file()


def test_run_ingestion_redownloads_truncated_fasta(tmp_path: Path) -> None:
    genome_id = "83332.12"
    fasta = tmp_path / "fasta" / f"{genome_id}.fna"
    fasta.parent.mkdir(parents=True)
    fasta.write_text("truncated", encoding="utf-8")

    records = [
        {
            "id": "a",
            "genome_id": genome_id,
            "antibiotic": "rifampin",
            "resistant_phenotype": "S",
        }
    ]
    client = MagicMock(spec=BVBRCClient)
    client.fetch_amr_records.return_value = records
    client.download_fasta.return_value = 12
    client.download_fasta.side_effect = lambda _gid, dest: dest.write_text(
        ">g\nACGT\n", encoding="utf-8"
    ) or 12
    config = IngestionConfig(out_dir=tmp_path, max_genomes=1)
    summary = run_ingestion(config, client=client)
    assert summary.n_fasta_downloaded == 1
    client.download_fasta.assert_called_once()


def test_run_ingestion_continues_after_one_failure(tmp_path: Path) -> None:
    records = [
        {"id": "a", "genome_id": "1.1", "resistant_phenotype": "Resistant", "antibiotic": "x"},
        {"id": "b", "genome_id": "2.2", "resistant_phenotype": "Susceptible", "antibiotic": "x"},
    ]
    client = MagicMock(spec=BVBRCClient)
    client.fetch_amr_records.return_value = records

    def fake_download(genome_id: str, dest: Path) -> int:
        if genome_id == "1.1":
            raise DownloadError("boom")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(">g\nACGT\n", encoding="utf-8")
        return dest.stat().st_size

    client.download_fasta.side_effect = fake_download
    summary = run_ingestion(IngestionConfig(out_dir=tmp_path, max_genomes=2), client=client)
    assert summary.n_fasta_failed == 1
    assert summary.n_fasta_downloaded == 1
    manifest = (tmp_path / "download_manifest.jsonl").read_text(encoding="utf-8")
    assert "failed" in manifest
    assert "success" in manifest


def test_write_phenotype_tables(tmp_path: Path) -> None:
    pytest.importorskip("pandas")
    csv_path, parquet_path = write_phenotype_tables(
        [
            {
                "genome_id": "1.1",
                "antibiotic": "isoniazid",
                "resistant_phenotype": "Resistant",
            }
        ],
        tmp_path,
    )
    assert csv_path.is_file()
    text = csv_path.read_text(encoding="utf-8")
    assert "Resistant" in text
    assert parquet_path is None or parquet_path.is_file()


def test_normalize_records_drops_unknown_phenotypes() -> None:
    rows = normalize_records(
        [
            {"genome_id": "1.1", "resistant_phenotype": "Resistant"},
            {"genome_id": "1.1", "resistant_phenotype": "Non-susceptible"},
            {"genome_id": "2.2", "resistant_phenotype": "maybe"},
        ],
        genome_ids={"1.1"},
    )
    assert len(rows) == 1
    assert rows[0]["resistant_phenotype"] == "Resistant"


def test_parse_args_defaults() -> None:
    config = parse_args([])
    assert config.species == "Mycobacterium tuberculosis"
    assert config.max_genomes == 20
    assert config.antibiotic is None


def test_log_event_includes_fields(caplog: pytest.LogCaptureFixture) -> None:
    configure_logging("INFO")
    logger = logging.getLogger("test.ingestion")
    with caplog.at_level(logging.INFO, logger="test.ingestion"):
        log_event(logger, logging.INFO, "hello", genome_id="1.1")
    assert "hello" in caplog.text
    assert "genome_id=1.1" in caplog.text
