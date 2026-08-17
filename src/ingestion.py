"""Download AMR phenotypes and genome FASTA files from BV-BRC."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import quote

import requests
from requests import Response
from requests.exceptions import ConnectTimeout, ConnectionError as RequestsConnectionError
from requests.exceptions import RequestException

from . import __version__
from .logging_utils import configure_logging, get_logger, log_event

LOGGER = get_logger(__name__)

BVBRC_API_BASE = "https://www.bv-brc.org/api"
FTP_FASTA_URL_TEMPLATES = (
    "https://ftp.bv-brc.org/genomes/{genome_id}/{genome_id}.fna",
    "https://ftp.bvbrc.org/genomes/{genome_id}/{genome_id}.fna",
)
FTP_CONNECT_TIMEOUT_S = 8.0
API_CONNECT_TIMEOUT_S = 15.0
DEFAULT_SPECIES = "Mycobacterium tuberculosis"
DEFAULT_MAX_GENOMES = 20
DEFAULT_RATE_LIMIT = 2.0
DEFAULT_TIMEOUT = 60.0
DEFAULT_PAGE_SIZE = 500
MAX_RETRIES = 5
MAX_PAGES = 10_000
RETRY_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
CANONICAL_PHENOTYPES = ("Susceptible", "Intermediate", "Resistant")
PHENOTYPE_ALIASES: dict[str, str] = {
    "s": "Susceptible",
    "susceptible": "Susceptible",
    "sensitive": "Susceptible",
    "i": "Intermediate",
    "intermediate": "Intermediate",
    "r": "Resistant",
    "resistant": "Resistant",
}
AMR_SELECT_FIELDS = (
    "id",
    "genome_id",
    "genome_name",
    "antibiotic",
    "resistant_phenotype",
    "evidence",
    "laboratory_typing_method",
    "measurement",
    "measurement_sign",
    "measurement_value",
    "measurement_unit",
    "taxon_id",
    "testing_standard",
)


class IngestionError(Exception):
    """Base error for BV-BRC ingestion failures."""


class BVBRCAPIError(IngestionError):
    """Raised when the BV-BRC Data API returns an unusable response."""


class DownloadError(IngestionError):
    """Raised when a genome FASTA cannot be downloaded."""


@dataclass(frozen=True)
class IngestionConfig:
    """User-facing ingestion options."""

    species: str = DEFAULT_SPECIES
    antibiotic: str | None = None
    max_genomes: int = DEFAULT_MAX_GENOMES
    out_dir: Path = Path("data/raw")
    rate_limit: float = DEFAULT_RATE_LIMIT
    timeout: float = DEFAULT_TIMEOUT
    page_size: int = DEFAULT_PAGE_SIZE
    max_retries: int = MAX_RETRIES


@dataclass(frozen=True)
class IngestionSummary:
    """Counts produced by a completed (or resumed) ingestion run."""

    n_phenotype_rows: int
    n_genomes_requested: int
    n_fasta_downloaded: int
    n_fasta_skipped: int
    n_fasta_failed: int


class TokenBucketRateLimiter:
    """Block until one request token is available."""

    def __init__(self, rate_per_sec: float) -> None:
        if rate_per_sec <= 0:
            raise ValueError("rate_per_sec must be positive")
        self._rate = float(rate_per_sec)
        self._capacity = max(1.0, float(rate_per_sec))
        self._tokens = self._capacity
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Wait until a token is available, then consume it."""
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = max(0.0, now - self._last)
                self._last = now
                self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait_s = (1.0 - self._tokens) / self._rate
            time.sleep(wait_s)


def encode_rql_value(value: str) -> str:
    """Percent-encode an RQL value without encoding wildcard asterisks."""
    return quote(value, safe="*")


def normalize_phenotype(raw: object) -> str | None:
    """Map a BV-BRC phenotype string to Susceptible/Intermediate/Resistant."""
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if not text:
        return None
    return PHENOTYPE_ALIASES.get(text)


def build_amr_rql(species: str, antibiotic: str | None = None) -> str:
    """Build an RQL predicate for phenotypic AMR records of ``species``."""
    species_clause = f"eq(genome_name,{encode_rql_value(species.rstrip('*') + '*')})"
    phenotype_clause = f"in(resistant_phenotype,({','.join(CANONICAL_PHENOTYPES)}))"
    clauses = [species_clause, phenotype_clause]
    if antibiotic:
        clauses.append(f"eq(antibiotic,{encode_rql_value(antibiotic)})")
    return f"and({','.join(clauses)})"


def parse_amr_payload(payload: object) -> list[dict[str, Any]]:
    """Normalize a BV-BRC JSON payload into a list of AMR records."""
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if isinstance(payload, dict):
        docs: object
        response = payload.get("response")
        if isinstance(response, dict):
            docs = response.get("docs", [])
        else:
            docs = payload.get("docs", [])
        if isinstance(docs, list):
            return [row for row in docs if isinstance(row, dict)]
    raise BVBRCAPIError(f"Unexpected AMR payload type: {type(payload)!r}")


def is_valid_fasta(path: Path) -> bool:
    """Return True if ``path`` is a non-empty FASTA (starts with '>')."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with path.open("rb") as handle:
            first = handle.read(1)
        return first == b">"
    except OSError as exc:
        LOGGER.warning("Could not validate FASTA %s: %s", path, exc)
        return False


def fasta_path_for(out_dir: Path, genome_id: str) -> Path:
    """Return the destination FASTA path for ``genome_id``."""
    return out_dir / "fasta" / f"{genome_id}.fna"


def is_ftp_fasta_url(url: str) -> bool:
    """Return True when ``url`` points at a BV-BRC genome FTP HTTPS mirror."""
    lowered = url.lower()
    return "ftp.bv-brc.org" in lowered or "ftp.bvbrc.org" in lowered


def genome_sequence_fasta_url(genome_id: str) -> str:
    """BV-BRC Data API URL for contig FASTA of ``genome_id``."""
    return (
        f"{BVBRC_API_BASE}/genome_sequence/"
        f"?eq(genome_id,{encode_rql_value(genome_id)})"
        f"&limit(25000)&http_accept=application/dna+fasta"
    )


def iter_fasta_sources(genome_id: str) -> list[tuple[str, str | None]]:
    """Return FASTA sources as ``(url, Accept header)``, API first then FTP."""
    sources: list[tuple[str, str | None]] = [
        (genome_sequence_fasta_url(genome_id), "application/dna+fasta"),
    ]
    for template in FTP_FASTA_URL_TEMPLATES:
        sources.append((template.format(genome_id=genome_id), None))
    return sources


class BVBRCClient:
    """HTTP client for the public BV-BRC Data API and genome FTP HTTPS mirror."""

    def __init__(
        self,
        session: requests.Session | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = MAX_RETRIES,
        page_size: int = DEFAULT_PAGE_SIZE,
    ) -> None:
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", f"amr-kmer-pipeline/{__version__}")
        self.rate_limiter = rate_limiter or TokenBucketRateLimiter(DEFAULT_RATE_LIMIT)
        self.timeout = timeout
        self.max_retries = max_retries
        self.page_size = page_size

    def request(
        self,
        method: str,
        url: str,
        *,
        stream: bool = False,
        **kwargs: Any,
    ) -> Response:
        """Send an HTTP request with rate-limiting and exponential backoff."""
        last_error: Exception | None = None
        timeout = kwargs.pop("timeout", None) or self._timeout_for_url(url)
        for attempt in range(self.max_retries + 1):
            try:
                self.rate_limiter.acquire()
                response = self.session.request(
                    method,
                    url,
                    timeout=timeout,
                    stream=stream,
                    **kwargs,
                )
            except RequestException as exc:
                last_error = exc
                if not self._is_retryable_exception(exc, url):
                    raise BVBRCAPIError(
                        f"{type(exc).__name__} for {method} {url}: {exc}"
                    ) from exc
                self._backoff(attempt, cause=str(exc))
                continue
            if response.status_code in RETRY_STATUS_CODES:
                last_error = BVBRCAPIError(
                    f"HTTP {response.status_code} for {method} {url}"
                )
                retry_after = response.headers.get("Retry-After")
                self._backoff(attempt, cause=str(last_error), retry_after=retry_after)
                continue
            if response.status_code >= 400:
                raise BVBRCAPIError(
                    f"HTTP {response.status_code} for {method} {url}: {response.text[:300]}"
                )
            return response
        raise BVBRCAPIError(f"Exhausted retries for {method} {url}: {last_error}")

    def _timeout_for_url(self, url: str) -> tuple[float, float]:
        connect = FTP_CONNECT_TIMEOUT_S if is_ftp_fasta_url(url) else min(
            API_CONNECT_TIMEOUT_S, self.timeout
        )
        return (connect, self.timeout)

    def _is_retryable_exception(self, exc: BaseException, url: str) -> bool:
        if isinstance(exc, ConnectTimeout):
            return False
        if is_ftp_fasta_url(url) and isinstance(exc, RequestsConnectionError):
            return False
        return True

    def _backoff(self, attempt: int, cause: str, retry_after: str | None = None) -> None:
        if attempt >= self.max_retries:
            return
        if retry_after is not None:
            try:
                delay = min(30.0, max(0.0, float(retry_after)))
            except ValueError:
                delay = min(30.0, 2**attempt)
        else:
            delay = min(30.0, 2**attempt)
        jitter = 0.1 * delay
        sleep_for = delay + (jitter * 0.5)
        log_event(
            LOGGER,
            logging.WARNING,
            "Retrying BV-BRC request",
            attempt=attempt + 1,
            sleep_s=round(sleep_for, 3),
            cause=cause,
        )
        time.sleep(sleep_for)

    def fetch_amr_records(
        self,
        rql: str,
        *,
        extra: str | None = None,
        max_unique_genomes: int | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch AMR records matching ``rql`` using cursor pagination.

        If ``max_unique_genomes`` is set, stop paging once that many distinct
        ``genome_id`` values have been seen (a follow-up query should then load
        the full drug panel for those IDs).
        """
        records: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        cursor_token = "*"
        for page_index in range(MAX_PAGES):
            page, next_cursor = self._fetch_amr_page(
                rql, cursor=cursor_token, extra=extra
            )
            records.extend(page)
            for row in page:
                genome_id = str(row.get("genome_id", "")).strip()
                if genome_id:
                    seen_ids.add(genome_id)
            log_event(
                LOGGER,
                logging.INFO,
                "Fetched AMR page",
                page=page_index + 1,
                page_size=len(page),
                total=len(records),
                unique_genomes=len(seen_ids),
            )
            reached_cap = (
                max_unique_genomes is not None and len(seen_ids) >= max_unique_genomes
            )
            if not page or next_cursor is None or next_cursor == cursor_token or reached_cap:
                break
            cursor_token = next_cursor
        else:
            raise BVBRCAPIError(f"AMR pagination exceeded {MAX_PAGES} pages")
        return records

    def _fetch_amr_page(
        self,
        rql: str,
        *,
        cursor: str | None,
        extra: str | None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        cursor_token = cursor if cursor is not None else "*"
        parts = [
            rql,
            f"select({','.join(AMR_SELECT_FIELDS)})",
            "sort(+genome_id)",
            f"limit({self.page_size})",
            f"cursor({cursor_token})",
        ]
        if extra:
            parts.append(extra)
        body = "&".join(parts)
        response = self.request(
            "POST",
            f"{BVBRC_API_BASE}/genome_amr/",
            data=body,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/rqlquery+x-www-form-urlencoded",
            },
        )
        try:
            payload: object = response.json()
        except ValueError as exc:
            raise BVBRCAPIError("AMR API returned non-JSON body") from exc
        next_cursor = response.headers.get("X-Cursor-Mark") or response.headers.get(
            "x-cursor-mark"
        )
        return parse_amr_payload(payload), next_cursor

    def download_fasta(self, genome_id: str, destination: Path) -> int:
        """Download a genome FASTA to ``destination`` via atomic replace.

        Returns the number of bytes written.
        """
        errors: list[str] = []
        sources = iter_fasta_sources(genome_id)
        for index, (url, accept) in enumerate(sources):
            try:
                log_event(
                    LOGGER,
                    logging.INFO,
                    "Downloading FASTA",
                    genome_id=genome_id,
                    source=url,
                    attempt=index + 1,
                    n_sources=len(sources),
                )
                return self._stream_fasta(url, destination, accept=accept)
            except (BVBRCAPIError, DownloadError, OSError, RequestException) as exc:
                errors.append(f"{url}: {exc}")
                log_event(
                    LOGGER,
                    logging.WARNING,
                    "FASTA source failed; trying fallback",
                    genome_id=genome_id,
                    url=url,
                    error=str(exc),
                )
        raise DownloadError(
            f"Failed to download FASTA for {genome_id}: {' | '.join(errors)}"
        )

    def _stream_fasta(self, url: str, destination: Path, accept: str | None = None) -> int:
        destination.parent.mkdir(parents=True, exist_ok=True)
        part_path = destination.with_name(destination.name + ".part")
        headers = {"Accept": accept} if accept else None
        response = self.request("GET", url, stream=True, headers=headers)
        digest = hashlib.sha256()
        nbytes = 0
        first_byte: bytes | None = None
        try:
            with part_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 64):
                    if not chunk:
                        continue
                    if first_byte is None:
                        first_byte = bytes(chunk[:1])
                    handle.write(chunk)
                    digest.update(chunk)
                    nbytes += len(chunk)
        except OSError as exc:
            _remove_quietly(part_path)
            raise DownloadError(f"Failed writing {part_path}: {exc}") from exc
        finally:
            response.close()
        if nbytes == 0 or first_byte != b">":
            _remove_quietly(part_path)
            raise DownloadError(f"Response from {url} is not a FASTA file")
        part_path.replace(destination)
        log_event(
            LOGGER,
            logging.INFO,
            "Wrote FASTA",
            path=str(destination),
            bytes=nbytes,
            sha256=digest.hexdigest()[:16],
        )
        return nbytes


def collect_unique_genome_ids(records: list[dict[str, Any]], max_genomes: int) -> list[str]:
    """Return up to ``max_genomes`` unique genome IDs in first-seen order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for row in records:
        genome_id = str(row.get("genome_id", "")).strip()
        if not genome_id or genome_id in seen:
            continue
        seen.add(genome_id)
        ordered.append(genome_id)
        if len(ordered) >= max_genomes:
            break
    return ordered


def normalize_records(
    records: list[Mapping[str, Any]],
    genome_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Keep rows with canonical phenotypes, optionally restricted to genome IDs."""
    normalized: list[dict[str, Any]] = []
    dropped = 0
    for row in records:
        genome_id = str(row.get("genome_id", "")).strip()
        if not genome_id:
            dropped += 1
            continue
        if genome_ids is not None and genome_id not in genome_ids:
            continue
        phenotype = normalize_phenotype(row.get("resistant_phenotype"))
        if phenotype is None:
            dropped += 1
            continue
        normalized.append(
            {
                "id": row.get("id"),
                "genome_id": genome_id,
                "genome_name": row.get("genome_name"),
                "antibiotic": row.get("antibiotic"),
                "resistant_phenotype": phenotype,
                "evidence": row.get("evidence"),
                "laboratory_typing_method": row.get("laboratory_typing_method"),
                "measurement": row.get("measurement"),
                "measurement_sign": row.get("measurement_sign"),
                "measurement_value": row.get("measurement_value"),
                "measurement_unit": row.get("measurement_unit"),
                "taxon_id": row.get("taxon_id"),
                "testing_standard": row.get("testing_standard"),
            }
        )
    log_event(
        LOGGER,
        logging.INFO,
        "Normalized AMR records",
        kept=len(normalized),
        dropped=dropped,
    )
    return normalized


def write_phenotype_tables(rows: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path | None]:
    """Write phenotype CSV (always) and Parquet (when pyarrow is available)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "phenotypes.csv"
    parquet_path = out_dir / "phenotypes.parquet"
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - exercised only without pandas
        raise IngestionError("pandas is required to write phenotype tables") from exc

    frame = pd.DataFrame(rows)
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
            "Parquet export skipped",
            path=str(parquet_path),
            error=str(exc),
        )
    log_event(
        LOGGER,
        logging.INFO,
        "Wrote phenotype tables",
        csv=str(csv_path),
        parquet=str(written_parquet) if written_parquet else None,
        rows=len(frame),
    )
    return csv_path, written_parquet


def append_manifest(path: Path, record: dict[str, Any]) -> None:
    """Append one JSONL manifest record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(record)
    payload.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
    try:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, default=str) + "\n")
    except OSError as exc:
        LOGGER.error("Failed to append manifest %s: %s", path, exc)


def _remove_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        LOGGER.debug("Could not remove temporary file %s", path, exc_info=True)


def run_ingestion(
    config: IngestionConfig,
    client: BVBRCClient | None = None,
) -> IngestionSummary:
    """Query BV-BRC, write phenotype tables, and download genome FASTA files."""
    out_dir = config.out_dir
    fasta_dir = out_dir / "fasta"
    fasta_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "download_manifest.jsonl"

    active_client = client or BVBRCClient(
        rate_limiter=TokenBucketRateLimiter(config.rate_limit),
        timeout=config.timeout,
        max_retries=config.max_retries,
        page_size=config.page_size,
    )

    rql = build_amr_rql(config.species, config.antibiotic)
    log_event(
        LOGGER,
        logging.INFO,
        "Querying BV-BRC genome_amr",
        species=config.species,
        antibiotic=config.antibiotic,
        max_genomes=config.max_genomes,
        rql=rql,
    )
    try:
        raw_records = active_client.fetch_amr_records(
            rql, max_unique_genomes=config.max_genomes
        )
    except BVBRCAPIError:
        LOGGER.exception("BV-BRC AMR query failed")
        raise

    genome_ids = collect_unique_genome_ids(raw_records, config.max_genomes)
    if not genome_ids:
        raise IngestionError(
            f"No AMR genomes found for species={config.species!r} antibiotic={config.antibiotic!r}"
        )

    selected = set(genome_ids)
    if len({str(row.get("genome_id", "")).strip() for row in raw_records}) > len(selected):
        id_list = ",".join(encode_rql_value(genome_id) for genome_id in genome_ids)
        panel_rql = (
            f"and(in(genome_id,({id_list})),"
            f"in(resistant_phenotype,({','.join(CANONICAL_PHENOTYPES)})))"
        )
        if config.antibiotic:
            panel_rql = (
                f"and(in(genome_id,({id_list})),"
                f"eq(antibiotic,{encode_rql_value(config.antibiotic)}),"
                f"in(resistant_phenotype,({','.join(CANONICAL_PHENOTYPES)})))"
            )
        log_event(
            LOGGER,
            logging.INFO,
            "Re-fetching full AMR panel for selected genomes",
            n_genomes=len(genome_ids),
        )
        try:
            raw_records = active_client.fetch_amr_records(panel_rql)
        except BVBRCAPIError:
            LOGGER.exception("BV-BRC panel re-fetch failed; using first-page records")

    rows = normalize_records(raw_records, genome_ids=selected)
    if not rows:
        raise IngestionError("No canonical S/I/R phenotype rows remained after normalization")
    write_phenotype_tables(rows, out_dir)

    downloaded = 0
    skipped = 0
    failed = 0
    for genome_id in genome_ids:
        dest = fasta_path_for(out_dir, genome_id)
        if is_valid_fasta(dest):
            skipped += 1
            log_event(
                LOGGER,
                logging.INFO,
                "Skipping existing FASTA",
                genome_id=genome_id,
                path=str(dest),
            )
            append_manifest(
                manifest_path,
                {
                    "genome_id": genome_id,
                    "status": "skipped",
                    "path": str(dest),
                    "bytes": dest.stat().st_size,
                },
            )
            continue
        try:
            nbytes = active_client.download_fasta(genome_id, dest)
        except (DownloadError, BVBRCAPIError, OSError) as exc:
            failed += 1
            LOGGER.error("FASTA download failed for %s: %s", genome_id, exc)
            append_manifest(
                manifest_path,
                {
                    "genome_id": genome_id,
                    "status": "failed",
                    "path": str(dest),
                    "error": str(exc),
                },
            )
            continue
        downloaded += 1
        append_manifest(
            manifest_path,
            {
                "genome_id": genome_id,
                "status": "success",
                "path": str(dest),
                "bytes": nbytes,
            },
        )

    summary = IngestionSummary(
        n_phenotype_rows=len(rows),
        n_genomes_requested=len(genome_ids),
        n_fasta_downloaded=downloaded,
        n_fasta_skipped=skipped,
        n_fasta_failed=failed,
    )
    log_event(
        LOGGER,
        logging.INFO,
        "Ingestion complete",
        phenotype_rows=summary.n_phenotype_rows,
        genomes=summary.n_genomes_requested,
        downloaded=summary.n_fasta_downloaded,
        skipped=summary.n_fasta_skipped,
        failed=summary.n_fasta_failed,
    )
    if summary.n_fasta_downloaded + summary.n_fasta_skipped == 0:
        raise IngestionError("No FASTA files were downloaded or resumed successfully")
    return summary


def parse_args(argv: list[str] | None = None) -> IngestionConfig:
    """Parse CLI arguments into an :class:`IngestionConfig`."""
    parser = argparse.ArgumentParser(
        description="Download BV-BRC AMR phenotypes and matching genome FASTA files."
    )
    parser.add_argument("--species", default=DEFAULT_SPECIES, help="Pathogen name (BV-BRC genome_name prefix)")
    parser.add_argument(
        "--antibiotic",
        default=None,
        help="Optional single-drug filter (e.g. isoniazid)",
    )
    parser.add_argument(
        "--max-genomes",
        type=int,
        default=DEFAULT_MAX_GENOMES,
        help="Maximum unique genomes to download (verification cap)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw"),
        help="Output directory for phenotypes, FASTA, and manifest",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=DEFAULT_RATE_LIMIT,
        help="Maximum HTTP requests per second",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT,
        help="HTTP timeout in seconds",
    )
    args = parser.parse_args(argv)
    if args.max_genomes < 1:
        parser.error("--max-genomes must be >= 1")
    if args.rate_limit <= 0:
        parser.error("--rate-limit must be positive")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    antibiotic = args.antibiotic.strip() if args.antibiotic else None
    return IngestionConfig(
        species=args.species.strip(),
        antibiotic=antibiotic or None,
        max_genomes=args.max_genomes,
        out_dir=args.out_dir,
        rate_limit=args.rate_limit,
        timeout=args.timeout,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m src.ingestion``."""
    configure_logging("INFO")
    try:
        config = parse_args(argv)
        run_ingestion(config)
    except KeyboardInterrupt:
        log_event(
            LOGGER,
            logging.WARNING,
            "Interrupted; re-run the same command to resume completed FASTA downloads",
        )
        return 130
    except IngestionError as exc:
        log_event(LOGGER, logging.ERROR, "Ingestion failed", error=str(exc))
        return 1
    except Exception as exc:  # noqa: BLE001 — top-level CLI guard
        LOGGER.exception("Unexpected ingestion failure: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
