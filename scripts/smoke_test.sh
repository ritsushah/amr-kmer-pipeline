#!/usr/bin/env bash
# In-container smoke test: Python imports + KMC count/dump on a toy FASTA.
set -euo pipefail

log() {
  local level="$1"
  shift
  printf '%s [%s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "${level}" "$*"
}

fail() {
  log "ERROR" "$*"
  exit 1
}

log "INFO" "Starting AMR pipeline Phase 0 smoke test"

PYTHON_BIN="$(command -v python3 || command -v python || true)"
[[ -n "${PYTHON_BIN}" ]] || fail "Python interpreter not found on PATH"
log "INFO" "Python binary: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version || fail "Unable to execute Python"

log "INFO" "Verifying Python scientific stack imports"
"${PYTHON_BIN}" - <<'PY' || fail "Python dependency import check failed"
from __future__ import annotations

import importlib

modules = (
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "xgboost",
    "shap",
    "requests",
    "pyarrow",
    "matplotlib",
)

failed: list[str] = []
for name in modules:
    try:
        importlib.import_module(name)
        print(f"OK import {name}")
    except Exception as exc:  # noqa: BLE001 — smoke test must report any import failure
        failed.append(f"{name}: {exc}")

if failed:
    raise SystemExit("Import failures:\n" + "\n".join(failed))
PY

for binary in kmc kmc_tools; do
  command -v "${binary}" >/dev/null 2>&1 || fail "${binary} not found on PATH"
  log "INFO" "${binary} resolved to $(command -v "${binary}")"
done

KMC_PROBE="$(kmc 2>&1 || true)"
if printf '%s\n' "${KMC_PROBE}" | grep -q 'GLIBCXX'; then
  fail "KMC libstdc++ ABI mismatch (GLIBCXX). Rebuild: docker compose build --no-cache"
fi

WORK_DIR="$(mktemp -d /tmp/kmc_smoke.XXXXXX)"
FASTA="${WORK_DIR}/toy.fna"
KMC_DB="${WORK_DIR}/toy_kmc"
KMC_TMP="${WORK_DIR}/kmc_tmp"
DUMP="${WORK_DIR}/toy_kmers.txt"
mkdir -p "${KMC_TMP}"

log "INFO" "Writing toy FASTA to ${FASTA}"
cat > "${FASTA}" <<'EOF'
>toy_contig
ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT
ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT
EOF

log "INFO" "Running KMC (k=21, FASTA, min count 1)"
kmc -k21 -fm -ci1 -cs10000 "${FASTA}" "${KMC_DB}" "${KMC_TMP}" \
  || fail "kmc count failed"

log "INFO" "Dumping k-mer database with kmc_tools"
kmc_tools transform "${KMC_DB}" dump "${DUMP}" \
  || fail "kmc_tools dump failed"

[[ -s "${DUMP}" ]] || fail "KMC dump file is missing or empty: ${DUMP}"

KMER_LINES="$(wc -l < "${DUMP}" | tr -d ' ')"
log "INFO" "KMC dump contains ${KMER_LINES} k-mer rows"
[[ "${KMER_LINES}" -gt 0 ]] || fail "Expected at least one dumped k-mer"

log "INFO" "Phase 0 smoke test passed"
exit 0
