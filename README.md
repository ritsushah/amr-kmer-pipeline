# AMR K-mer Pipeline

Modular, containerized pipeline for predicting antimicrobial resistance (AMR) phenotypes from bacterial whole-genome sequences. Features are canonical k-mers extracted with [KMC](https://github.com/refresh-bio/KMC); labels and FASTA assemblies come from [BV-BRC](https://www.bv-brc.org/).

This repository is being built **phase by phase**. Phase 0 covers environment, Docker, and a smoke test only.

## Architecture (target)

```
BV-BRC API/FTP  -->  data/raw/*.fna + phenotypes
                         |
                         v
                   KMC (k=31)  -->  sparse k-mer matrix
                         |
                         v
              XGBoost + 10-fold CV  -->  data/outputs/models
                         |
                         v
                    TreeSHAP  -->  top predictive k-mers
```

| Module | Status | Responsibility |
|---|---|---|
| `src/ingestion.py` | Phase 1 | BV-BRC fetch, rate-limit, resume |
| `src/features.py` | Phase 2 | KMC wrap, sparse/Parquet matrix |
| `src/model.py` | Phase 3 | XGBoost, stratified 10-fold CV |
| `src/interpret.py` | Phase 4 | SHAP attribution |
| `run_pipeline.py` | later | CLI entrypoint |

## Repository layout

```
amr-kmer-pipeline/
├── data/raw, processed, outputs   # gitignored artifacts
├── src/                           # Python package (stub in Phase 0)
├── tests/
├── scripts/smoke_test.sh          # in-container KMC + Python check
├── Dockerfile                     # multi-stage: Bioconda KMC + Python 3.11
├── docker-compose.yml
├── requirements.txt
└── environment.yml                # optional local conda/mamba env
```

## Prerequisites

- Docker Engine + Docker Compose v2
- Optional on the host: Python 3.10+ and pytest (layout tests only)

## Quickstart (Phase 0)

Build the image and run the smoke test:

```bash
docker compose up --build
```

Equivalent one-shot run:

```bash
docker compose run --rm pipeline bash scripts/smoke_test.sh
```

The smoke test:

1. Imports `pandas`, `numpy`, `sklearn`, `xgboost`, `shap`, `requests`, `pyarrow`, and `matplotlib`
2. Resolves `kmc` and `kmc_tools` on `PATH`
3. Counts 21-mers on a tiny synthetic FASTA (`-ci1`)
4. Dumps the KMC database and asserts a non-empty k-mer table

Host-side layout tests (no Docker, no KMC required):

```bash
python -m pytest tests/test_smoke.py
```

## Image design

1. **`kmc-builder`** — `micromamba` installs `kmc` from Bioconda, then copies `kmc` / `kmc_tools` plus conda-linked shared libraries into `/opt/kmc`.
2. **`runtime`** — `python:3.11-slim-bookworm` installs `requirements.txt`, copies `/opt/kmc`, and runs as a non-root user.

Local development without Docker can use:

```bash
mamba env create -f environment.yml
mamba activate amr-kmer
```

## Verification checklist

- [ ] `docker compose up --build` finishes with `Phase 0 smoke test passed`
- [ ] `kmc` and `kmc_tools` are on `PATH` inside the container
- [ ] Python scientific stack imports succeed inside the container

Do not proceed to Phase 1 until this checklist is confirmed.
