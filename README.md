# AMR K-mer Pipeline

Modular, containerized pipeline that predicts antimicrobial resistance (AMR) phenotypes from bacterial whole-genome sequences. Canonical k-mers are counted with [KMC](https://github.com/refresh-bio/KMC); genomes and laboratory S/I/R labels come from [BV-BRC](https://www.bv-brc.org/). An XGBoost classifier is evaluated with stratified cross-validation; TreeSHAP ranks the most attributed k-mers.

New to the field? Start with [GETTING_STARTED.md](GETTING_STARTED.md).

**This repository currently ships a 20-genome *Mycobacterium tuberculosis* proof of concept**, not a production or publication-grade resistance predictor.

## Architecture

```mermaid
flowchart LR
  A[BV-BRC Data API] --> B[data/raw<br/>FASTA + phenotypes]
  B --> C[KMC k=31<br/>canonical counts]
  C --> D[CSR k-mer matrix]
  D --> E[XGBoost<br/>stratified CV]
  E --> F[TreeSHAP<br/>top 50 k-mers]
```

| Module | Role |
|---|---|
| `src/ingestion.py` | BV-BRC `genome_amr` query, FASTA download, resume |
| `src/features.py` | KMC subprocess, sparse matrix + vocab |
| `src/model.py` | Label alignment, XGBoost, OOF metrics |
| `src/interpret.py` | TreeSHAP, top-50 k-mer table and bar plot |

## Quickstart (Docker)

Requires Docker Compose v2. `docker compose up` runs the **environment smoke test** (Python imports + a toy KMC job). Training and SHAP are separate `compose run` commands because they need the downloaded genomes.

```bash
docker compose up --build
```

Expected log line: `Phase 0 smoke test passed`.

Then, with network for Phase 1:

```bash
docker compose run --rm pipeline python -m src.ingestion --species "Mycobacterium tuberculosis" --max-genomes 20
docker compose run --rm pipeline python -m src.features --k 31
docker compose run --rm pipeline python -m src.model --antibiotic isoniazid
docker compose run --rm pipeline python -m src.interpret --top-n 50
```

On macOS, host `import xgboost` often fails without OpenMP (`brew install libomp`). Prefer the image.

Local conda (optional):

```bash
mamba env create -f environment.yml
mamba activate amr-kmer
python -m pytest
```

## What this POC actually measured

Cohort: **20** BV-BRC *M. tuberculosis* assemblies. Target: **isoniazid** (11 susceptible / 9 resistant after majority-vote collapse). Features: **20,000** highest-variance 31-mers from **4,859,399** unique k-mers (full matrix ~655 MiB CSR; unfiltered XGBoost OOMs in Docker, exit 137). CV: **9-fold** stratified (clamped from 10).

| Metric | OOF value |
|---|---|
| Accuracy | 12/20 = 60% |
| Balanced accuracy / macro F1 | ~0.60 |
| ROC-AUC | ~0.69 |

Always predicting susceptible would be **55%**. AUC 0.69 is only modestly above chance. With n=20 and p=20,000 these numbers are **noisy and not generalizable**. Use them to show the pipeline runs, not to claim a validated INH predictor.

Confusion matrix (OOF): 7 true susceptible / 5 true resistant correct; 4+4 errors. See `data/outputs/confusion_matrix.png`.

TreeSHAP ranks k-mers **inside the 20k selected columns**. High |SHAP| does **not** mean the 31-mer is katG, inhA, or any known marker until you map sequences (BLAST / literature). Treat `shap_top50.csv` as an interpretability demo.

## Data and artifacts

| Path | Contents |
|---|---|
| `data/raw/fasta/{genome_id}.fna` | Contig FASTA |
| `data/raw/phenotypes.csv` | S/I/R panel |
| `data/processed/kmer_matrix.npz` | CSR counts |
| `data/processed/kmer_vocab.parquet` | k-mer strings + uint64 |
| `data/outputs/metrics.json` | OOF metrics |
| `data/outputs/models/xgb_isoniazid.json` | Full-data booster |
| `data/outputs/shap_top50.csv` | Top k-mers by mean \|SHAP\| |
| `data/outputs/shap_summary.png` | Bar plot |

`data/` contents are gitignored.

## Module notes

**Ingestion.** Public BV-BRC Data API (`genome_amr`, cursor pagination). FASTA from `/api/genome_sequence` first; HTTPS FTP is a short-timeout fallback.

**Features.** Canonical KMC (`-fm -ci1`, no `-b`), k=31. Resume via existing dumps.

**Model.** Majority-vote duplicate (genome, drug) rows. `XGBClassifier(tree_method=hist)`. Default `--max-features 20000`.

**Interpret.** Rebuilds the same dense 20×20k matrix, `shap.TreeExplainer`, top 50 by mean |SHAP|.

```bash
python -m src.interpret --antibiotic isoniazid --top-n 50
head data/outputs/shap_top50.csv
```

## Image design

1. **kmc-builder** — micromamba installs Bioconda `kmc` and copies binaries plus conda-forge `libstdc++` (`GLIBCXX_3.4.32` on ARM/Bookworm).
2. **runtime** — `python:3.11-slim-bookworm`, pip `requirements.txt`, non-root user.

## Tests

```bash
python -m pytest tests/test_smoke.py tests/test_ingestion.py tests/test_features.py tests/test_model.py tests/test_interpret.py
```

HTTP and KMC are mocked. Full XGBoost/SHAP fits skip on hosts without OpenMP.

## License / citation

BV-BRC and KMC are third-party resources; follow their terms. Cite BV-BRC and KMC if you publish analyses derived from this pipeline.
