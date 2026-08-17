# AMR K-mer Pipeline

Modular, containerized pipeline that predicts antimicrobial resistance (AMR) phenotypes from bacterial whole-genome sequences. Canonical k-mers are counted with [KMC](https://github.com/refresh-bio/KMC); genomes and laboratory S/I/R labels come from [BV-BRC](https://www.bv-brc.org/). An XGBoost classifier is evaluated with stratified cross-validation; TreeSHAP ranks the most attributed k-mers.

New to the field? Start with [GETTING_STARTED.md](GETTING_STARTED.md).

**This repository currently ships a 20-genome *Mycobacterium tuberculosis* proof of concept** for three first-line TB drugs (isoniazid, rifampicin, pyrazinamide), not a production or publication-grade resistance predictor.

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

## Results (20-genome POC)

Same assemblies and the same k-mer matrix; **one binary classifier per drug**. Features are the **20,000** highest-variance 31-mers from **4,859,399** unique k-mers (full CSR ~655 MiB; unfiltered XGBoost OOMs in Docker, exit 137). CV is **9-fold** stratified (clamped from 10). BV-BRC spells rifampicin as **rifampin**; `--antibiotic rifampicin` maps to that name.

| Drug | Clinical role | Labeled genomes | S / R | Majority baseline | OOF accuracy | Balanced acc. / macro F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| **Isoniazid (INH)** | First-line; often *katG* / *inhA* in the literature | 20 | 11 / 9 | 55% | 12/20 = **60%** | ~0.60 | ~0.69 |
| **Rifampicin (RIF)** | First-line; typically *rpoB* | 20 | 11 / 9 | 55% | 12/20 = **60%** | ~0.60 | ~0.69 |
| **Pyrazinamide (PZA)** | First-line; often *pncA*; lab DST is noisy | 19 | 9 / 10 | 53% | 12/19 = **63%** | ~0.63 | ~0.73 |

Always-guess-majority is the honest bar. These AUCs are only modestly above chance. With n≈20 and p=20,000 the numbers are **noisy and not generalizable**. Ethambutol (the fourth HRZE drug) is in the phenotype table but was not trained here.

### Why INH and RIF look identical

On this 20-isolate slice, **every isoniazid-resistant genome is also rifampicin-resistant**, and every INH-susceptible genome is RIF-susceptible (9 dual-resistant, 11 dual-susceptible). That is an **MDR vs fully susceptible** pattern, not mono-resistance. The label vector `y` is the same, the k-mer matrix is the same, and the random seed is the same, so the OOF predictions match. The model did **not** learn separate *katG* vs *rpoB* stories. A larger cohort with INH-only or RIF-only resistance would be required to see drug-specific k-mers.

### Why PZA is the useful contrast

PZA labels exist for **19/20** genomes (one isolate has no PZA phenotype). One remaining genome is **S to INH and RIF but R to PZA**. The majority class flips to resistant (10/19). OOF calls: **6** true S and **6** true R correct; **3** S predicted R and **4** R predicted S. That is still a tiny demo — PZA DST is hard in the lab too — but it shows the pipeline is **label-specific**: change `y`, keep the genomes, get a different classifier.

![Out-of-fold confusion matrix for isoniazid](docs/figures/confusion_matrix_isoniazid.png)

![Out-of-fold confusion matrix for rifampicin](docs/figures/confusion_matrix_rifampin.png)

![Out-of-fold confusion matrix for pyrazinamide](docs/figures/confusion_matrix_pyrazinamide.png)

TreeSHAP ranks k-mers **inside the 20k selected columns** for whichever drug you pass to `src.interpret`. High |SHAP| does **not** mean the 31-mer is *katG*, *rpoB*, *pncA*, or any known marker until you map sequences (BLAST / literature).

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
docker compose run --rm pipeline python -m src.model --antibiotic rifampicin
docker compose run --rm pipeline python -m src.model --antibiotic pyrazinamide
docker compose run --rm pipeline python -m src.interpret --antibiotic isoniazid --top-n 50
```

On macOS, host `import xgboost` often fails without OpenMP (`brew install libomp`). Prefer the image.

Local conda (optional):

```bash
mamba env create -f environment.yml
mamba activate amr-kmer
python -m pytest
```

## Other pathogens (CLI only)

The POC is TB, but the code is not TB-specific. `--species` and `--antibiotic` are BV-BRC names; KMC, XGBoost, and TreeSHAP stay the same. You do **not** need new modules for another **bacterium** that already has assemblies and S/I/R rows in BV-BRC.

```bash
docker compose run --rm pipeline python -m src.ingestion \
  --species "Escherichia coli" --max-genomes 50
docker compose run --rm pipeline python -m src.features --k 31
docker compose run --rm pipeline python -m src.model --antibiotic ciprofloxacin
```

Illustrative pairs (not run in this repo; spellings must match BV-BRC):

| Organism | Example `--antibiotic` |
|---|---|
| *Escherichia coli* | `ciprofloxacin`, `ceftriaxone` |
| *Staphylococcus aureus* | `oxacillin`, `vancomycin` |
| *Klebsiella pneumoniae* | `meropenem`, `ciprofloxacin` |
| *Streptococcus pneumoniae* | `penicillin`, `erythromycin` |

`--antibiotic rifampicin` is aliased to BV-BRC `rifampin`. Other synonyms are not mapped: if training says there are no phenotype rows, check the names in `data/raw/phenotypes.csv`. Training still needs **at least two classes** after majority-vote collapse.

This is **bacterial WGS + lab AMR labels**, not a general disease/medication tool (not viruses, cancer panels, or hospital EHR MICs). k=31 is aimed at bacteria. A new species still needs enough balanced S/R genomes and RAM; `--max-features 20000` is the same OOM guard. The 20-genome TB metrics do not transfer.

## Data and artifacts

| Path | Contents |
|---|---|
| `data/raw/fasta/{genome_id}.fna` | Contig FASTA |
| `data/raw/phenotypes.csv` | S/I/R panel |
| `data/processed/kmer_matrix.npz` | CSR counts |
| `data/processed/kmer_vocab.parquet` | k-mer strings + uint64 |
| `data/outputs/metrics_{drug}.json` | OOF metrics for one antibiotic |
| `data/outputs/models/xgb_{drug}.json` | Full-data booster |
| `data/outputs/shap_top50_{drug}.csv` | Top k-mers by mean \|SHAP\| |
| `data/outputs/shap_summary_{drug}.png` | Bar plot |
| `docs/figures/confusion_matrix_*.png` | Committed OOF confusion matrices (shown above) |

`data/` contents are gitignored so a rerun does not dirty git. Small README figures live in `docs/figures/`. `{drug}` is `isoniazid`, `rifampin` (rifampicin), or `pyrazinamide`.

## Module notes

**Ingestion.** Public BV-BRC Data API (`genome_amr`, cursor pagination). FASTA from `/api/genome_sequence` first; HTTPS FTP is a short-timeout fallback.

**Features.** Canonical KMC (`-fm -ci1`, no `-b`), k=31. Resume via existing dumps.

**Model.** Majority-vote duplicate (genome, drug) rows. `XGBClassifier(tree_method=hist)`. Default `--max-features 20000`. `--antibiotic rifampicin` is stored as BV-BRC `rifampin`.

**Interpret.** Rebuilds the same dense 20×20k matrix, `shap.TreeExplainer`, top 50 by mean |SHAP|.

```bash
python -m src.interpret --antibiotic isoniazid --top-n 50
head data/outputs/shap_top50_isoniazid.csv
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
