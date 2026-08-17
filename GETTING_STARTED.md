# Getting started

This guide is for someone new to **microbiology**, **machine learning**, or both. It explains what this project is for, how the pieces fit together, and which algorithms it actually uses.

The technical command list lives in [README.md](README.md). Read this file first if the README feels dense.

**Honest starting point:** the current run is a **proof of concept** on **20** *Mycobacterium tuberculosis* genomes. It shows the pipeline works. It is **not** a clinical test and **not** a published resistance predictor.

---

## 1. What problem this solves

Bacteria can stop responding to drugs. That is **antimicrobial resistance (AMR)**. In the lab, a strain is usually called:

- **Susceptible (S)** — the drug still works at a standard dose
- **Intermediate (I)** — in between (this small demo mostly has S and R)
- **Resistant (R)** — the drug is unlikely to work

Those S/I/R calls are the **phenotype**: what the organism *does* in a test.

A **whole-genome sequence** is the DNA of that isolate, written as the letters A, C, G, and T. The idea of this project: maybe the DNA pattern can predict the lab phenotype, so you could one day flag resistance from a sequence instead of waiting only on slow culture tests.

This demo uses:

- Organism: ***Mycobacterium tuberculosis*** (the bacterium that causes tuberculosis)
- Drugs: **isoniazid**, **rifampicin**, and **pyrazinamide** (three of the four first-line TB antibiotics). BV-BRC names rifampicin **rifampin**.

---

## 2. What this project does (one picture)

The software does four jobs, in order:

```mermaid
flowchart LR
  download[Download genomes and lab labels]
  count[Count k-mers in each genome]
  train[Train a classifier]
  explain[Rank which k-mers mattered]
  download --> count --> train --> explain
```

| Step | Everyday meaning | Code |
|---|---|---|
| Download | Get DNA files and S/R labels from a public database | `src/ingestion.py` |
| Count | Turn each genome into “how often does each short DNA word appear?” | `src/features.py` |
| Train | Learn a rule that maps those counts to S vs R | `src/model.py` |
| Explain | List the DNA words the model relied on most | `src/interpret.py` |

---

## 3. Biology primer (only what you need here)

### Genome and FASTA

A **genome** here is the assembled DNA of one bacterial isolate. Files ending in `.fna` are **FASTA**: a header line starting with `>`, then sequence.

DNA uses four bases: **A, C, G, T**.

### k-mers (k = 31)

A **k-mer** is a word of length **k** sliding along the sequence. If k = 3 and the sequence is `ACGT`, the 3-mers are `ACG` and `CGT`.

This project uses **k = 31**: each “word” is 31 letters long. That is long enough to be quite specific, but short enough to count with a tool called **KMC**.

**Canonical** k-mers: DNA has two strands. `ACGT` on one strand is `ACGT` reversed-and-complemented on the other. Canonical counting stores one representative of each pair so we do not double-count the same biological snippet.

### Phenotype vs genotype

- **Phenotype** = lab result (S or R for one drug at a time)
- **Genotype** = DNA

The model never sees gene names. It only sees **k-mer counts**. Known TB genes such as **katG** / **inhA** (isoniazid), **rpoB** (rifampicin), or **pncA** (pyrazinamide) are *not* looked up in advance. If a k-mer from those genes happens to rank highly later, that would need extra work (for example BLAST) to prove. TreeSHAP does not do that proof for you.

---

## 4. How the pipeline runs

Commands are in the [README](README.md). Here is the story behind them.

### Download (BV-BRC)

**BV-BRC** is a public bioinformatics resource. The pipeline asks it for:

- AMR phenotype rows (which isolate, which drug, S or R)
- Matching genome FASTA files

Those land in `data/raw/`.

### Count (KMC)

**KMC** counts canonical 31-mers in each FASTA. Results are stacked into a **matrix**:

- **Rows** = genomes (20 in this POC)
- **Columns** = distinct 31-mers (about **4.86 million** here)

Most entries are counts. Many k-mers appear in almost every TB genome, so the table is huge.

**Why keep only 20,000 k-mers for training?** Twenty genomes and millions of columns is **p ≫ n** (far more features than samples). Fitting XGBoost on all columns ran the container out of memory. The code keeps the **20,000 k-mers with the highest variance** (the ones that differ most across isolates). That is a practical cap, not a biological filter.

### Train (one drug at a time)

Each genome ID is joined to that drug’s S/R label. Duplicate lab rows are collapsed by majority vote. Then a classifier tries to predict R vs S from the 20,000 counts. Isoniazid, rifampicin, and pyrazinamide are **separate** models on the **same** k-mer matrix. In this 20-genome download, isoniazid and rifampicin labels happen to match isolate-for-isolate, so those two models look the same; pyrazinamide does not. Details are in the README Results section.

### Explain (TreeSHAP)

After training, **TreeSHAP** scores how much each of those 20,000 k-mers pushed the prediction toward resistant or susceptible. The top 50 are written to a table. That list is a **demo ranking**, not a confirmed list of resistance mutations.

---

## 5. Machine learning, explained simply

This repo uses **supervised learning**: we already know the answer (S or R) for each training genome, and we ask the computer to copy that mapping.

It is **binary classification**: two classes, Resistant vs Susceptible.

### Features vs labels

- **Features** = the numbers the model is allowed to look at (k-mer counts)
- **Label** = what we want to predict (S or R)

The full count table is stored in a **sparse matrix** (only non-zeros kept, to save RAM). For the 20,000-column subset we convert to a small dense table for XGBoost.

### XGBoost (gradient-boosted trees)

This project does **not** use a neural network and does **not** use a standalone random forest. The classifier is **XGBoost**: many **decision trees** stacked together.

A **decision tree** is a flowchart of yes/no questions (“is k-mer #17’s count above 2?”). One tree is weak. **Gradient boosting** builds trees **one after another**; each new tree tries to fix the mistakes of the previous ones. The final score is the sum of those trees. That ensemble is what we train in `src/model.py`.

### Stratified cross-validation

With only 20 labeled genomes we cannot hold out a large test set. **Cross-validation (CV)** splits the 20 into folds: train on most, test on a few, rotate until every genome was tested once.

**Stratified** means each fold keeps a similar S/R mix. There are 9 resistant genomes, so 10-fold CV is impossible (you cannot put a resistant genome in 10 disjoint test sets). The code **clamps to 9 folds**.

**Out-of-fold (OOF)** predictions are those held-out guesses. Metrics in `metrics_{drug}.json` are OOF, not “the model looking at genomes it already memorized” in the CV loop. (A final model is still fit on all labeled genomes for that drug for SHAP.)

### Metrics (and why they are only a demo)

| Idea | Plain meaning | This POC (INH / RIF) |
|---|---|---|
| **Accuracy** | Fraction of genomes guessed correctly | 12/20 = **60%** (PZA: 12/19 ≈ **63%**) |
| **Majority baseline** | Always guess the bigger class | INH/RIF 55% (S); PZA 53% (R) |
| **Balanced accuracy / F1** | Care about both S and R, not only overall percent | about **0.60** (PZA ~0.63) |
| **ROC-AUC** | 0.5 ≈ coin flip; 1.0 = perfect ranking of R vs S | about **0.69** (PZA ~0.73) |

Those scores are only a little above the majority baseline. With ~20 samples they **jump around** if you change a few genomes. Do not treat them as “the model works in the clinic.” See the README for why INH and RIF match and PZA does not.

### TreeSHAP

**SHAP** (SHapley Additive exPlanations) assigns each feature a credit for a prediction, like splitting a team bonus fairly among players. **TreeSHAP** is the version built for tree models such as XGBoost. We report **mean \|SHAP\|**: how large the credit is on average, ignoring sign. Sign (positive vs negative) hints toward resistant vs susceptible, but still is not a gene annotation.

---

## 6. How to read the outputs

After a successful run you will see files under `data/outputs/` (gitignored). The README [Results](README.md#results-20-genome-poc) table summarizes scores; [docs/RESULTS.md](docs/RESULTS.md) has the confusion-matrix plots.

| File | What a beginner should look for |
|---|---|
| `metrics_{drug}.json` | The table of OOF scores for one antibiotic |
| `confusion_matrix_{drug}.png` | Grid of true S/R vs predicted S/R |
| `cv_predictions_{drug}.csv` | One row per genome: true label, guessed label, probabilities |
| `shap_top50_{drug}.csv` | Top DNA words by mean \|SHAP\| — sequences, not gene names |
| `shap_summary_{drug}.png` | Bar chart of those top k-mers |
| `models/xgb_{drug}.json` | The saved XGBoost model |

`{drug}` is `isoniazid`, `rifampin`, or `pyrazinamide`. If `data/outputs/` is empty, training did not finish (for example the container ran out of memory). See the README for the `--max-features` default that avoids that.

---

## 7. What to learn next

- Run more than 20 genomes before trusting metrics.
- Keep a **held-out test set** (or nested CV) so you are not only looking at OOF on a tiny cohort.
- Try another BV-BRC species/drug from the README **Other pathogens** section; some drugs have only one class and cannot be trained.
- Map top SHAP k-mers to genes (BLAST / known AMR catalogs) if you want biology, not just a ranking.
- Learn why **p ≫ n** overfits: more columns than rows makes it easy to “memorize” noise.
- Use [README.md](README.md) for Docker commands, file paths, and module details.

If a term in the README is still unclear, jump back to the matching section here, then return to the commands.
