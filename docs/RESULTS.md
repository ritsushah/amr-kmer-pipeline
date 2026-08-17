# POC confusion matrices

Out-of-fold plots for the 20-genome *M. tuberculosis* demo. Metrics and why INH/RIF match are in the [README Results](../README.md#results-20-genome-poc) section. These figures are **not** a clinical report.

**Isoniazid** — 7 true S and 5 true R correct; 4 wrong each way.

![Out-of-fold confusion matrix for isoniazid](figures/confusion_matrix_isoniazid.png)

**Rifampicin** (BV-BRC: rifampin) — same calls as isoniazid on this cohort (identical S/R labels).

![Out-of-fold confusion matrix for rifampicin](figures/confusion_matrix_rifampin.png)

**Pyrazinamide** — 19 labeled genomes; 6 true S and 6 true R correct; 3 S→R and 4 R→S.

![Out-of-fold confusion matrix for pyrazinamide](figures/confusion_matrix_pyrazinamide.png)
