# moadecomp

**Target-null auditing and unsupervised orthogonal subspace deconfounding for single-cell chemical perturbation atlases.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)
<!-- Uncomment after minting DOIs:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
[![Preprint](https://img.shields.io/badge/Preprints.org-DOI-green.svg)](https://doi.org/10.20944/preprintsXXXXXX)
-->

`moadecomp` is the open-source Python package, strict anti-leakage benchmark harness, and end-to-end reproduction repository accompanying:

> **Target-null auditing reveals layered technical artifacts and a shared background subspace dominating perturbation modeling in Tahoe-100M**
> Ryan Tobin (2026)

---

## Key Findings

Auditing Tahoe-100M (`arcinstitute/PIE_tahoe100m`, 50 cancer cell lines x 379 compounds) against DepMap 24Q4 baseline expression, PRISM 24Q2 single-line viability (11,293 drug-cell pairs), Replogle genome-scale K562 and untouched RPE1 Perturb-seq CRISPRi screens, and stereoisomer-resolved ChEMBL v34 / Open Targets clinical records (352 of 359 unique stereoisomers mapped) reveals:

1. **Three layered confounders in Tahoe-100M pseudobulk LFCs:**
   - **Pseudocount and plate-baseline inflation:** Filtering to 5,793 expressed genes and within-plate centering drops random unrelated-drug median cosine similarity 36-fold (`0.4083 -> 0.0113`) and median DEGs from `847` to `315`.
   - **Unpaired cross-plate RT well-barcode artifact:** Across unpaired plate triplets, unrelated drugs sharing the exact same physical well position exhibit a median cosine of `0.1329` vs. `0.0066` for mismatched wells at matched `n = 10` cell-line consensus (`p < 1e-5`; `0.1052` vs. `-0.0011` across all 50 lines), accounting for apparent within-triplet cross-dose persistence (`0.1304`) while independent cross-triplet salt replicates collapse (`-0.0177`).
   - **Causal identification of atlas PC1-PC3 as target-independent background:** Principal-angle analysis between the 5-D target-null SVD (`U_null5`, fit where canonical targets have DepMap `log2(TPM+1) <= 1.0`) and the full 379-drug atlas SVD (`U_all5`) yields principal cosines of `0.995`, `0.916`, and `0.827` (global-mean cosine `0.978`; UMI-depth slope cosine `0.880`). Total nuisance energy accounts for `21.43%` median per-cell energy pan-atlas (`21.19%` 5-D target-null + `0.14%` rank-1 PRISM viability).

2. **Universal background-subspace shortcuts across predictive architectures (165 H100 GPU runs + Ridge):**
   - Across strict zero-leakage splits (`murcko_scaffold`, `target_family`, `plate_batch`, `cell_line`, `organ`) spanning Ridge, Morgan/ChemBERTa-2 MLPs, fine-tuned ChemBERTa-2 transformers, and a leak-free cell-conditioned dual encoder (`17,719` `(drug, cell)` profiles), models concentrate `78%-96%` of predicted energy (`1.47x-3.55x` ground truth) into the 5-D nuisance subspace.
   - Label-shuffled negative controls reproduce `93%-95%` of unshuffled raw Pearson `r`, raw `r` falls monotonically with increasing dose (`0.405` at `0.05 uM` to `0.368` at `5.0 uM`) even as true drug discrimination rises, and dual-encoder transfer to unseen cell lines/organs (`PDS 0.756-0.765`) reflects memorized drug identity and static cell-line offsets rather than drug-by-cell interactions (`Cell_Int_r = 0.014-0.030` on unseen cells/organs; `0.028-0.048` on unseen drugs).

3. **Label-free orthogonal subspace projection rescues discrimination and cross-modality retrieval:**
   - Fixed global-mean subtraction (`GlobalMeanSub`) degrades CRISPRi Mean Reciprocal Rank (MRR) 18-fold in K562 and 52-fold in RPE1 by over-subtracting modest-amplitude potent drugs.
   - Fold-isolated orthogonal projection (`I - U_k U_k^T`) using unsupervised `AllDrugs_SVD_k5` consistently improves strict within-fold PDS over raw predictions and rank-1 mean projection (`GlobalMeanProj_k1`), calibrates shuffled controls at chance (`0.480-0.513`), and lifts salt-deduplicated, unique-target cluster-bootstrapped CRISPRi retrieval on untouched RPE1 (active targets: mean percentile rank `0.556` raw and `0.508` expressed to `0.751` OOF and `0.776` frozen deployment, BH-FDR `q = 0.0025` vs. raw), with a documented rank-1 (`k = 1`) vs. rank-5 (`k = 5`) MRR-recall trade-off.

4. **Translational boundaries:**
   - Tahoe-100M predicts out-of-fold PRISM drug cytotoxicity (`murcko_scaffold` AUROC `0.762`) but not within-drug sensitivity across unseen cell lines (`median rho = -0.028`).
   - Strict multi-database union target filtering reduces apparent target-null PRISM killers from 7 to 2 at `log2(TPM+1) <= 1.0` and 0 at `<= 0.05`, and bulk nuisance energy does not predict FDA black-box warnings or withdrawals within approved drugs (`p = 0.422`).

---

## Installation

Requires Python 3.11+. Using [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/ryan-tobin/moadecomp.git
cd moadecomp
uv venv --python 3.11
source .venv/bin/activate

# Core package + dev/bio extras (RDKit, AnnData/Scanpy, pytest, ruff, mypy)
uv pip install -e ".[bio,dev]"

# Optional: GPU / Modal extras (PyTorch, Transformers, Modal)
uv pip install -e ".[gpu]"
```

Verify installation, schema configs, and anti-leakage unit tests:

```bash
moadecomp info
moadecomp verify-config
pytest -v
```

---

## Reproducing All Audits, Figures, and Tables

### 1. Download public open-access datasets (SHA-256 verified)

All source URLs and releases are pinned in [`configs/data_manifest.yaml`](configs/data_manifest.yaml):

```bash
moadecomp fetch-tahoe
moadecomp fetch-pie
moadecomp fetch-external
moadecomp fetch-replogle
```

### 2. Run the full local pipeline

```bash
bash scripts/reproduce_all.sh
```

This runs curation, strict zero-leakage split generation (`murcko_scaffold`, `target_family`, `plate_batch` with plate-triplet grouping, `cell_line`, `organ`), discovery/artifact/plate-control audits, PRISM deconvolution, Replogle K562 and untouched RPE1 cross-modality retrieval, shortcut and rigor audits, clinical safety curation, and generates all 6 publication figures (`results/figures/*.png, *.pdf`) and main summary tables (`results/tables/Table1_*.md`, `Table2_*.md`).

### 3. Optional: Cloud H100 neural & dual-encoder sweep (165 GPU runs on Modal)

```bash
moadecomp prep-gpu-bundle
modal run scripts/modal_neural_sweep.py
moadecomp make-figures
```

The finalized GPU sweep outputs (`results/rigor/modal_gpu_sweep_summary.json` and `modal_gpu_per_seed.csv`) are included in this repository so `moadecomp make-figures` reproduces all manuscript figures and tables directly without re-running cloud GPUs.

---

## Repository Structure

```text
moadecomp/
├── configs/
│   ├── data_manifest.yaml         # Pinned open-access data URLs & tiers
│   └── experiment_default.yaml    # Seeds, thresholds, split & CV parameters
├── scripts/
│   ├── reproduce_all.sh           # End-to-end local reproduction pipeline
│   └── modal_neural_sweep.py      # 165-run NVIDIA H100 GPU benchmark sweep (Modal)
├── src/moadecomp/
│   ├── cli.py                     # Typer CLI entry points
│   ├── data/                      # Downloaders, schema inspection, 1:1 canonical curation
│   ├── features/                  # Leak-proof splits (Murcko, target family, plate triplet, cell, organ)
│   ├── models/                    # Orthogonal subspace decomposers & PRISM viability decomposer
│   ├── eval/                      # Target-null, artifact, RT-well, PRISM, Replogle, shortcut, rigor & clinical audits
│   └── viz/figures.py             # Publication figures (Figs. 1-6) & Tables 1-2 generator
├── results/
│   ├── discovery/                 # Target-null, pseudocount, & RT well-barcode audit summaries
│   ├── benchmarks/                # PRISM, Replogle K562, and linear/MLP shortcut benchmarks
│   ├── rigor/                     # Subspace geometry, rank sweeps, QC regression, & 165-run GPU outputs
│   ├── validation/                # Untouched RPE1 external retrieval & Supplementary Table S2
│   ├── tables/                    # Table 1 & Table 2 (Markdown / CSV)
│   └── figures/                   # Figures 1-6 (300-DPI PNG + vector PDF)
└── tests/                         # Unit & strict anti-leakage test suite
```

---

## Key Outputs Included in `results/`

- **Figures 1-6:** `results/figures/fig1_target_null_mirage.png` through `fig6_rigor_clinical_audit.png` (and matching vector `.pdf` files)
- **Main Tables:** `results/tables/Table1_shortcut_and_pds_benchmark.md` and `Table2_cross_modality_retrieval.md`
- **Supplementary Table S2:** `results/validation/Supplementary_Table_S2_pan_atlas_moadecomp.csv` (pan-atlas 379-drug nuisance decomposition, target strata, and stereoisomer-resolved clinical safety catalog)

---

## Citation

If you use `moadecomp` or the Tahoe-100M audit protocols in your work, please cite:

```bibtex
@article{tobin2026moadecomp,
  title   = {Target-null auditing reveals layered technical artifacts and a shared background subspace dominating perturbation modeling in Tahoe-100M},
  author  = {Tobin, Ryan},
  year    = {2026},
  note    = {Preprint. Code and archived outputs: https://github.com/ryan-tobin/moadecomp}
}
```

## License

Released under the [MIT License](LICENSE). All upstream datasets (Tahoe-100M / `PIE_tahoe100m`, DepMap 24Q4, PRISM 24Q2, Replogle Perturb-seq, ChEMBL v34, and Open Targets) remain subject to their respective open-access licenses.