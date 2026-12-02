# faecal-dysbiosis-eight-cancers
Shared species-level faecal dysbiosis across eight cancers is smaller than collection-era variation

# Pan-cancer faecal 16S re-analysis — analysis code

Code that reproduces the figures and statistical tables of a re-analysis of faecal 16S rRNA
profiles from **2,857 samples in ten groups** (healthy controls, benign lesions and eight tumour
types), collected in two sequencing eras (2023 NovaSeq, 2025 G99).

Every figure has one script, every statistical test has one script named after the figure it
feeds, and both read and write plain CSV/JSON so the numbers behind each panel can be checked
without re-running anything.

## Repository layout

```
common.py            shared helpers: paths, palette, BH-FDR, CLR, PCoA, PERMANOVA, plot style
config/config.json   group order, group labels and the colour of each group
figures/             one script per figure (fig01 … fig10, figS1, figS2)
stats/               one script per analysis, named for the figure or table it produces
data/README.md       which input tables are needed and what columns they carry
run_all.sh           run every statistics script, then every figure script
requirements.txt     pinned versions used for the submitted figures
```

## Inputs

Paths are read from three environment variables, so nothing in the code is tied to a machine:

| variable | default | contents |
|---|---|---|
| `PAN16S_DATA` | `./data` | `meta.csv` (sample metadata, clinical variables, diversity indices), `species_rel.csv` |
| `PAN16S_RESULTS` | `./results` | derived tables written by `stats/` and read by `figures/` |
| `PAN16S_FIGURES` | `./figures_out` | PDF and PNG output |

`data/README.md` lists the required columns. The sample-level tables are not redistributed here;
see *Data availability* below.

## Reproducing

```bash
pip install -r requirements.txt

export PAN16S_DATA=/path/to/data
export PAN16S_RESULTS=/path/to/results
export PAN16S_FIGURES=/path/to/figures_out

python stats/stat_fig02_alpha_diversity.py   # writes results/alpha_group_coef.csv
python figures/fig02_alpha_diversity.py      # reads it, writes figures_out/Fig2_alpha_diversity.pdf
```

Or run everything in dependency order:

```bash
bash run_all.sh
```

## Figure to code

| Figure | Plot script | Statistics script |
|---|---|---|
| Fig. 1 cohort, demography, clinical phenotype | `figures/fig01_cohort_clinical.py` | `stats/stat_table1_table2_diagnostics.py`, `stats/stat_benign_composition.py` |
| Fig. 2 alpha diversity | `figures/fig02_alpha_diversity.py` | `stats/stat_fig02_alpha_diversity.py` |
| Fig. 3 beta diversity, variance components | `figures/fig03_beta_diversity.py` | `stats/stat_fig03_beta_diversity.py` |
| Fig. 4 composition | `figures/fig04_composition.py` | `stats/stat_fig04_composition.py` |
| Fig. 5 differential species | `figures/fig05_da_volcano.py` | `stats/stat_fig05_differential_abundance.py` |
| Fig. 6 shared signature | `figures/fig06_shared_signature.py` | `stats/stat_fig05_differential_abundance.py` |
| Fig. 7 classification | `figures/fig07_machine_learning.py` | `stats/stat_fig07_machine_learning.py`, `stat_fig07_ml_revision.py`, `stat_fig07_roc_data.py`, `stat_fig07_psm.py` |
| Fig. 8 host phenotype | `figures/fig08_host_phenotype.py` | `stats/stat_fig08_host_phenotype.py` |
| Fig. 9 collection era | `figures/fig09_era_confounding.py` | `stats/stat_fig09_collection_era.py` |
| Fig. 10 inter-tumour similarity | `figures/fig10_intertumour_similarity.py` | `stats/stat_fig10_similarity.py` |
| Fig. S1 Aitchison, prevalence | `figures/figS1_aitchison_prevalence.py` | `stats/stat_figS_supplementary.py` |
| Fig. S2 function, core model | `figures/figS2_function_core_model.py` | `stats/stat_figS_supplementary.py` |
| Tables 1–3, sensitivity | — | `stat_table1_table2_diagnostics.py`, `stat_table2_adjusted_r2.py`, `stat_table3.py`, `stat_sensitivity_extra.py` |

## What each analysis does

* **Alpha diversity** — linear models of Shannon, Simpson, richness and Pielou evenness with age,
  sex, BMI and collection year as covariates, one coefficient per group against healthy controls;
  Benjamini–Hochberg across the nine comparisons.
* **Beta diversity** — Bray–Curtis distances, PCoA, PERMANOVA with 999 permutations and PERMDISP
  with 525 principal axes; distance to the healthy centroid as a per-sample summary.
* **Differential abundance** — centred log-ratio transform of relative abundances, OLS with HC3
  standard errors per species, BH-FDR within each cancer type, and an effect-size comparison
  across tumour types for the shared signature.
* **Variance partition** — unique R² of cancer group, host phenotype and collection era fitted
  jointly, with Ezekiel-adjusted R² to account for the number of predictors.
* **Classification** — random forests (400 trees, `min_samples_leaf=2`, `max_features="sqrt"`)
  under stratified 5-fold cross-validation; the model ladder compares species, genus, routine
  clinical variables and tumour markers, and adds a 1:1 propensity-matched 2023 subset, a
  2023-only evaluation and a cross-era holdout.
* **Host phenotype** — partial Spearman correlations with laboratory variables adjusted for age,
  sex and BMI, BH-FDR across traits, and attenuation of the cancer signal after host adjustment.
* **Era** — era effect inside controls, group effect inside each era, and the joint variance
  partition including era.

## Software

Python 3.10 with numpy 1.23.5, pandas 1.5.3, scipy 1.13.1, matplotlib 3.7.0,
scikit-learn 1.2.1, statsmodels 0.13.5. Figures use Arial/Helvetica at 7–8.5 pt, 180 mm width,
TrueType-embedded PDF.

## Data availability

The repository ships code, not patient data. `meta.csv` and `species_rel.csv` are available from
the corresponding author under the data-use terms of the study; the derived tables in
`results/` are regenerated by the scripts in `stats/`. Two blocks in
`stats/stat_benign_composition.py` additionally need the clinical workbook and the species table
of the earlier delivery — both documented in `data/README.md` and both optional.

## Licence

MIT for the code. The data are not covered by this licence.
