# Input tables

The scripts read four kinds of input. Sample-level tables are not redistributed with this
repository; point `PAN16S_DATA` at a directory that holds them.

## `meta.csv` — one row per sample, index = sample id

| column | meaning |
|---|---|
| `group` | one of `Health`, `Benign`, `Lung`, `Gastric`, `Gut`, `Breast`, `Thyroid`, `Esophagus`, `Ovary`, `Cervix` |
| `year` | collection year, `2023` (NovaSeq) or `2025` (G99) |
| `age`, `sex`, `bmi`, `sbp`, `dbp` | demographics |
| `hb`, `neut`, `lymph`, `plt`, `cr`, `glu`, `tg`, `tc`, `hdl`, `ldl`, `alt`, `ast`, `alp`, `ggt`, `hba1c` | laboratory values |
| `afp`, `cea`, `ca125`, `ca199` | tumour markers |
| `NLR`, `PLR` | derived ratios |
| `obesity`, `hypertension`, `hyperglycemia`, `highTG`, `lowHDL`, `highLDL`, `anemia`, `MetS` | binary phenotype flags |
| `shannon`, `simpson`, `richness`, `pielou` | alpha-diversity indices |
| `FOBT_pos` | faecal occult blood test |

Chinese-labelled source columns (`年龄`, `性别`, `出院主诊断`, …) may be present; the scripts use
the English names above.

## `species_rel.csv` — samples × species relative abundances

Used by `stats/stat_table1_table2_diagnostics.py` for the richness-shift analysis and by
`stats/stat_fig04_composition.py` for the composition panels. Rows are sample ids, columns are
species names, values are relative abundances summing to 1.

## `results/` — derived tables

Written by `stats/` and read by `figures/`. The main ones:

| file | written by | read by |
|---|---|---|
| `alpha_group_coef.csv` | `stat_fig02_alpha_diversity.py` | `fig02` |
| `pcoa.csv`, `permanova_vs_health.csv`, `permdisp.csv` | `stat_fig03_beta_diversity.py` | `fig03` |
| `composition_*.csv` | `stat_fig04_composition.py` | `fig04` |
| `da_species_<group>.csv` | `stat_fig05_differential_abundance.py` | `fig05`, `fig06` |
| `ml_rev_auc.csv`, `ml_rev_roc.json` | `stat_fig07_roc_data.py` | `fig07` |
| `host_corr_r.csv`, `host_corr_q.csv` | `stat_fig08_host_phenotype.py` | `fig08` |
| `era_sensitivity.csv` | `stat_fig09_collection_era.py` | `fig09` |
| `similarity_*.csv` | `stat_fig10_similarity.py` | `fig10` |
| `variance_partition.csv` | `stat_fig08_host_phenotype.py` | `fig03`, `fig09`, `stat_table2_adjusted_r2.py` |
| `braycurtis.npz` | `stat_fig03_beta_diversity.py` | `stat_table1_table2_diagnostics.py`, `stat_fig09_collection_era.py` |

## Additional abundance tables

Some statistics scripts read group-level tables alongside `species_rel.csv`:

| file | columns | used by |
|---|---|---|
| `genus_all.csv` | samples × genus, relative abundance | `stats/stat_fig04_composition.py` |
| `phylum_rel.csv` | samples × phylum, relative abundance | `stats/stat_manuscript_numbers.py` |

`stats/stat_sensitivity_extra.py` and `stats/stat_benign_composition.py` optionally compare against
the species table of the earlier delivery, read from `$PAN16S_RAW/species_all_previous_delivery.csv`;
those two blocks print a skip message when the file is absent.

## Optional exports (not redistributed)

`stats/stat_benign_composition.py` reads two files from `$PAN16S_RAW` (default `data/raw`):

| file | contents |
|---|---|
| `clinical_export_benign_disease.xlsx` | clinical workbook, sheet `SQL Results`, columns `检测管子编号`, `出院主诊断` |
| `species_all_previous_delivery.csv` | species table of the earlier delivery, used for the old-versus-new consistency check |

Without them that script stops with a message; the rest of the repository is unaffected.