# -*- coding: utf-8 -*-
"""Tables 1 and 2 | Benign-lesion composition and old-versus-new delivery consistency.

Optional inputs (not redistributed with this repository; see data/README.md):
    $PAN16S_RAW/clinical_export_benign_disease.xlsx   clinical workbook, sheet "SQL Results"
    $PAN16S_RAW/species_all_previous_delivery.csv     species table of the earlier delivery
Outputs: results/table_benign_composition.csv, results/release_consistency.csv
Shared helpers come from common.py at the repo root.
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
import re
from scipy import stats

import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
from scipy import stats

for _f in (CLINICAL_XLSX, OLD_SPECIES):
    if not os.path.exists(_f):
        raise SystemExit("Optional input not found: %s\n"
                         "Set PAN16S_RAW to a directory containing clinical_export_benign_disease.xlsx\n"
                         "and species_all_previous_delivery.csv (see data/README.md)." % _f)

m = load_meta()
S = pd.read_csv(os.path.join(DATA, "species_rel.csv"), index_col=0).T.loc[m.index]

def norm(x):
    if pd.isna(x): return None
    try: return "S%d" % int(round(float(str(x).strip())))
    except Exception:
        s = re.sub(r"\D", "", str(x)); return "S"+s if s else None
CLINICAL_XLSX = os.path.join(RAW, "clinical_export_benign_disease.xlsx")
OLD_SPECIES = os.path.join(RAW, "species_all_previous_delivery.csv")

# ---------- 1) benign composition ----------
bd = pd.read_excel(CLINICAL_XLSX, sheet_name="SQL Results")
bd["sid"] = bd["检测管子编号"].map(norm)
ben = list(m[m.group == "Benign"].index)
b = bd[bd.sid.isin(set(ben))].drop_duplicates("sid")
diag = b["出院主诊断"].astype(str)
def organ(s):
    for k, v in [("甲状腺","Thyroid"),("乳腺","Breast"),("宫颈","Cervix"),("卵巢","Ovary"),
                 ("食管","Oesophagus"),("结直肠","Colorectal"),("结肠","Colorectal"),("直肠","Colorectal"),
                 ("胃","Gastric"),("肺","Lung")]:
        if k in s: return v
    return "Other"
b["organ"] = diag.map(organ)
print("== benign n=%d linked" % len(b))
print(b["organ"].value_counts().to_string())
print("\nOther organ, raw diagnoses:")
print(diag[b.organ == "Other"].value_counts().head(15).to_string())
print("\nAll top raw diagnoses:")
print(diag.value_counts().head(15).to_string())
b[["sid","organ","出院主诊断"]].to_csv(os.path.join(RES, "table_benign_composition.csv"), index=False, encoding="utf-8")

# ---------- 2) release consistency ----------
old = pd.read_csv(OLD_SPECIES, index_col=0)
panel = [c for c in S.columns if c in set(old.index)]
common = [s for s in S.index if s in set(old.columns)]
print("\npanel in old deep table: %d/%d ; overlapping samples: %d" % (len(panel), S.shape[1], len(common)))
det_new = (S.loc[common, panel] > 0).sum(axis=1)
det_old = (old.loc[panel, common] > 0).sum(axis=0).reindex(common)
cmp_ = pd.DataFrame({"det_old": det_old.values, "det_new": det_new.values,
                     "group": m.loc[common, "group"].astype(str).values, "year": m.loc[common, "year"].values},
                    index=common)
cc = cmp_[(cmp_.group == "Health") & (cmp_.year == 2023)]
print("2023 controls (same samples, old vs new delivery): %.2f -> %.2f detected of %d (Wilcoxon p=%.3g)"
      % (cc.det_old.mean(), cc.det_new.mean(), len(panel), stats.wilcoxon(cc.det_old, cc.det_new).pvalue))
for g in ["Health","Lung","Gastric","Gut","Benign"]:
    for y in [2022, 2023]:
        gg = cmp_[(cmp_.group == g) & (cmp_.year == y)]
        if len(gg) > 15:
            print("   %-7s %d n=%4d  old %.2f -> new %.2f" % (g, y, len(gg), gg.det_old.mean(), gg.det_new.mean()))
cmp_.to_csv(os.path.join(RES, "release_consistency.csv"), encoding="utf-8")
