# Step 3. Person-wave file: outcome, covariates, weights and the projected-shortfall measure.
#
#   remaining income = household net income - own net labour earnings   (floored at 0)
#   benchmark        = 0.6 x wave median of equivalised after-housing-cost income x household's equivalence scale
#                      + household's own housing costs
#   coverage         = remaining / benchmark ;  severe shortfall = coverage <= 0.25
import numpy as np
import pandas as pd
from config import *

I = pd.read_parquet(WORK / "ind_long.parquet", columns=[
    "pidp", "wave", "hidp", "ppid", "ivfio", "istrtdaty", "istrtdatm", "scghq1_dv", "scghq2_dv", "age_dv", "sex_dv", "hiqual_dv",
    "mastat_dv", "ndepchl_dv", "health", "jbstat", "jbterm1", "fimnlabnet_dv", "indscus_xw", "indscub_xw", "indscui_xw", "indscg2_xw"])
H = pd.read_parquet(WORK / "hh_long.parquet")


def valid(x):
    # negative values are missing codes
    x = pd.to_numeric(x, errors="coerce")
    return x.where(x >= 0)


P = I[["pidp", "wave", "hidp"]].copy()
P["int_ym"] = np.where((I.istrtdaty > 1900) & I.istrtdatm.between(1, 12), I.istrtdaty * 12 + I.istrtdatm - 1, np.nan)
names = {"ghq": "scghq1_dv", "case12": "scghq2_dv", "age": "age_dv", "sex": "sex_dv", "hiqual": "hiqual_dv", "mastat": "mastat_dv", "ndep": "ndepchl_dv",
         "health": "health", "jbstat": "jbstat", "jbterm1": "jbterm1", "ivfio": "ivfio", "ppid": "ppid", "own_lab": "fimnlabnet_dv"}
for new, old in names.items():
    P[new] = valid(I[old])
P["full_int"] = P.ivfio == 1      # full interview (not proxy)
P["employee"] = P.jbstat == 2

# cross-sectional adult self-completion weight. name depends on the wave (ub: w2-5, ui: w6-13, g2: w14-15)
w = I[["indscg2_xw", "indscui_xw", "indscub_xw", "indscus_xw"]]
w = w.where(w > 0)
P["xw"] = w.indscg2_xw.fillna(w.indscui_xw).fillna(w.indscub_xw).fillna(w.indscus_xw)

P = P.sort_values(["pidp", "wave"]).reset_index(drop=True)

# ---- household income, housing costs, benchmark
B = P.merge(H, on=["hidp", "wave"], how="left")
hh = B.fihhmnnet1_dv.where(B.fihhmnnet1_dv > 0)
eq = B.ieqmoecd_dv.where(B.ieqmoecd_dv > 0)
hc = B.houscost1_dv.where(B.houscost1_dv >= 0)
own = B.own_lab.clip(lower=0)

B["ahc"] = (hh - hc) / eq
# median over households (one row each), not persons
med = B[B.hidp.notna()].drop_duplicates(["hidp", "wave"]).groupby("wave").ahc.median()
print("AHC equivalised median by wave:", med.round(0).to_dict())

B["hh_net"] = hh
B["bench"] = 0.6 * B.wave.map(med) * eq + hc
B["remaining"] = (hh - own).clip(lower=0)
B["share_earn"] = (own / hh).clip(0, 1)
B["uncov"] = ((B.bench - B.remaining).clip(lower=0) / B.bench).clip(0, 1)    # share of the benchmark NOT covered
B["eq_inc"] = hh / eq
# print(B[["hh_net", "bench", "remaining", "uncov"]].describe().round(2))

# partner in the household and whether he/she is in paid work
pt = P[["pidp", "wave", "jbstat"]].rename(columns={"pidp": "ppid", "jbstat": "p_jbstat"})
B = B.merge(pt, on=["ppid", "wave"], how="left")
B["has_partner"] = (B.ppid > 0).astype(float)
B["partner_work"] = B.p_jbstat.isin([1, 2]).astype(float).where(B.has_partner == 1, 0.0)

keep = ["pidp", "wave", "hidp", "int_ym", "ghq", "case12", "age", "sex", "hiqual", "mastat", "ndep", "health", "jbstat", "jbterm1", "full_int", "employee", "xw",
        "own_lab", "hh_net", "bench", "remaining", "share_earn", "uncov", "eq_inc", "tenure_dv", "hhsize", "has_partner", "partner_work"]
B[keep].to_parquet(WORK / "person_wave.parquet", index=False)

e = B[B.employee & B.full_int & B.age.between(18, 64)]
print("employee person-waves:", len(e), "| with shortfall measure:", int(e.uncov.notna().sum()))
print("coverage <= 25%%: %.3f | no shortfall: %.3f" % ((e.uncov >= .75).sum() / e.uncov.notna().sum(), (e.uncov == 0).sum() / e.uncov.notna().sum()))
