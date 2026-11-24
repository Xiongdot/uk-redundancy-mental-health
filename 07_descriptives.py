# Step 7. Descriptive tables: characteristics two waves before the redundancy report (Table 1), shortfall by earlier
# household income, observed screening-positive prevalence (Table 2, left part).
# Means and percentages use the cross-sectional self-completion weight from wave r-2; counts are unweighted.
import numpy as np
import pandas as pd
from config import *
from engine import Stack

S = Stack("cal")
U = S.U
t = U[U.treat == 1].copy()
t["w"] = t.xw.clip(lower=0) + 1e-12
t["above"] = (t.inc_ratio >= 1).astype(float)      # household income at or above the benchmark before


def wm(d, c):
    ok = d[c].notna()
    return np.average(d.loc[ok, c].astype(float), weights=d.loc[ok, "w"])


rows = [("Own earnings as % of household income", "share_earn", 100, 0), ("Income at or above benchmark, %", "above", 100, 1), ("Partner in work, %", "partner_work", 100, 0),
        ("Household income / benchmark", "inc_ratio", 1, 2), ("Living with a partner, %", "has_partner", 100, 0), ("GHQ-12 at r-2", "ghq_m2", 1, 1),
        ("Age", "age", 1, 1), ("Women, %", "female", 100, 0), ("Dependent children, %", "kids", 100, 0), ("Owner-occupier, %", "owner", 100, 0),
        ("Degree, %", "degree", 100, 0), ("Permanent contract, %", "permanent", 100, 0)]
grp = {"All": t, "Smaller or no shortfall": t[t.severe == 0], "Severe shortfall": t[t.severe == 1]}
tab = {"Events (n)": {g: len(d) for g, d in grp.items()}}
for lab, c, sc, dec in rows:
    tab[lab] = {g: round(sc * wm(d, c), dec) for g, d in grp.items()}
    if c == "ghq_m2":
        tab["GHQ-12 at r-2, SD"] = {g: round(float(np.sqrt(wm(d.assign(x=(d.ghq_m2 - wm(d, "ghq_m2")) ** 2), "x"))), 1) for g, d in grp.items()}
T1 = pd.DataFrame(tab).T
T1.to_csv(OUT / "table1.csv")
print(T1.to_string())

# ---- severe shortfall x earlier income
print("\nevents: %d, workers: %d" % (len(t), t.pidp.nunique()))
sev = t[t.severe == 1]
print("severe shortfall: %d events, of which %d in households at/above the benchmark (weighted %.1f%%)" % (len(sev), sev.above.sum(), 100 * wm(sev, "above")))
x = []
for lab, d in (("at or above benchmark", t[t.above == 1]), ("below benchmark", t[t.above == 0])):
    x.append(dict(income=lab, events=len(d), severe=int(d.severe.sum()), pct_severe_weighted=round(100 * wm(d, "severe"), 1)))
x = pd.DataFrame(x)
x.to_csv(OUT / "shortfall_by_income.csv", index=False)
print(x.to_string(index=False))

# ---- observed screening-positive prevalence (binary-scored GHQ-12 >= 4) among event interviews that enter the model
W, _ = S.weights(np.ones(S.N), S.grp3)
use = (S.treat & (W > 0) & (S.obs.sum(1) >= 2))[:, None] & S.obs
wgt = np.repeat(S.xw[:, None], 7, axis=1)
sev7 = np.repeat(S.severe[:, None], 7, axis=1)
p = []
for lab, lo, hi in (("13-60 months before", -60, -13), ("acute window (0-5)", 0, 5)):
    for g, gl in ((0, "smaller or no shortfall"), (1, "severe shortfall")):
        sel = use & (S.m >= lo) & (S.m <= hi) & (sev7 == g)
        p.append(dict(window=lab, group=gl, interviews=int(sel.sum()), pct_case=round(float((S.Y["case"][sel] * wgt[sel]).sum() / wgt[sel].sum()), 1),
                      mean_ghq=round(float((S.Y["ghq"][sel] * wgt[sel]).sum() / wgt[sel].sum()), 2)))
p = pd.DataFrame(p)
p.to_csv(OUT / "observed_prevalence.csv", index=False)
print("\n" + p.to_string(index=False))
