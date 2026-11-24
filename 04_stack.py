# Step 4. The stacked analysis sample.
#   units.parquet : one row per person x stack (stack = reporting wave r, 4..15). Exposure and covariates are from wave r-2.
#   arrays.npz    : GHQ etc. at relative waves k = -3..+3 (columns), months since the job ended, covariate matrices
import numpy as np
import pandas as pd
from config import *
from funcs import risk_sets, clusters, hh_key
from bhps_frame import bhps_units

P = pd.read_parquet(WORK / "person_wave.parquet")
E = pd.read_parquet(WORK / "job_endings.parquet")

U = risk_sets(P, E[E.usable], E, range(4, 16))
n_all = int(U.treat.sum())

# ---- exposure + covariates two waves before the report
U["wave"] = U.r - 2
U = U.merge(P.drop(columns=["int_ym", "case12", "full_int", "employee"]).rename(columns={"ghq": "ghq_m2"}), on=["pidp", "wave"], how="left")
U["ghq_m3"] = U[["pidp"]].assign(wave=U.r - 3).merge(P[["pidp", "wave", "ghq"]], on=["pidp", "wave"], how="left").ghq.values
U = U[U.uncov.notna() & U.age.between(18, 64)].reset_index(drop=True)
print("redundancies meeting the event rules: %d, with exposure and aged 18-64: %d" % (n_all, U.treat.sum()))

U["stk"] = U.r
U["female"] = (U.sex == 2).astype(float)
U["degree"] = (U.hiqual == 1).astype(float)
U["owner"] = U.tenure_dv.isin([1, 2]).astype(float)          # owned outright / with mortgage
U["partner"] = U.mastat.isin([2, 3, 10]).astype(float)      # married, civil partner, cohabiting
U["kids"] = (U.ndep > 0).astype(float)
U["permanent"] = (U.jbterm1 == 1).astype(float)
U["illness"] = (U.health == 1).astype(float)
U["log_inc"] = np.log(U.eq_inc.clip(lower=50))
U["hhsize"] = U.hhsize.fillna(U.hhsize.median())
U["xw"] = U.xw.fillna(0.0)

U["cover"] = (U.remaining / U.bench).clip(0, 5)
U["severe"] = (U.uncov >= 0.75).astype(float)                 # remaining income covers <= 25% of the benchmark
U["anygap"] = (U.uncov > 0).astype(float)
U["grp3"] = np.select([U.severe == 1, U.uncov > 0], [2, 1], 0)  # 2 severe, 1 partial, 0 none
U["inc_ratio"] = U.hh_net / U.bench                           # household income relative to the benchmark (before)

N = len(U)
tr = U.treat.values == 1

# ---- outcomes at k = -3..3
ghq, case, mon, work = (np.full((N, 7), np.nan) for _ in range(4))
for j, k in enumerate(range(-3, 4)):
    x = U[["pidp"]].assign(wave=U.r + k).merge(P[["pidp", "wave", "ghq", "case12", "int_ym", "jbstat"]], on=["pidp", "wave"], how="left")
    m = (x.int_ym - U.event_ym).values
    # controls with a later job loss of their own: drop interviews from 12 months before it
    late = (U.cens_ym.notna() & (x.int_ym >= U.cens_ym)).values | (U.cens_w.notna() & (x.wave >= U.cens_w)).values
    use = x.ghq.notna().values & np.where(tr, (m >= -60) & (m <= 60), ~late)
    ghq[use, j] = x.ghq.values[use]
    case[use, j] = (x.case12.values[use] >= 4) * 100.0
    assert x.case12.notna().values[use].all()
    mon[use & tr, j] = m[use & tr]
    work[:, j] = x.jbstat.isin([1, 2]).astype(float).where(x.jbstat > 0).values
obs = ~np.isnan(ghq)

# ---- what happened after the job ended (from the history reported at wave r)
ks = range(1, 11)
hcols = ["pidp", "wave", "nxtst", "nxtstendm", "nxtstendy4"] + [f"nextstat{k}" for k in ks] + [f"statendm{k}" for k in ks] + [f"statendy4{k}" for k in ks]
hist = pd.read_parquet(WORK / "ind_long.parquet", columns=hcols)
d = U.loc[tr, ["pidp", "r", "event_ym", "route"]].merge(hist.rename(columns={"wave": "r"}), on=["pidp", "r"], how="left")
d = d.merge(P[["pidp", "wave", "int_ym"]].rename(columns={"wave": "r"}), on=["pidp", "r"], how="left")


def ym(y, m):
    y, m = pd.to_numeric(y, errors="coerce"), pd.to_numeric(m, errors="coerce")
    return (y * 12 + (m - 1)).where((y > 1900) & m.between(1, 12)).values


n = len(d)
t0, tint = d.event_ym.values.astype(float), d.int_ym.values.astype(float)
ret = np.full(n, np.nan)     # month of first return to work
cens = np.full(n, np.nan)    # last month known to be out of work, if no return is recorded
done = np.zeros(n, bool)
# B: changed employer without leaving work.  A with nxtst == 1: went straight into another job
s = (d.route == "B").values | ((d.route == "A") & (d.nxtst == 1)).values
ret[s], done[s] = t0[s], True
a = (d.route == "A").values
cur = np.where(a & ~done, ym(d.nxtstendy4, d.nxtstendm), np.nan)    # end of the first non-work spell
live = a & ~done & (d.nxtst == 2).values
s = live & np.isnan(cur)       # still in that spell at the interview
cens[s], done[s] = tint[s], True
for k in ks:
    ns = d[f"nextstat{k}"].values
    e = ym(d[f"statendy4{k}"], d[f"statendm{k}"])
    go = live & ~done
    s = go & (ns == 1)                      # next spell is a job
    ret[s], done[s] = cur[s], True
    s = go & (ns == 2) & np.isnan(e)
    cens[s], done[s] = tint[s], True
    s = go & (ns == 2) & ~np.isnan(e)       # another non-work spell with an end date: move on
    cur[s] = e[s]
    s = go & ~np.isin(ns, [1, 2])           # history stops here
    cens[s], done[s] = cur[s], True
U["ret_m"], U["cens_m"] = np.nan, np.nan
U.loc[tr, "ret_m"] = np.clip(ret - t0, 0, None)
U.loc[tr, "cens_m"] = np.clip(cens - t0, 0, None)


def gap_flag(m):
    """1 = recorded gap in paid work, 0 = none, nan = can't tell (routes C/D, or history unusable).
    No dated return in the history: counted as a gap either way; work status at the first interview 0-11 months
    after the job ended only tells us whether they were back by then."""
    ok = obs & (m >= 0) & (m <= 11)
    kf = np.where(ok.any(1), ok.argmax(1), 0)
    out = np.where(ok.any(1) & tr & (U.xw.values > 0), 1 - work[np.arange(N), kf], np.nan)
    nodate = (U.ret_m.isna() & U.cens_m.notna()).values
    r = U.ret_m.values
    with np.errstate(invalid="ignore"):
        path = np.select([tr & (r == 0), tr & ((r >= 1) | (nodate & (out == 0))), tr & nodate & (out != 0)], ["nogap", "gapback", "stillout"], "")
    return path, np.select([path == "nogap", path != ""], [0.0, 1.0], np.nan)


with np.errstate(invalid="ignore"):
    mon_pe = np.where((np.arange(-3, 4)[None, :] < 0) & (mon >= 0), -1.0, mon)   # 'post-end' rule, see 05_models.py
U["path"], U["gap"] = gap_flag(mon)
U["path_pe"], U["gap_pe"] = gap_flag(mon_pe)
# print(pd.crosstab(U.path[tr], U.route[tr]))     # routes C, D and a few A have no usable history -> path ""

# ---- clusters for the bootstrap: same person or same household at r-2, linked across UKHLS and the BHPS-era records
bh = bhps_units()
allp = np.r_[U.pidp.values, bh.pidp.values]
allh = np.r_[hh_key(U.hidp, U.pidp, "ukhls_"), hh_key(bh.hidp, bh.pidp, "bhps_")]
cl = clusters(allp, allh)
U["clu"] = cl[:N]
nclu = int(cl.max()) + 1
U["clu_uk"] = clusters(U.pidp.values, hh_key(U.hidp, U.pidp))      # UKHLS records only (used for the split-sample check)
print("clusters: %d in total, %d with UKHLS records" % (nclu, U.clu.nunique()))

# ---- save
bal = ["age", "female", "degree", "owner", "partner", "kids", "permanent", "illness", "log_inc", "uncov", "anygap", "ghq_m2", "ghq_m3", "has_partner", "share_earn", "hhsize"]
Xb = U[bal].astype(float).copy()
Xb["age2"] = Xb.age ** 2
adj = ["age", "female", "degree", "owner", "partner", "kids", "permanent"]
assert U[adj].notna().all().all()
np.savez_compressed(WORK / "arrays.npz", ghq=ghq, case=case, mon=mon, Xb=Xb.values, Xa=U[adj].astype(float).values, nclu=nclu)
cols = ["pidp", "stk", "treat", "event_ym", "route", "hidp", "xw", "grp3", "severe", "cover", "uncov", "inc_ratio", "share_earn", "has_partner", "partner_work", "hhsize",
        "ghq_m2", "ghq_m3"] + adj + ["illness", "ret_m", "cens_m", "path", "gap", "path_pe", "gap_pe", "clu", "clu_uk"]
U[cols].to_parquet(WORK / "units.parquet", index=False)

t = U[tr]
print("events %d (workers %d), controls entries %d" % (len(t), t.pidp.nunique(), N - len(t)))
print("shortfall group (0 none, 1 partial, 2 severe):", t.groupby("grp3").size().to_dict())
print("events with positive weight:", int((t.xw > 0).sum()))
