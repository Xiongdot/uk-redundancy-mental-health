# Harmonised BHPS (waves 1-18, same data collection SN 6614).
# No BHPS observation enters any model here. We only need to know which BHPS-era records belong to the same
# people / households as the UKHLS records, because the bootstrap resamples clusters that were defined
# across both panels (BHPS sample members carried on into UKHLS from wave 2).
# So: the same event/control rules as for UKHLS, with the BHPS variables.
import numpy as np
import pandas as pd
from config import *
from funcs import risk_sets

LET = "abcdefghijklmnopqr"
iv = ["hidp", "istrtdatm", "istrtdaty", "age", "jbstat", "ivfio", "scghq1_dv", "paynu_dv"]
hv = ["hidp", "hhneti", "xphsn", "hhsize", "nkids_dv"]
jv = ["jhsemp", "jhstpy", "jhendm", "jhendy4"]


def rd(w, kind, want):
    f = BHPS / f"b{w}_{kind}.dta"
    pre = f"b{w}_"
    with pd.read_stata(f, iterator=True, convert_categoricals=False) as r:
        names = set(r.variable_labels())
    cols = [c for c in ("pidp",) if c in names] + [pre + c for c in want if pre + c in names]
    d = pd.read_stata(f, convert_categoricals=False, columns=cols)
    d.columns = [c.replace(pre, "") for c in d.columns]
    for c in want:
        if c not in d:
            d[c] = np.nan
    return d


def bhps_units():
    I, H, J = [], [], []
    for i, w in enumerate(LET, start=1):
        I.append(rd(w, "indresp", iv).assign(wave=i))
        H.append(rd(w, "hhresp", hv).assign(wave=i))
        if i >= 2:
            J.append(rd(w, "jobhist", jv).assign(wave=i))
    I, H, J = (pd.concat(x, ignore_index=True) for x in (I, H, J))
    for c in iv[1:]:
        I[c] = pd.to_numeric(I[c], errors="coerce")
    for c in hv[1:]:
        H[c] = pd.to_numeric(H[c], errors="coerce")
    for c in jv:
        J[c] = pd.to_numeric(J[c], errors="coerce")

    P = I.sort_values(["pidp", "wave"]).reset_index(drop=True)
    P["int_ym"] = np.where((P.istrtdaty > 1900) & P.istrtdatm.between(1, 12), P.istrtdaty * 12 + P.istrtdatm - 1, np.nan)
    P["ghq"] = P.scghq1_dv.where(P.scghq1_dv >= 0)
    P["age"] = P.age.where(P.age >= 0)
    P["full_int"] = P.ivfio == 1
    P["employee"] = P.jbstat == 2

    # shortfall measure, BHPS version: weekly net household income (hhneti) -> monthly, usual net pay, net housing costs,
    # modified-OECD scale built from household size and number of children
    B = P.merge(H, on=["hidp", "wave"], how="left")
    hh = (B.hhneti * 52 / 12).where(B.hhneti > 0)
    kids = B.nkids_dv.where(B.nkids_dv >= 0).fillna(0)
    adults = (B.hhsize - kids).clip(lower=1)
    eq = 1 + 0.5 * (adults - 1) + 0.3 * kids
    hc = B.xphsn.where(B.xphsn >= 0)
    own = B.paynu_dv.where(B.paynu_dv >= 0)
    own = own.where(B.jbstat == 2, own.fillna(0.0))
    ahc = (hh - hc) / eq
    med = ahc[B.hidp.notna() & ~B.duplicated(["hidp", "wave"])].groupby(B.wave).median()
    bench = 0.6 * B.wave.map(med) * eq + hc
    P["uncov"] = ((bench - (hh - own).clip(lower=0)).clip(lower=0) / bench).clip(0, 1).values

    # job history: 3 made redundant, 4 dismissed, 5 temporary job ended; employee spells only
    J = J[J.jhstpy.isin([2, 3, 4, 5]) & (J.jhsemp != 2)].copy()
    J["event_ym"] = np.where(J.jhendm.between(1, 12) & (J.jhendy4 > 1900), J.jhendy4 * 12 + J.jhendm - 1, np.nan)
    tp = P.loc[P.full_int | P.ghq.notna() | P.int_ym.notna(), ["pidp", "wave", "int_ym", "jbstat"]].copy()
    g = tp.groupby("pidp")
    tp["prev_wave"], tp["prev_int_ym"], tp["prev_jbstat"] = g.wave.shift(1), g.int_ym.shift(1), g.jbstat.shift(1)
    E = J.merge(tp, on=["pidp", "wave"], how="left")
    E["redundant"] = E.jhstpy == 3
    E["invol"] = E.jhstpy.isin([3, 4, 5])
    ok = E.event_ym.notna() & (E.event_ym - E.prev_int_ym >= -2) & (E.int_ym - E.event_ym >= -2) & (E.wave - E.prev_wave == 1) & (E.prev_jbstat == 2)

    U = risk_sets(P, E[ok], E, range(4, 19))
    U["wave"] = U.r - 2
    U = U.merge(P[["pidp", "wave", "hidp", "age", "uncov"]], on=["pidp", "wave"], how="left")
    U = U[U.uncov.notna() & U.age.between(18, 64)]
    return U[["pidp", "hidp", "r", "treat"]].reset_index(drop=True)


if __name__ == "__main__":
    u = bhps_units()
    print(len(u), u.groupby("treat").size().to_dict())
