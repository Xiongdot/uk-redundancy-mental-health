import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def risk_sets(P, E, Eall, waves, lead=12):
    """Redundancy events and their controls for every reporting wave r (one 'stack' per r).

    P     person-wave table with employee / full_int flags
    E     usable job endings (month-dated, consistent with interview dates, employee at r-1)
    Eall  every recorded job ending, usable or not

    event    : first redundancy reported at r, no involuntary job loss at r-3..r-1, full interview as employee at r-1
    control  : full interview as employee at r-1, no involuntary job loss at r-3..r (incl. undated ones at r)
               If they lose a job later (r+1..r+4) they stay in, but only up to `lead` months before that loss.
    """
    ok = P[P.employee & P.full_int]
    emp = set(zip(ok.pidp, ok.wave))
    inv = E[E.invol]
    red = E[E.redundant].sort_values(["pidp", "wave", "event_ym"]).drop_duplicates(["pidp", "wave"])
    inv_all = Eall[Eall.invol]
    keepc = [c for c in ("pidp", "event_ym", "route") if c in red]
    out = []
    for r in waves:
        t = red.loc[red.wave == r, keepc]
        t = t[~t.pidp.isin(inv[inv.wave.between(r - 3, r - 1)].pidp)]
        t = t[np.array([(p, r - 1) in emp for p in t.pidp], dtype=bool)]

        pool = ok[ok.wave == r - 1].pidp
        bad = set(inv[inv.wave.between(r - 3, r)].pidp) | set(red[red.wave.between(r - 3, r)].pidp) | set(inv_all[inv_all.wave == r].pidp)
        c = pd.DataFrame({"pidp": pool[~pool.isin(bad)].values})
        fut = inv_all[inv_all.wave.between(r + 1, r + 4) & inv_all.pidp.isin(c.pidp)]
        c["cens_ym"] = c.pidp.map((fut.event_ym - lead).groupby(fut.pidp).min())
        nd = fut[fut.event_ym.isna()]       # later loss without a month: censor from the wave before the report
        c["cens_w"] = c.pidp.map((nd.wave - 1).groupby(nd.pidp).min())

        u = pd.concat([t.assign(treat=1), c.assign(treat=0)], ignore_index=True)
        u["r"] = r
        out.append(u)
    return pd.concat(out, ignore_index=True)


def clusters(pidp, hh):
    """Connected components: rows are linked if they share a person id or a household key.
    Returns the component number for each row."""
    pid = pd.factorize(pidp)[0]
    hid = pd.factorize(hh)[0]
    n1 = pid.max() + 1
    G = coo_matrix((np.ones(len(pid)), (pid, n1 + hid)), shape=(n1 + hid.max() + 1,) * 2)
    _, comp = connected_components(G, directed=False)
    return comp[pid]


def hh_key(hidp, pidp, prefix=""):
    # household id as a string; people without one are their own household
    h = pd.Series(np.asarray(hidp, dtype=float))
    p = pd.Series(np.asarray(pidp)).astype(str)
    return (prefix + h.fillna(-1).astype("int64").astype(str) + np.where(h.isna(), "_" + p, "")).values


def wmean(x, w):
    ok = ~np.isnan(x) & (w > 0)
    return float((x[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else np.nan


def boot_summary(R):
    """R: one row per replicate, rep 0 = the observed data. Percentile intervals."""
    est = R[R.rep == 0].iloc[0]
    b = R[R.rep > 0]
    rows = []
    for c in R.columns:
        if c == "rep":
            continue
        v = b[c].dropna().values
        if len(v) == 0:
            rows.append(dict(key=c, est=float(est[c])))
            continue
        rows.append(dict(key=c, est=float(est[c]), lo=float(np.quantile(v, .025)), hi=float(np.quantile(v, .975)), se=float(v.std(ddof=1)), reps=len(v)))
    return pd.DataFrame(rows)
