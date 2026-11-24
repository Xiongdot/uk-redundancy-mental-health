# Step 5. Primary stacked DiD and the paired analysis by employment pathway, with the cluster bootstrap.
#
#   python 05_models.py [rule] [reps] [workers]
#       rule     cal (default) | postend
#       reps     bootstrap draws (paper: 20000 for cal, 10000 for postend)
#       workers  processes
#
# Every draw resamples the linked clusters, re-estimates the balancing weights, refits the models and
# recomputes the control changes for the paired analysis. Draw r uses seed 910000 + r, so results are reproducible
# and a shorter run is a prefix of a longer one.
import sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd
from config import *
from engine import Stack, WINDOWS
from funcs import wmean, boot_summary

NDRAW = {"pair|": 3000, "peri|": 5000}
S = None


def init(rule):
    global S
    S = Stack(rule)


def cells(o, key, tau, w, ok):
    """2 x 2: recorded gap (0/1) x severe shortfall (0/1)"""
    gap, sev = S.gap, S.severe
    c = {}
    for g in (0, 1):
        for s in (0, 1):
            sel = ok & (gap == g) & (sev == s)
            c[g, s] = o[f"{key}|gap{g}|severe{s}"] = wmean(tau[sel], w[sel])
        o[f"{key}|gap{g}|diff"] = c[g, 1] - c[g, 0]
        o[f"{key}|gap{g}|all"] = wmean(tau[ok & (gap == g)], w[ok & (gap == g)])
    o[f"{key}|interaction"] = o[f"{key}|gap1|diff"] - o[f"{key}|gap0|diff"]
    o[f"{key}|all|gap_diff"] = o[f"{key}|gap1|all"] - o[f"{key}|gap0|all"]


def one(rep):
    o = {"rep": rep}
    f = S.counts(rep)[S.clu]
    W, o["eb_gap"] = S.weights(f, S.grp3)
    tr = S.treat
    share = float((f * S.xw * S.severe)[tr].sum() / (f * S.xw)[tr].sum())     # weighted share of events with severe shortfall
    o["share_severe"] = share

    for name in WINDOWS:
        res = S.fit(W, name, S.severe[:, None], ys=("ghq", "case"), fx=f)
        for y in ("ghq", "case"):
            names, T = res[y]
            for j, win in enumerate(names):
                k = f"{name}|{y}|{win}"
                o[k + "|comparison"], o[k + "|severe"], o[k + "|diff"] = T[j, 0], T[j, 0] + T[j, 1], T[j, 1]
                o[k + "|all"] = T[j, 0] + share * T[j, 1]
    for y in ("ghq", "case"):   # acute window against the six months just before the job ended
        for q in ("comparison", "severe", "diff", "all"):
            o[f"main|{y}|acute-pre6|{q}"] = o[f"main|{y}|acute|{q}"] - o[f"main|{y}|pre6|{q}"]
            o[f"m0|{y}|m1_5-pre6|{q}"] = o[f"m0|{y}|m1_5|{q}"] - o[f"m0|{y}|pre6|{q}"]

    # paired: change from the previous wave to the acute interview, net of the matched control change
    P = S.pair_setup()
    tau = S.pair(W, S.grp3)
    w = f * S.xw
    ok = P["ok"] & ~np.isnan(S.gap) & ~np.isnan(tau["ghq"])
    cells(o, "pair|ghq", tau["ghq"], w, ok)
    cells(o, "pair|case", tau["case"], w, ok)
    cells(o, "pair_m1_5|ghq", tau["ghq"], w, ok & (P["mf"] >= 1))      # interview after the job-ending month
    return o


def chunk(reps):
    return [one(r) for r in reps]


if __name__ == "__main__":
    rule = sys.argv[1] if len(sys.argv) > 1 else "cal"
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    nw = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    t0 = time.time()

    init(rule)
    # sample counts (unweighted)
    P = S.pair_setup()
    W, gap = S.weights(np.ones(S.N), S.grp3)
    nobs = S.obs.sum(1)
    inmod = S.treat & (W > 0) & (nobs >= 2)
    ac = inmod & (S.obs & (S.m >= 0) & (S.m <= 5)).any(1)
    print(f"rule = {rule}")
    print("events %d | positive weight %d | with GHQ in the acute window %d (severe %d, comparison %d)" % (
        S.treat.sum(), (S.treat & (W > 0)).sum(), ac.sum(), (ac & (S.severe == 1)).sum(), (ac & (S.severe == 0)).sum()))
    print("largest balance gap in the observed sample: %.1e" % gap)
    tau = S.pair(W, S.grp3)["ghq"]
    okp = P["ok"] & ~np.isnan(S.gap) & ~np.isnan(tau)
    print("paired sample %d: " % okp.sum() + ", ".join("gap%d/severe%d n=%d" % (g, s, (okp & (S.gap == g) & (S.severe == s)).sum()) for g in (0, 1) for s in (0, 1)))

    todo = [list(range(a, min(a + 50, reps + 1))) for a in range(0, reps + 1, 50)]
    res = []
    if nw <= 1:
        for c in todo:
            res += chunk(c)
    else:
        with mp.Pool(nw, initializer=init, initargs=(rule,)) as pool:
            for i, r in enumerate(pool.imap(chunk, todo)):
                res += r
                if i % 40 == 0:
                    print("  draws done: %d  (%.0f s)" % (len(res) - 1, time.time() - t0), flush=True)
    R = pd.DataFrame(res).sort_values("rep")
    R.astype({c: "float32" for c in R.columns if c != "rep"}).to_parquet(WORK / f"draws_{rule}.parquet", index=False)
    # intervals: all draws, except the two families below where the paper used the first 3000 / 5000 draws
    parts = []
    for c in [c for c in R.columns if c != "rep"]:
        n = next((v for k, v in NDRAW.items() if c.startswith(k)), reps)
        parts.append(boot_summary(R.loc[R.rep <= n, ["rep", c]]))
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "rule", rule)
    out.to_csv(OUT / f"models_{rule}.csv", index=False)

    show = ["main|ghq|acute|comparison", "main|ghq|acute|severe", "main|ghq|acute|diff", "main|ghq|acute|all", "main|ghq|pre6|diff", "main|ghq|acute-pre6|diff",
            "m0|ghq|m1_5|diff", "peri|ghq|peri|diff", "main|case|acute|diff", "pair|ghq|gap1|diff", "pair|ghq|gap0|diff", "pair|ghq|interaction"]
    print(out.set_index("key").loc[show, ["est", "lo", "hi", "reps"]].round(2).to_string())
    print("share of draws where some cell missed the balance tolerance: %.3f" % (R[R.rep > 0].eb_gap > 1e-8).mean())
    print("%.0f s" % (time.time() - t0))
