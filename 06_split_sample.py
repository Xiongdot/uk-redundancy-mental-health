# Step 6. How much of the primary contrast could come from having picked the 25% cut-off on the same data?
# 50 random splits of the UKHLS household clusters into halves. In one half pick the cut-off (from the grid) with the largest
# severe-vs-comparison difference in the acute window; then estimate the difference at that cut-off in the other half.
# Both directions -> 100 held-out estimates.
#
#   python 06_split_sample.py [workers]
import sys
import multiprocessing as mp
import numpy as np
import pandas as pd
from config import *
from engine import Stack

CUTS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
NSPLIT = 50
S = None


def init():
    global S
    S = Stack("cal")


def contrast(f, cut):
    g = (S.U.cover.values < cut).astype(int)
    W, _ = S.weights(f, g)                      # weights re-balanced within stack x (below / above this cut)
    names, T = S.fit(W, "main", g[:, None].astype(float), fx=f)["ghq"]
    return T[names.index("acute"), 1]


def split(s):
    clu = S.U.clu_uk.values
    ids = pd.unique(clu)
    rng = np.random.default_rng(9700 + s)
    half = np.isin(clu, rng.choice(ids, size=len(ids) // 2, replace=False))
    out = []
    for a in (True, False):
        fa, fb = (half == a).astype(float), (half != a).astype(float)
        disc = {c: contrast(fa, c) for c in CUTS}
        best = max(disc, key=lambda c: disc[c])
        out.append(dict(split=s, fold=int(a), cut=best, discovery=disc[best], held_out=contrast(fb, best), held_out_at_25=contrast(fb, 0.25)))
    return out


if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    with mp.Pool(nw, initializer=init) as pool:
        R = pd.DataFrame([x for r in pool.map(split, range(NSPLIT)) for x in r])
    R.to_csv(OUT / "split_sample.csv", index=False)
    print("cut-off chosen:", R.cut.value_counts().sort_index().to_dict())
    print("mean held-out difference %.2f (quartiles %.2f, %.2f) | in the half used for selection %.2f | held-out at 0.25 fixed %.2f" % (
        R.held_out.mean(), R.held_out.quantile(.25), R.held_out.quantile(.75), R.discovery.mean(), R.held_out_at_25.mean()))
