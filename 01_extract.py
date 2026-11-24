# Step 1. Read indresp / hhresp for waves 1-15 and stack into two long files.
# Only the variables used later are kept. Survey missing codes (-1, -2, -7, -8, -9) are NOT recoded here.
import re, time
import pandas as pd
from config import *

ind_pat = re.compile(
    r"^(pidp|hidp|ppid|ivfio|istrtdat[my]"
    r"|scghq[12]_dv|age_dv|sex_dv|hiqual_dv|mastat_dv|ndepchl_dv|health"
    r"|jbstat|jbterm1|fimnlabnet_dv|indsc(us|ub|ui|g2)_xw"
    # annual employment history module
    r"|empchk|empstendm|empstendy4|stendreas\d*"
    r"|jbsamr|jbendm|jbendy4|jbendreas\d*"
    r"|nxtjbendm|nxtjbendy4|nxtendreas\d*|nxtst|nxtstendm|nxtstendy4"
    r"|nextstat\d+|reasend\d+(_\d+)?|statendm\d+|statendy4\d+)$")
hh_keep = ["hidp", "fihhmnnet1_dv", "ieqmoecd_dv", "houscost1_dv", "hhsize", "tenure_dv"]


def read_wave(w, kind, want):
    f = UKHLS / f"{w}_{kind}.dta"
    with pd.read_stata(f, iterator=True, convert_categoricals=False) as rd:
        names = list(rd.variable_labels())
    pre = w + "_"
    strip = lambda n: n[2:] if n.startswith(pre) else n
    cols = [n for n in names if want(strip(n))]
    df = pd.read_stata(f, columns=cols, convert_categoricals=False, convert_missing=False, preserve_dtypes=True)
    df.columns = [strip(c) for c in df.columns]
    df["wave"] = WAVES.index(w) + 1
    return df


ind, hh = [], []
for w in WAVES:
    t0 = time.time()
    a = read_wave(w, "indresp", lambda n: ind_pat.match(n) is not None)
    b = read_wave(w, "hhresp", lambda n: n in hh_keep)
    ind.append(a)
    hh.append(b)
    print(w, a.shape, b.shape, "%.0fs" % (time.time() - t0), flush=True)

ind = pd.concat(ind, ignore_index=True, sort=False)
hh = pd.concat(hh, ignore_index=True, sort=False)
assert not ind.duplicated(["pidp", "wave"]).any()
assert not hh.duplicated(["hidp", "wave"]).any()
ind.to_parquet(WORK / "ind_long.parquet", index=False)
hh.to_parquet(WORK / "hh_long.parquet", index=False)
print("person-waves", len(ind), " household-waves", len(hh))
