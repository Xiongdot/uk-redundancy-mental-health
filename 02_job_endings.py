# Step 2. One row per job ending reported in the annual employment history (waves 2-15).
#
# Where a job ending can be recorded:
#   A  empchk == 2      no longer in the job held at the last interview        -> stendreas*, empstend date
#   B  jbsamr == 2      in work throughout but with a different employer        -> jbendreas*, jbend date
#   C  nxtjbend*        a job that started after the last interview and ended   -> nxtendreas*, nxtjbend date
#   D  statend{k}       later employment spells in the history loop             -> reasend*, statend date
#
# !! the reason variables change format at wave 7.
#    waves 2-6: one code per ending (stendreas, jbendreas, nxtendreas, reasend{spell})
#    wave 7 on: tick-all-that-apply, one 0/1 variable per reason (stendreas3, ..., reasend{reason}_{spell})
#    In waves 2-6 the number after "reasend" is the SPELL, not the reason (the variable labels are confusing here).
import numpy as np
import pandas as pd
from config import *

I = pd.read_parquet(WORK / "ind_long.parquet")

codes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 97]
INVOL = {3: "redundant", 4: "dismissed", 5: "temp_ended"}


def ym(y, m):
    y = pd.to_numeric(y, errors="coerce")
    m = pd.to_numeric(m, errors="coerce")
    out = y * 12 + (m - 1)
    out[(y < 1900) | y.isna() | (m < 1) | (m > 12) | m.isna()] = np.nan
    return out


def reasons(s, w, single, multi):
    out = pd.DataFrame(False, index=s.index, columns=list(INVOL.values()))
    asked = pd.Series(False, index=s.index)
    if w <= 6:
        if single in s:
            v = s[single]
            asked = v > 0
            for c, nm in INVOL.items():
                out[nm] = v == c
    else:
        for c in codes:
            col = multi.format(c)
            if col not in s:
                continue
            asked = asked | (s[col] >= 0)
            if c in INVOL:
                out[INVOL[c]] = s[col] == 1
    return out, asked


def block(s, w, route, yy, mm, why):
    t = pd.DataFrame({"pidp": s.pidp, "wave": w, "route": route, "yy": s[yy], "mm": s[mm]}, index=s.index)
    return pd.concat([t, why], axis=1)


rows = []
for w in range(2, 16):
    d = I[I.wave == w]

    s = d[d.empchk == 2]
    r, _ = reasons(s, w, "stendreas", "stendreas{}")
    rows.append(block(s, w, "A", "empstendy4", "empstendm", r))

    s = d[d.jbsamr == 2]
    r, _ = reasons(s, w, "jbendreas", "jbendreas{}")
    rows.append(block(s, w, "B", "jbendy4", "jbendm", r))

    s = d[d.nxtjbendy4.notna() & ((d.nxtjbendy4 > 0) | d.nxtjbendy4.isin([-1, -2]))]
    r, _ = reasons(s, w, "nxtendreas", "nxtendreas{}")
    rows.append(block(s, w, "C", "nxtjbendy4", "nxtjbendm", r))

    for k in range(1, 11):
        v = f"statendy4{k}"
        if v not in d:
            continue
        s = d[d[v].notna() & (d[v] > -8)]
        if len(s) == 0:
            continue
        r, asked = reasons(s, w, f"reasend{k}", "reasend{}_" + str(k))
        # the spell that ended was a job only if a reason for leaving was asked
        rows.append(block(s[asked], w, "D", v, f"statendm{k}", r[asked]))

E = pd.concat(rows, ignore_index=True)
E["event_ym"] = ym(E.yy, E.mm)      # months since year 0, i.e. year*12 + month-1
E["invol"] = E.redundant | E.dismissed | E.temp_ended

# interview month at the reporting wave and at the previous interview
tm = I[["pidp", "wave", "istrtdaty", "istrtdatm", "jbstat"]].copy()
tm["int_ym"] = ym(tm.istrtdaty, tm.istrtdatm)
tm = tm.sort_values(["pidp", "wave"])
g = tm.groupby("pidp")
tm["prev_wave"] = g.wave.shift(1)
tm["prev_int_ym"] = g.int_ym.shift(1)
tm["prev_jbstat"] = g.jbstat.shift(1)
E = E.merge(tm[["pidp", "wave", "int_ym", "prev_wave", "prev_int_ym", "prev_jbstat"]], on=["pidp", "wave"], how="left")

# usable = month known, date not more than 2 months outside the two interviews, interviewed at the previous wave as an employee
dated_ok = E.event_ym.notna() & (E.event_ym - E.prev_int_ym >= -2) & (E.int_ym - E.event_ym >= -2)
E["usable"] = dated_ok & (E.wave - E.prev_wave == 1) & (E.prev_jbstat == 2)

E = E[["pidp", "wave", "route", "event_ym", "redundant", "invol", "usable"]]
E.to_parquet(WORK / "job_endings.parquet", index=False)

# 21st edition: 52,853 endings, 4,478 usable redundancies (before the sample restrictions in step 4)
print("job endings:", len(E))
print(pd.crosstab(E.route, [E.redundant, E.usable]))
print("usable redundancies by wave:", E[E.redundant & E.usable].groupby("wave").size().to_dict())
