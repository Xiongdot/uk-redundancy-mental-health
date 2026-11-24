# Weights + stacked difference-in-differences + paired changes, written so that one bootstrap replicate is cheap.
#
# Model (y = GHQ-12, unit i in stack s observed at relative waves k = -3..3):
#   y_isk = a_is + d_sk + sum_{k != -2} 1[k] (g_k S_i + X_i't_k) + D_i sum_p 1[m in window p] (b_p + tau_p S_i + X_i'l_p) + e
#   a_is person x stack, d_sk stack x relative wave, S severe shortfall, X covariates (standardised), D redundancy event,
#   m months since the job ended (events only). b_p = change for the comparison group, b_p + tau_p for severe shortfall.
#
# Two things make the bootstrap fast:
#  (1) drawing a cluster twice is the same as giving it frequency weight 2 -> no data are copied
#  (2) the weight is constant within a unit and every regressor is (wave or window dummy) x (unit-level vector z_i),
#      so after taking out the unit mean X'WX is a sum over units of  W_i * M_i (x) z_i z_i'.
#      M_i depends only on which interviews the unit has and which window each falls in -> group units by that pattern.
#  The stack x wave dummies are partialled out at the end (they are the first block of the normal equations).
import numpy as np
import pandas as pd
from config import *

SEED = 910000
KX = [0, 2, 3, 4, 5, 6]     # positions of k = -3,-1,0,1,2,3 ; k = -2 is the reference for the k x covariate terms

# (name, first month, last month). Interviews of event workers outside every window are the reference.
WINDOWS = {
    "main": [("b12", -12, -7), ("pre6", -6, -1), ("acute", 0, 5), ("rec", 6, 23), ("late", 24, 60)],        # ref: 13-60 months before
    "m0": [("b12", -12, -7), ("pre6", -6, -1), ("m0", 0, 0), ("m1_5", 1, 5), ("rec", 6, 23), ("late", 24, 60)],
    "peri": [("b12", -12, -7), ("peri", -6, 5), ("rec", 6, 23), ("late", 24, 60)],
}


def ebal(X, target, bf, f, tol=1e-8, maxit=200):
    """Entropy balancing (Hainmueller 2012): weights as close as possible to the base weights with weighted means of X
    equal to target. bf = frequency x base weight, f = frequency. Newton with step halving. Returns weights (sum 1), max gap."""
    mu = (X * f[:, None]).sum(0) / f.sum()
    sd = np.sqrt((((X - mu) ** 2) * f[:, None]).sum(0) / f.sum())
    sd[sd == 0] = 1
    Z = (X - target) / sd
    lam = np.zeros(Z.shape[1])
    b = bf / bf.sum()
    for _ in range(maxit):
        a = Z @ lam
        w = b * np.exp(a - a.max())
        w /= w.sum()
        g = Z.T @ w
        if np.abs(g).max() < tol:
            break
        Hs = (Z * w[:, None]).T @ Z - np.outer(g, g)
        step = np.linalg.solve(Hs + 1e-9 * np.eye(len(g)), g)
        t = 1.0
        while t > 1e-4:
            a2 = Z @ (lam - t * step)
            w2 = b * np.exp(a2 - a2.max())
            w2 /= w2.sum()
            if np.abs(Z.T @ w2).max() < np.abs(g).max() or t < 2e-4:
                break
            t /= 2
        lam = lam - t * step
    a = Z @ lam
    w = b * np.exp(a - a.max())
    w = w / w.sum()
    return w, float(np.abs(Z.T @ w).max())


class Stack:
    def __init__(self, rule="cal"):
        """rule = 'cal'     months counted by calendar month (primary)
                  'postend' an interview at a wave before the one reporting the redundancy can never count as after the job
                            ended: if it is dated in/after the job-ending month it is moved to month -1"""
        z = np.load(WORK / "arrays.npz")
        U = pd.read_parquet(WORK / "units.parquet")
        self.U, self.N, self.rule = U, len(U), rule
        self.Y = {"ghq": z["ghq"], "case": z["case"]}
        m = z["mon"].copy()
        if rule == "postend":
            with np.errstate(invalid="ignore"):
                m[(np.arange(-3, 4)[None, :] < 0) & (m >= 0)] = -1
        self.m = m
        self.obs = ~np.isnan(self.Y["ghq"])
        nobs = self.obs.sum(1)
        self.Yt = {}
        for y, v in self.Y.items():     # outcome minus the unit's own mean (= person x stack effect)
            mu = np.where(nobs > 0, np.nansum(v, axis=1) / np.maximum(nobs, 1), 0.0)
            self.Yt[y] = np.where(self.obs, v - mu[:, None], 0.0)
        self.Xb = z["Xb"]
        self.nanc = [j for j in range(self.Xb.shape[1]) if np.isnan(self.Xb[:, j]).any()]
        self._Xb = np.nan_to_num(self.Xb, nan=0.0)
        self.Xa = z["Xa"]
        self.mu0, self.sd0 = self.Xa.mean(0), self.Xa.std(0, ddof=1)
        self.Xt = (self.Xa - self.mu0) / self.sd0
        self.treat = U.treat.values == 1
        self.xw = np.nan_to_num(np.where(U.xw.values > 0, U.xw.values, 0.0))
        self.stacks = np.unique(U.stk.values)
        self.sidx = np.searchsorted(self.stacks, U.stk.values)
        self.clu, self.nclu = U.clu.values, int(z["nclu"])
        self.grp3 = U.grp3.values.astype(int)
        self.severe = U.severe.values.astype(float)
        self.gap = (U.gap if rule == "cal" else U.gap_pe).values.astype(float)
        self._D, self._G = {}, {}

    # ------------------------------------------------------------ resampling
    def counts(self, rep):
        """how many times each cluster is drawn in replicate rep (0 = data as observed)"""
        if rep == 0:
            return np.ones(self.nclu)
        pick = np.random.default_rng(SEED + rep).choice(np.arange(self.nclu), size=self.nclu, replace=True)
        return np.bincount(pick, minlength=self.nclu).astype(float)

    # ------------------------------------------------------------ weights
    def _cells(self, grp):
        key = grp.tobytes()
        if key not in self._G:
            cell = self.sidx * (int(grp.max()) + 1) + grp
            o = np.argsort(cell, kind="stable")
            cs = cell[o]
            st = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
            self._G[key] = [o[a:b] for a, b in zip(st, np.r_[st[1:], len(cs)])]
            if len(self._G) > 40:
                self._G.pop(next(iter(self._G)))
        return self._G[key]

    def weights(self, f, grp):
        """f = frequency of each unit (0 = not in this sample). Within stack x grp: event workers keep their survey weight,
        controls are entropy-balanced to the events' weighted covariate means; both scaled to the number of events."""
        X = self._Xb
        for j in self.nanc:     # missing GHQ at r-2 / r-3 -> median of the current sample
            v = self.Xb[:, j]
            ok = ~np.isnan(v) & (f > 0)
            X[:, j] = np.where(np.isnan(v), np.median(np.repeat(v[ok], f[ok].astype(int))), v)
        W = np.zeros(self.N)
        worst = 0.0
        for idx in self._cells(grp):
            fi, tr = f[idx], self.treat[idx]
            t = idx[tr & (self.xw[idx] > 0) & (fi > 0)]
            c = idx[~tr & (self.xw[idx] > 0) & (fi > 0)]
            if len(t) == 0 or f[c].sum() < 5:
                continue
            bw = f[t] * self.xw[t]
            target = (X[t] * bw[:, None]).sum(0) / bw.sum()
            wc, gap = ebal(X[c], target, f[c] * self.xw[c], f[c])
            worst = max(worst, gap)
            W[t] = bw / bw.sum() * f[t].sum()
            W[c] = wc * f[t].sum()
        return W, worst

    # ------------------------------------------------------------ stacked DiD
    def _design(self, name):
        if name in self._D:
            return self._D[name]
        wins = WINDOWS[name]
        nw, N = len(wins), self.N
        ph = np.full((N, 7), -1, dtype=np.int64)
        for j, (_, lo, hi) in enumerate(wins):
            ph[(self.m >= lo) & (self.m <= hi) & self.obs] = j
        # interview pattern of a unit: for each k, 0 = no interview, 1 = interview (reference / control), 2+ = window
        code = np.where(self.obs, ph + 2, 0)
        b = nw + 2
        codes = (code * (b ** np.arange(7))).sum(1)
        pats, inv = np.unique(codes, return_inverse=True)
        q = 7 + nw
        Mp = np.zeros((len(pats), q, q))
        for p, c in enumerate(pats):
            dg = [(int(c) // b ** k) % b for k in range(7)]
            Em = np.zeros((7, q))
            for k, dk in enumerate(dg):
                if dk > 0:
                    Em[k, k] = 1.0
                if dk >= 2:
                    Em[k, 7 + dk - 2] = 1.0
            n = sum(dk > 0 for dk in dg)
            if n >= 2:      # a unit with one interview only identifies its own fixed effect
                s = Em.sum(0)
                Mp[p] = Em.T @ Em - np.outer(s, s) / n
        gkey = self.sidx * len(pats) + inv
        order = np.argsort(gkey, kind="stable")
        gs = gkey[order]
        st = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]])
        en = np.r_[st[1:], N]
        so = self.sidx[order]
        sst = np.searchsorted(so, np.arange(len(self.stacks)))
        R = {}
        for y, yt in self.Yt.items():
            r = np.zeros((N, q))
            r[:, :7] = yt
            for j in range(nw):
                r[:, 7 + j] = (yt * (ph == j)).sum(1)
            R[y] = r[order]
        D = dict(names=[w[0] for w in wins], nw=nw, q=q, Mp=Mp, order=order, st=st, en=en, gstack=gs[st] // len(pats), gpat=gs[st] % len(pats),
                 sst=sst, sen=np.r_[sst[1:], N], R=R, ph=ph)
        self._D[name] = D
        return D

    def fit(self, W, name, mods, ys=("ghq",), fx=None):
        """W unit weights; mods (N, nm) unit-level moderators (col 0 = severe shortfall).
        fx: frequencies for the covariate means at which the comparison-group effect is evaluated.
        Returns {y: (names, T)} with T[window] = [effect at mean covariates, moderator terms...]"""
        D = self._design(name)
        nm = mods.shape[1]
        Z = np.column_stack([np.ones(self.N), mods, self.Xt])
        dz, q, nw, ns = Z.shape[1], D["q"], D["nw"], len(self.stacks)
        d = dz - 1
        Zs, Ws = Z[D["order"]], W[D["order"]]
        ng, nd = ns * 7, 6 * d
        npar = ng + nd + nw * dz
        G = np.zeros((npar, npar))
        rhs = {y: np.zeros(npar) for y in ys}
        cw = np.r_[0.0, np.cumsum(Ws)]
        live = np.flatnonzero(cw[D["en"]] - cw[D["st"]] > 0)
        Sg = np.zeros((len(D["st"]), dz, dz))
        for g in live:
            a, b = D["st"][g], D["en"][g]
            zg = Zs[a:b]
            Sg[g] = (zg * Ws[a:b, None]).T @ zg
        # where each (interview k or window, z component) sits in the parameter vector
        loc = np.full((q, dz), -1, dtype=np.int64)
        for i in range(7):
            if i in KX:
                loc[i, 1:] = ng + KX.index(i) * d + np.arange(d)
        for j in range(nw):
            loc[7 + j, :] = ng + nd + j * dz + np.arange(dz)
        for s in range(ns):
            sel = live[D["gstack"][live] == s]
            if len(sel) == 0:
                continue
            A = np.einsum("gij,gab->iajb", D["Mp"][D["gpat"][sel]], Sg[sel], optimize=True).reshape(q * dz, q * dz)
            lm = loc.copy()
            lm[:7, 0] = s * 7 + np.arange(7)     # stack x k dummies
            lm = lm.ravel()
            v = np.flatnonzero(lm >= 0)
            G[np.ix_(lm[v], lm[v])] += A[np.ix_(v, v)]
            a, b = D["sst"][s], D["sen"][s]
            wz = Zs[a:b] * Ws[a:b, None]
            for y in ys:
                rhs[y][lm[v]] += (D["R"][y][a:b].T @ wz).ravel()[v]
        Agg, Agb, Abb = G[:ng, :ng], G[:ng, ng:], G[ng:, ng:]
        Pg = np.linalg.pinv(Agg, rcond=1e-10, hermitian=True)
        S = Abb - Agb.T @ Pg @ Agb
        ok = np.diag(S) > 1e-10 * np.maximum(np.diag(Abb), 1e-300)
        fx = np.ones(self.N) if fx is None else fx
        shift = ((self.Xa * fx[:, None]).sum(0) / fx.sum() - self.mu0) / self.sd0
        out = {}
        for y in ys:
            rb = rhs[y][ng:] - Agb.T @ (Pg @ rhs[y][:ng])
            beta = np.full(npar - ng, np.nan)
            try:
                beta[ok] = np.linalg.solve(S[np.ix_(ok, ok)], rb[ok])
            except np.linalg.LinAlgError:
                beta[ok] = np.linalg.pinv(S[np.ix_(ok, ok)], hermitian=True) @ rb[ok]
            T = beta[nd:].reshape(nw, dz)
            lev = T[:, 0] + np.nan_to_num(T[:, 1 + nm:]) @ shift
            out[y] = (D["names"], np.column_stack([lev, T[:, 1:1 + nm]]))
        return out

    # ------------------------------------------------------------ paired change
    def pair_setup(self):
        """event workers: first interview 0-5 months after the job ended and the interview one wave earlier"""
        if hasattr(self, "_P"):
            return self._P
        N, rows = self.N, np.arange(self.N)
        ok = self.obs & (self.m >= 0) & (self.m <= 5)
        has = ok.any(1)
        kf = np.where(has, ok.argmax(1), 0)
        hasb = has & (kf >= 1)
        d, dc = {}, {}
        for y, v in self.Y.items():
            x = np.full(N, np.nan)
            x[hasb] = v[rows[hasb], kf[hasb]] - v[rows[hasb], kf[hasb] - 1]
            d[y] = x
            c = np.full((N, 7), np.nan)     # controls: change between consecutive waves, by k
            c[:, 1:] = v[:, 1:] - v[:, :-1]
            dc[y] = c
        self._P = dict(kf=kf, mf=np.where(has, self.m[rows, kf], np.nan), d=d, dc=dc, ok=hasb & self.treat & ~np.isnan(d["ghq"]))
        return self._P

    def pair(self, W, grp):
        """own change minus the weighted mean change of controls in the same stack x group at the same pair of waves"""
        P = self.pair_setup()
        ng = int(grp.max()) + 1
        cell = self.sidx * ng + grp
        nc = len(self.stacks) * ng
        ctl = ~self.treat & (W > 0)
        ti = np.flatnonzero(P["ok"] & (W > 0))
        out = {}
        for y in self.Y:
            x = P["dc"][y]
            okx = ~np.isnan(x) & ctl[:, None]
            num, den = np.zeros((nc, 7)), np.zeros((nc, 7))
            for k in range(1, 7):
                o = okx[:, k]
                num[:, k] = np.bincount(cell[o], weights=W[o] * x[o, k], minlength=nc)
                den[:, k] = np.bincount(cell[o], weights=W[o], minlength=nc)
            with np.errstate(invalid="ignore", divide="ignore"):
                cm = np.where(den > 0, num / den, np.nan)
            tau = np.full(self.N, np.nan)
            tau[ti] = P["d"][y][ti] - cm[cell[ti], P["kf"][ti]]
            out[y] = tau
        return out
