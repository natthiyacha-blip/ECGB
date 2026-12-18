"""JPV step 14: checks requested by the pre-submission evaluation (items 5.1, 5.5, 5.6, 5.7).

5.1  exactness of the residual decomposition. The decomposition (j06/j10) is exact for the P-weighted mean of daily log
     ratios, eps_lin = sum_j b_j dx_j + U (the intercept cancels in the window-minus-forward difference), not for the
     calibration error eps = ln(sum E / sum P_hat) itself. The aggregation term a = eps - eps_lin is reported.
5.5  absolute contributions: RMS of eps, eps_lin, the explained part and U; for each component the RMS of U_j and the
     signed contribution E[U_j U] (in %^2, so that the shares E[U_j U]/E[U^2] can be read on an absolute scale), with
     two-way site-cluster bootstrap intervals.
5.6  leakage audit: (a) shrinkage priors recomputed with whole-site exclusion (instead of unit exclusion) for the
     development set and the context rule re-scored; (b) chronological check: same-system cases restricted to the
     A->B direction (model fitted on the first year, recalibrated and evaluated later).
5.7  external sensitivity: external cases whose target unit shares a site with a development system are excluded and
     N1 (identity, failure by |theta|), N2 (near/far), the context rule and the timing rule are re-reported.
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDY = os.environ.get("ECGB_STUDY", os.path.join(os.path.dirname(ROOT), "study"))
sys.path.insert(0, os.path.join(STUDY, "scripts"))
import ecgb_engine as EN

W = os.path.join(ROOT, "work")
SEED, NB = 20261219, 1000
EPS, LAM = 0.05, 0.05
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def loss(e):
    a = np.abs(np.asarray(e, float)); return a + LAM * (a > EPS)


def c0(a):
    return np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)], axis=0)


UD = pd.read_parquet(os.path.join(W, "j01_unit_days.parquet"))
IAML = pd.read_csv(os.path.join(W, "j01_clearsky_iamloss_doy.csv"), index_col=0)
D = pd.read_parquet(os.path.join(W, "j02_dev_primary.parquet")); D["set"] = "dev"
X = pd.read_parquet(os.path.join(W, "j02_ext_primary.parquet")); X["set"] = "ext"
CS = pd.read_csv(os.path.join(STUDY, "work", "cases.csv")); XC = pd.read_csv(os.path.join(W, "j01_ext_cases.csv"))
DT = pd.read_csv(os.path.join(STUDY, "work", "daily_case_tables.csv.gz"), parse_dates=["day"]).set_index("day")
G = {c: g[["E", "P"]] for c, g in DT.groupby("case") if c in set(D.case)}
for c, g in pd.read_parquet(os.path.join(W, "j01_ext_daily_cases.parquet")).groupby(level=0):
    G[c] = g.droplevel(0)[["E", "P"]]
TGT = {**dict(zip(CS.case, CS.tgt.astype(str))), **dict(zip(XC.case, XC.tgt.astype(str)))}
SRC = {**dict(zip(CS.case, CS.src.astype(str))), **dict(zip(XC.case, XC.src.astype(str)))}
COMP = ["snow", "low", "high", "slow", "fast"]
ALLW = pd.concat([D, X])


def boot_w(cases_tab, tag):
    """(NB x cases) two-way site-cluster bootstrap weights for a case table with src_site, tgt_site."""
    return np.array(list(EN.unit_bootstrap_weights(cases_tab.src_site.values, cases_tab.tgt_site.values, EN.stream(SEED, tag), NB)))


def paired(T, da, tag):
    """Case-balanced mean of a per-window difference da with a site-cluster bootstrap interval."""
    d = pd.Series(np.asarray(da) * T.wt.values, index=T.index)
    cv = d.groupby(T.case).sum() / T.groupby("case").wt.sum()
    cs = T.groupby("case")[["src_site", "tgt_site"]].first().loc[cv.index]
    B = boot_w(cs, tag); vals = (B @ cv.values) / np.maximum(B.sum(1), 1e-9)
    return float(cv.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def wl(T, e):
    return float(np.average(loss(e), weights=T.wt))


# ===================================================================== 5.1 + 5.5 decomposition
def decompose(c, Wc, span=31, zmad=4.0):
    """As j10.decompose, plus the window-level eps_lin and explained part from the same fit."""
    u = TGT[c]; g = G[c]
    idx = pd.date_range(g.index.min(), g.index.max(), freq="D"); gg = g.reindex(idx); ud = UD.loc[u].reindex(idx)
    x = pd.DataFrame({"iam": IAML[u].values[idx.dayofyear - 1], "ta": (ud.sA / ud.nh).values, "g": (ud.sG / ud.nh).values / 1000.0,
                      "t": (idx - idx[0]).days.values / 365.25}, index=idx)
    v = (gg.E.notna() & (gg.P > 0) & (gg.E > 0)).values & x.notna().all(1).values
    y = np.where(v, np.log(np.where(v, gg.E.values / gg.P.values, 1.0)), 0.0); P = np.where(v, gg.P.values, 0.0)
    A_ = np.column_stack([np.ones(len(idx)), np.nan_to_num(x.values)]); sw = np.sqrt(P)
    b = np.linalg.lstsq(A_[v] * sw[v, None], y[v] * sw[v], rcond=None)[0]
    r = pd.Series(np.where(v, y - A_ @ b, np.nan), index=idx)
    dev = r - r.rolling(span, center=True, min_periods=5).median()
    mad = 1.4826 * np.nanmedian(np.abs(dev - np.nanmedian(dev)))
    anom = (np.abs(dev) > zmad * mad) & r.notna()
    cold = (x.ta < 2.0) & idx.month.isin([11, 12, 1, 2, 3])
    snow = anom & (dev < 0) & cold; low = anom & (dev < 0) & ~cold; high = anom & (dev > 0)
    clean = r.where(~anom); Pc = pd.Series(np.where(~anom & v, P, 0.0), index=idx)
    slow = (clean.fillna(0) * Pc).rolling(span, center=True, min_periods=1).sum() / Pc.rolling(span, center=True, min_periods=1).sum()
    slow = slow.where(~anom & v, 0.0).fillna(0.0)
    fast = (clean - slow).where(~anom & v, 0.0).fillna(0.0)
    parts = {"snow": r.where(snow, 0.0).fillna(0.0), "low": r.where(low, 0.0).fillna(0.0), "high": r.where(high, 0.0).fillna(0.0),
             "slow": slow, "fast": fast}
    CP = c0(P); CC = {k_: c0(P * p.values) for k_, p in parts.items()}
    CY = c0(P * y); CX = c0(P[:, None] * np.nan_to_num(x.values))
    k = Wc.k.values; i = Wc.offset.values.astype(int); j1 = np.minimum(i + k + 365, len(idx))
    Pw, Pf = CP[i + k] - CP[i], CP[j1] - CP[i + k]
    out = pd.DataFrame({"case": c, "set": Wc.set.values, "level": Wc.level.values, "k": k, "offset": i, "wt": Wc.wt.values,
                        "src_site": Wc.src_site.values, "tgt_site": Wc.tgt_site.values, "eps": np.log1p(Wc.f_always.values)})
    for k_ in COMP:
        out[k_] = (CC[k_][i + k] - CC[k_][i]) / Pw - (CC[k_][j1] - CC[k_][i + k]) / Pf
    out["U"] = out[COMP].sum(1)
    out["eps_lin"] = (CY[i + k] - CY[i]) / Pw - (CY[j1] - CY[i + k]) / Pf
    dx = (CX[i + k] - CX[i]) / Pw[:, None] - (CX[j1] - CX[i + k]) / Pf[:, None]
    out["explained"] = dx @ b[1:]
    return out


DEC = pd.concat([decompose(c, Wc) for c, Wc in ALLW.groupby("case")], ignore_index=True)
DEC["a_agg"] = DEC.eps - DEC.eps_lin
DEC.to_parquet(os.path.join(W, "j14_dec_windows.parquet"))
ident = float(np.abs(DEC.eps_lin - DEC.explained - DEC.U).max())
say("5.1 max |eps_lin - (sum_j b_j dx_j + U)| = %.2e (identity, intercept cancels)" % ident)

E1 = []
for (s, k), t in [((s, "all"), t) for s, t in DEC.groupby("set")] + [((s, k), t) for (s, k), t in DEC.groupby(["set", "k"])]:
    w = t.wt; m2 = lambda z: float(np.average(z ** 2, weights=w))
    E1.append(dict(set=s, k=k, windows=len(t), rms_eps=np.sqrt(m2(t.eps)), rms_eps_lin=np.sqrt(m2(t.eps_lin)), rms_agg=np.sqrt(m2(t.a_agg)),
                   agg_msq_share=m2(t.a_agg) / m2(t.eps), agg_signed_share=float(np.average(t.a_agg * t.eps, weights=w)) / m2(t.eps),
                   corr_eps_epslin=float(np.corrcoef(t.eps, t.eps_lin)[0, 1]), max_abs_agg=float(np.abs(t.a_agg).max())))
E1 = pd.DataFrame(E1); say("5.1 aggregation term\n", E1.round(4).to_string())

# 5.5 absolute contributions, by set and k, with bootstrap intervals (case-level sums; wt sums to 1 per case-k cell)
AB = []
for (s, k), t in [((s, "all"), t) for s, t in DEC.groupby("set")] + [((s, k), t) for (s, k), t in DEC.groupby(["set", "k"])]:
    cols = {"eps2": t.eps ** 2, "U2": t.U ** 2, "slow2": t.slow ** 2, **{f"{j}U": t[j] * t.U for j in COMP},
            "anomU": (t.snow + t.low + t.high) * t.U, "expl2": t.explained ** 2}
    S = pd.DataFrame({n: v_ * t.wt for n, v_ in cols.items()}).groupby(t.case.values).sum()
    S["n"] = t.wt.groupby(t.case.values).sum()
    cs = t.groupby("case")[["src_site", "tgt_site"]].first().loc[S.index]
    B = boot_w(cs, ("abs", s, str(k)))
    est = {n: float(S[n].sum() / S.n.sum()) for n in cols}
    bs = {n: (B @ S[n].values) / np.maximum(B @ S.n.values, 1e-12) for n in cols}
    row = dict(set=s, k=k, windows=len(t))
    for n, lab, f in (("eps2", "RMS eps (%)", lambda z: 100 * np.sqrt(z)), ("U2", "RMS U (%)", lambda z: 100 * np.sqrt(z)),
                      ("expl2", "RMS explained (%)", lambda z: 100 * np.sqrt(z)), ("slow2", "RMS slow component (%)", lambda z: 100 * np.sqrt(z))):
        row[lab] = f(est[n]); row[lab + " lo"], row[lab + " hi"] = np.percentile(f(bs[n]), [2.5, 97.5])
    for j in COMP + ["anom"]:
        n = f"{j}U"; row[f"E[{j}*U] (%^2)"] = 1e4 * est[n]
        row[f"E[{j}*U] lo"], row[f"E[{j}*U] hi"] = np.percentile(1e4 * bs[n], [2.5, 97.5])
        row[f"share {j}"] = est[n] / est["U2"]
    AB.append(row)
AB = pd.DataFrame(AB); say("5.5 absolute contributions\n", AB.round(3).T.to_string())

# ===================================================================== 5.6 leakage audit
# (a) priors with whole-site exclusion for the development set
POOL = D.groupby("case")[["level", "src_unit", "tgt_unit", "src_site", "tgt_site"]].first()
POOL["ln_true_scale"] = CS.set_index("case").ln_true_scale.reindex(POOL.index)
missing = sorted(set(CS[CS.level.isin(["L2", "L3", "L4"])].case) - set(POOL.index))
say("5.6 cases in the prior pool:", len(POOL), "| open L2-L4 cases in cases.csv without primary windows:", missing)


def prior(r, excl):
    o = POOL[POOL.level == r.level]
    if excl == "site":
        bad = {r.src_site, r.tgt_site}; o = o[~o.tgt_site.isin(bad) & ~o.src_site.isin(bad)]
    else:
        bad = {str(r.src_unit), str(r.tgt_unit)}; o = o[~o.tgt_unit.astype(str).isin(bad) & ~o.src_unit.astype(str).isin(bad)]
    return float(o.ln_true_scale.mean()), float(o.ln_true_scale.var()), len(o)


PRI = []
for c, r in POOL.iterrows():
    mu, tu, nu = prior(r, "unit"); ms, ts, ns = prior(r, "site")
    PRI.append(dict(case=c, level=r.level, m_unit=mu, tau2_unit=tu, n_unit=nu, m_site=ms, tau2_site=ts, n_site=ns))
PRI = pd.DataFrame(PRI).set_index("case")
chk = D.groupby("case").m.first()
say("5.6 reproduction of the stored unit-excluded prior mean: max |diff| = %.2e" % float(np.abs(chk - PRI.m_unit.reindex(chk.index)).max()))
# reproduction of the stored shrinkage error from (m, w, lc, f_always): f_s = exp(ln c_s - lc) (1 + f_always) - 1
f_rep = np.exp(D.m + D.w * (D.lc - D.m) - D.lc) * (1 + D.f_always) - 1
say("5.6 reproduction of f_shrink: max |diff| = %.2e" % float(np.abs(f_rep - D.f_shrink).max()))
Dp = D.join(PRI[["m_site", "tau2_site", "n_site"]], on="case")
w_site = Dp.tau2_site / (Dp.tau2_site + Dp.s2)
Dp["f_shrink_site"] = np.exp(Dp.m_site + w_site * (Dp.lc - Dp.m_site) - Dp.lc) * (1 + Dp.f_always) - 1
say("5.6 site-excluded pools: cases per level with < 3 prior cases:",
    PRI[PRI.n_site < 3].groupby("level").size().to_dict(), "| min pool", PRI.groupby("level").n_site.min().to_dict())

LK = []


def context_rows(T, nm, fsh="f_shrink"):
    ctx = np.where(T.same_unit == 1, T[fsh], T.f_always)
    out = dict(set=nm, windows=len(T), cases=T.case.nunique(), loss_context=wl(T, ctx), loss_FR=wl(T, T.f_always), loss_SH=wl(T, T[fsh]),
               loss_NR=wl(T, T.f_never))
    for lab, other in (("FR", T.f_always), ("SH", T[fsh])):
        m, lo, hi = paired(T, loss(ctx) - loss(other), (nm, fsh, lab))
        out[f"context-{lab}"], out[f"context-{lab} lo"], out[f"context-{lab} hi"] = m, lo, hi
    su = T[T.same_unit == 1]
    if len(su):
        m, lo, hi = paired(su, loss(su[fsh]) - loss(su.f_always), (nm, fsh, "su"))
        out["same-system SH-FR"], out["same-system SH-FR lo"], out["same-system SH-FR hi"] = m, lo, hi
    return out


LK.append(context_rows(Dp, "dev, unit-excluded priors (main)"))
LK.append(context_rows(Dp, "dev, site-excluded priors", "f_shrink_site"))
# (b) chronological: same-system cases only in the A->B direction (cross-system cases unchanged)
for nm, T in (("dev", Dp), ("ext", X)):
    dirn = T.case.map(lambda c: "B->A" if SRC[c].endswith("B->A") else ("A->B" if SRC[c].endswith("A->B") else "cross"))
    LK.append(context_rows(T[dirn != "B->A"], f"{nm}, same-system A->B only"))
    if (dirn == "B->A").any():
        LK.append(context_rows(T[dirn == "B->A"], f"{nm}, same-system B->A only (for comparison)"))
LK = pd.DataFrame(LK); say("5.6 leakage audit\n", LK.round(4).T.to_string())

# ===================================================================== 5.7 external sensitivity
dev_sites = set(D.src_site) | set(D.tgt_site)
shared = sorted(set(X.loc[X.tgt_site.isin(dev_sites), "tgt_unit"].astype(str)))
say("5.7 external target units sharing a site with a development system:", shared)
XS = X[~X.tgt_unit.astype(str).isin(shared)].copy()
BINS = [0, 0.01, 0.02, 0.05, 0.10, np.inf]; BL = ["<1%", "1-2%", "2-5%", "5-10%", ">10%"]
SENS = []
for nm, T in (("ext all", X), ("ext excl. shared-site targets", XS)):
    th = -np.log1p(T.f_never); ep = np.log1p(T.f_always)
    agree = float(np.average(((np.abs(ep) > np.abs(th)).astype(int) == T.F.astype(int)), weights=T.wt))
    row = dict(set=nm, cases=T.case.nunique(), windows=len(T), identity_agreement=agree, failure_share=float(np.average(T.F, weights=T.wt)))
    b = pd.cut(np.abs(th), BINS, labels=BL, right=False)
    for lab in BL:
        m_ = (b == lab).values
        if m_.any():
            row[f"fail {lab}"] = float(np.average(T.F[m_], weights=T.wt[m_]))
            row[f"median |eps| {lab}"] = EN.wmedian(np.abs(ep[m_]).values, T.wt[m_].values)
    for k in (3, 60):
        for t3 in ("near", "far"):
            tt = T[(T.k == k) & (T.cs_t.astype(str) == t3)]
            row[f"k={k} {t3} median err"] = EN.wmedian(tt.err_fr.values, tt.wt.values) if len(tt) else np.nan
    row.update({kk: vv for kk, vv in context_rows(T, nm).items() if kk not in ("set", "windows", "cases")})
    SENS.append(row)
# timing rule on the common evaluation year, cross-system
TP = pd.read_parquet(os.path.join(W, "j05_policies_ext.parquet"))
for nm, T in (("ext all", TP), ("ext excl. shared-site targets", TP[~TP.tgt_unit.astype(str).isin(shared)])):
    t = T[T.same_unit == 0].dropna(subset=["f0c", "f1c", "f2c"]).copy()
    t["wt"] = 1.0 / t.groupby(["case", "k"]).case.transform("size")
    row = next(r for r in SENS if r["set"] == nm)
    for c_ in ("f0c", "f1c", "f2c"):
        row[f"timing {c_} loss"] = wl(t, t[c_])
    for a, b_ in (("f1c", "f0c"), ("f1c", "f2c")):
        m, lo, hi = paired(t, loss(t[a]) - loss(t[b_]), (nm, a, b_))
        row[f"timing {a}-{b_}"], row[f"timing {a}-{b_} lo"], row[f"timing {a}-{b_} hi"] = m, lo, hi
SENS = pd.DataFrame(SENS); say("5.7 external sensitivity\n", SENS.round(4).T.to_string())

with pd.ExcelWriter(os.path.join(W, "j14_revision_checks.xlsx")) as xw:
    E1.to_excel(xw, sheet_name="5.1_aggregation", index=False); AB.to_excel(xw, sheet_name="5.5_absolute", index=False)
    PRI.to_excel(xw, sheet_name="5.6_priors"); LK.to_excel(xw, sheet_name="5.6_leakage", index=False)
    SENS.to_excel(xw, sheet_name="5.7_external", index=False)
open(os.path.join(W, "j14_log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
