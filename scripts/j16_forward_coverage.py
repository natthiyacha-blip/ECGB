"""JPV step 16 (rev2): forward-only and evaluation-coverage sensitivity of N1-N3.

(a) Forward-only: same-system cases in the reverse-time direction (model fitted on the later year, B->A) are removed
    (development 8, external 4 cases; 192 cases remain). Shrinkage priors are recomputed without any B->A case: the
    development L2 prior of an A->B case comes from the other A->B cases sharing neither system, and the external L2x prior
    from the development A->B cases. Cross-system cases are unchanged (the model is fitted on another system; the window
    and its evaluation year are in time order). Reported: N1 (agreement of condition (4), failure share and median |eps|
    by |theta|), N2 (near/far terciles at k = 3 and 60), the timescale shift (anomaly and slow contributions by k),
    the context rule and, from j05, the timing rule.
(b) Coverage: the evaluation year must hold at least 180 (main), 270 or 330 valid days; the remaining cases, target
    sites and windows and the same N1/N2/context results are reported. For coverage below 365 days the metric is the
    energy error over the valid days of a 365-day evaluation horizon.
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDY = os.environ.get("ECGB_STUDY", os.path.join(os.path.dirname(ROOT), "study"))
sys.path.insert(0, os.path.join(STUDY, "scripts"))
import ecgb_engine as EN

W = os.path.join(ROOT, "work")
SEED, NB = 20261220, 1000
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def loss(e):
    a = np.abs(np.asarray(e, float)); return a + 0.05 * (a > 0.05)


D = pd.read_parquet(os.path.join(W, "j02_dev_primary.parquet")); D["set"] = "dev"
X = pd.read_parquet(os.path.join(W, "j02_ext_primary.parquet")); X["set"] = "ext"
CS = pd.read_csv(os.path.join(STUDY, "work", "cases.csv")); XC = pd.read_csv(os.path.join(W, "j01_ext_cases.csv"))
SRC = {**dict(zip(CS.case, CS.src.astype(str))), **dict(zip(XC.case, XC.src.astype(str)))}
DEC = pd.read_parquet(os.path.join(W, "j14_dec_windows.parquet"))
DT = pd.read_csv(os.path.join(STUDY, "work", "daily_case_tables.csv.gz"), parse_dates=["day"]).set_index("day")
G = {c: g[["E", "P"]] for c, g in DT.groupby("case") if c in set(D.case)}
for c, g in pd.read_parquet(os.path.join(W, "j01_ext_daily_cases.parquet")).groupby(level=0):
    G[c] = g.droplevel(0)[["E", "P"]]
for T in (D, X):
    T["direction"] = T.case.map(lambda c: "B->A" if SRC[c].endswith("B->A") else ("A->B" if SRC[c].endswith("A->B") else "cross"))


# valid days in the evaluation year of every primary window
def add_vf(T):
    vf = np.full(len(T), np.nan)
    for c, ix in T.groupby("case").indices.items():
        g = G[c]; idx = pd.date_range(g.index.min(), g.index.max(), freq="D"); gg = g.reindex(idx)
        v = (gg.E.notna() & (gg.P > 0) & (gg.E > 0)).values.astype(float); CV = np.concatenate([[0.0], np.cumsum(v)]); n = len(idx)
        t = T.iloc[ix]; e0 = np.minimum(t.offset.values.astype(int) + t.k.values, n); j1 = np.minimum(e0 + 365, n)
        vf[ix] = CV[j1] - CV[e0]
    T["vf"] = vf


add_vf(D); add_vf(X)
say("valid days in the evaluation year, quantiles 0/10/50%: dev", np.nanpercentile(D.vf, [0, 10, 50]).round(0),
    "ext", np.nanpercentile(X.vf, [0, 10, 50]).round(0))

# forward-only shrinkage priors
POOL = D.groupby("case")[["level", "src_unit", "tgt_unit", "direction"]].first()
POOL["ln"] = CS.set_index("case").ln_true_scale.reindex(POOL.index)
fwd_pool = POOL[(POOL.level == "L2") & (POOL.direction == "A->B")]


def fwd_prior(r):
    if r.level == "L2":
        o = fwd_pool[~fwd_pool.src_unit.astype(str).isin({str(r.src_unit), str(r.tgt_unit)})]
    elif r.level == "L2x":
        o = fwd_pool
    else:
        return np.nan, np.nan
    return float(o.ln.mean()), float(o.ln.var())


def add_fwd_shrink(T):
    pri = {c: fwd_prior(r) for c, r in T.groupby("case")[["level", "src_unit", "tgt_unit"]].first().iterrows()}
    m = T.case.map(lambda c: pri[c][0]); t2 = T.case.map(lambda c: pri[c][1])
    w = t2 / (t2 + T.s2)
    f = np.exp(m + w * (T.lc - m) - T.lc) * (1 + T.f_always) - 1
    T["f_shrink_fwd"] = np.where(T.level.isin(["L2", "L2x"]), f, T.f_shrink)


add_fwd_shrink(D); add_fwd_shrink(X)
chkx = X[X.level == "L2x"].groupby("case").m.first()
say("stored L2x prior mean(s):", chkx.round(5).unique(), "| full dev L2 pool mean %.5f, A->B pool mean %.5f (n=%d)" %
    (POOL[POOL.level == "L2"].ln.mean(), fwd_pool.ln.mean(), len(fwd_pool)))


def paired(T, d, tag):
    dd = pd.Series(np.asarray(d) * T.wt.values, index=T.index)
    cv = dd.groupby(T.case).sum() / T.groupby("case").wt.sum()
    cs = T.groupby("case")[["src_site", "tgt_site"]].first().loc[cv.index]
    B = np.array(list(EN.unit_bootstrap_weights(cs.src_site.values, cs.tgt_site.values, EN.stream(SEED, tag), NB)))
    vals = (B @ cv.values) / np.maximum(B.sum(1), 1e-9)
    return float(cv.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


BINS = [0, 0.01, 0.02, 0.05, 0.10, np.inf]; BL = ["<1%", "1-2%", "2-5%", "5-10%", ">10%"]


def summary(T, nm, fsh):
    T = T.copy(); T["wt"] = 1.0 / T.groupby(["case", "k"]).case.transform("size")
    th = -np.log1p(T.f_never); ep = np.log1p(T.f_always)
    row = dict(set=nm, cases=T.case.nunique(), target_sites=T.tgt_site.nunique(), windows=len(T),
               agreement=float(np.average((np.abs(ep) > np.abs(th)).astype(int) == T.F.astype(int), weights=T.wt)),
               failure_share=float(np.average(T.F, weights=T.wt)))
    b = pd.cut(np.abs(th), BINS, labels=BL, right=False)
    meds = []
    for lab in BL:
        m_ = (b == lab).values
        if m_.sum() >= 20:
            row[f"fail {lab}"] = float(np.average(T.F[m_], weights=T.wt[m_]))
            row[f"med {lab}"] = EN.wmedian(np.abs(ep[m_]).values, T.wt[m_].values); meds.append(row[f"med {lab}"])
    row["floor min"], row["floor max"] = (min(meds), max(meds)) if meds else (np.nan, np.nan)
    for k in (3, 60):
        for t3 in ("near", "far"):
            tt = T[(T.k == k) & (T.cs_t.astype(str) == t3)]
            row[f"k={k} {t3}"] = EN.wmedian(tt.err_fr.values, tt.wt.values) if len(tt) >= 20 else np.nan
    ctx = np.where(T.same_unit == 1, T[fsh], T.f_always)
    row["loss context"], row["loss FR"], row["loss SH"] = (float(np.average(loss(x), weights=T.wt)) for x in (ctx, T.f_always, T[fsh]))
    row["context-FR"], row["context-FR lo"], row["context-FR hi"] = paired(T, loss(ctx) - loss(T.f_always), (nm, "cf"))
    return row


def shift(T, nm):
    """Anomaly and slow contributions to E[U^2] (%^2) and RMS of the slow part (%) at k = 3 and 60."""
    d = DEC[DEC.case.isin(set(T.case))].merge(T[["case", "k", "offset"]].drop_duplicates(), on=["case", "k", "offset"])
    out = {}
    for k in (3, 60):
        t = d[d.k == k]
        if not len(t): continue
        w = 1.0 / t.groupby("case").case.transform("size")
        U2 = np.average(t.U ** 2, weights=w); an = np.average((t.snow + t.low + t.high) * t.U, weights=w)
        out[f"k={k} anomaly %2"] = 1e4 * an; out[f"k={k} slow %2"] = 1e4 * np.average(t.slow * t.U, weights=w)
        out[f"k={k} RMS slow %"] = 100 * np.sqrt(np.average(t.slow ** 2, weights=w)); out[f"k={k} anomaly share"] = an / U2
    return out


ROWS = []
for nm, T in (("dev", D), ("ext", X)):
    ROWS.append(dict(analysis="main", **summary(T, nm, "f_shrink"), **shift(T, nm)))
    Tf = T[T.direction != "B->A"]
    ROWS.append(dict(analysis="forward-only", **summary(Tf, nm, "f_shrink_fwd"), **shift(Tf, nm)))
    for vmin in (270, 330):
        Tc = T[T.vf >= vmin]
        if Tc.case.nunique() >= 5:
            ROWS.append(dict(analysis=f"evaluation year >= {vmin} valid days", **summary(Tc, nm, "f_shrink"), **shift(Tc, nm)))
RES = pd.DataFrame(ROWS); say(RES.round(4).T.to_string())

# timing rule, forward-only (cross-system cases are unchanged; same-system B->A removed)
TP = []
for nm in ("dev", "ext"):
    T = pd.read_parquet(os.path.join(W, f"j05_policies_{nm}.parquet"))
    T["direction"] = T.case.map(lambda c: "B->A" if SRC[c].endswith("B->A") else "other")
    t = T[(T.direction != "B->A") & (T.same_unit == 1)].dropna(subset=["f0c", "f1c", "f2c"]).copy()
    if len(t):
        t["wt"] = 1.0 / t.groupby(["case", "k"]).case.transform("size")
        m, lo, hi = paired(t, loss(t.f1c) - loss(t.f0c), (nm, "su_fwd_timing"))
        TP.append(dict(set=nm, group="same-system A->B", starts=len(t), diff_timing_fixed=m, lo=lo, hi=hi))
TP = pd.DataFrame(TP); say(TP.round(4).to_string())

with pd.ExcelWriter(os.path.join(W, "j16_forward_coverage.xlsx")) as xw:
    RES.to_excel(xw, sheet_name="forward_coverage", index=False); TP.to_excel(xw, sheet_name="timing_same_system_fwd", index=False)
open(os.path.join(W, "j16_log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
