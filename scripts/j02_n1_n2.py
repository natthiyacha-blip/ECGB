"""JPV step 2: Novelty 1 (when does full recalibration fail?) and Novelty 2 (quantity vs diversity/representativeness).

Primary sample: development windows (open L2-L4) with a full forward year, non-overlapping (offset % k == 0).
Weights: every case-k cell has total weight 1 (case-balanced). Intervals: two-way site-cluster bootstrap (B = 1000).
Out-of-sample: leave-one-site-out (test = cases whose target is at site s; training = cases with neither unit at s)
and the external hold-out (L2x/L4x), with models frozen on the development set.
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.environ.get("ECGB_STUDY", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "study")), "scripts"))
import ecgb_engine as EN

W = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work")
SEED, NB = 20261217, 1000
TD = pd.read_parquet(os.path.join(W, "j01_windows_dev.parquet"))
TX = pd.read_parquet(os.path.join(W, "j01_windows_ext.parquet"))
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def prep(T, nonoverlap=True):
    T = T[T.fok].copy()
    if nonoverlap:
        T = T[T.offset % T.k == 0].copy()
    T["F"] = (np.abs(T.f_always) > np.abs(T.f_never)).astype(int)
    T["err_fr"] = np.abs(np.log1p(T.f_always))                 # |ln c_hat - theta_fwd|
    T["l_err"] = np.log(np.clip(T.err_fr, 1e-4, None))
    T["l_nd"] = np.log(T.nd); T["l_k"] = np.log(T.k)
    T["l_abs_lc"] = np.log(np.clip(T.abs_lc, 1e-4, None))
    T["l_cv_r"] = np.log(np.clip(T.cv_r.fillna(T.cv_r.median()), 1e-4, None))
    T["l_se_r"] = np.log(np.clip(T.se_r.fillna(T.se_r.median()), 1e-5, None))
    T["abs_cs"] = np.abs(T.cs_pos)
    T["l_snr"] = T.l_abs_lc - T.l_se_r                          # observed |ln c_hat| over its within-window standard error
    for c in ("o_smd_g", "o_smd_ta", "o_smd_tm"):
        T["abs_" + c] = np.abs(T[c])
    T["wt"] = 1.0 / T.groupby(["case", "k"]).case.transform("size")
    return T


D, X = prep(TD), prep(TX)
DA = prep(TD, nonoverlap=False)
say("primary development windows", len(D), "cases", D.case.nunique(), "| external", len(X), "cases", X.case.nunique())

# ------------------------------------------------------------------ Novelty 1: failure model
N1 = {"Q": ["l_nd", "same_unit"],
      "Q+signal/noise": ["l_nd", "same_unit", "l_abs_lc", "l_cv_r"],
      "Q+SN+diversity/representativeness": ["l_nd", "same_unit", "l_abs_lc", "l_cv_r", "cv_g", "sd_ta", "cov_g", "abs_cs"],
      "oracle: +forward-year mismatch": ["l_nd", "same_unit", "l_abs_lc", "l_cv_r", "cv_g", "sd_ta", "cov_g", "abs_cs",
                                         "abs_o_smd_g", "abs_o_smd_ta", "o_w1_ta"]}
N1_MAIN = "Q+SN+diversity/representativeness"


def zfit(T, cols, ref):
    mu, sd = ref[cols].mean(), ref[cols].std()
    return ((T[cols] - mu) / sd).values, mu, sd


def logit(Xm, y, wt):
    m = LogisticRegression(penalty=None, max_iter=2000); m.fit(Xm, y, sample_weight=wt); return m


def wauc(y, p, wt):
    return roc_auc_score(y, p, sample_weight=wt) if len(np.unique(y)) == 2 else np.nan


def cal_slope(y, p, wt):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    m = LogisticRegression(penalty=None).fit(lp.reshape(-1, 1), y, sample_weight=wt)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


SITES = sorted(set(D.tgt_site))


def loso_pred(T, cols, kind="logit", ycol="F"):
    pred = pd.Series(np.nan, index=T.index)
    for s in SITES:
        te = T.tgt_site == s; tr = (T.tgt_site != s) & (T.src_site != s)
        Xtr, mu, sd = zfit(T[tr], cols, T[tr]); Xte = ((T.loc[te, cols] - mu) / sd).values
        if kind == "logit":
            pred[te] = logit(Xtr, T.loc[tr, ycol], T.loc[tr, "wt"]).predict_proba(Xte)[:, 1]
        else:
            pred[te] = LinearRegression().fit(Xtr, T.loc[tr, ycol], sample_weight=T.loc[tr, "wt"]).predict(Xte)
    return pred


def site_boot(T, fn, tag):
    """Two-way site-cluster bootstrap of a statistic fn(T, weight multiplier)."""
    cs = T.groupby("case")[["src_site", "tgt_site"]].first()
    rng = EN.stream(SEED, tag); vals = []
    for wb in EN.unit_bootstrap_weights(cs.src_site.values, cs.tgt_site.values, rng, NB):
        mult = pd.Series(wb, index=cs.index)
        vals.append(fn(T, T.case.map(mult).values))
    return np.array(vals)


rows, coefs = [], []
for name, cols in N1.items():
    Xd, mu, sd = zfit(D, cols, D); mdl = logit(Xd, D.F, D.wt)
    p_in = mdl.predict_proba(Xd)[:, 1]
    p_lo = loso_pred(D, cols)
    Xx = ((X[cols] - mu) / sd).values; p_x = mdl.predict_proba(Xx)[:, 1]
    sl, ic = cal_slope(X.F.values, p_x, X.wt.values)
    sl_lo, ic_lo = cal_slope(D.F.values, p_lo.values, D.wt.values)
    r = dict(model=name, n_par=len(cols), auc_in=wauc(D.F, p_in, D.wt), auc_loso=wauc(D.F, p_lo, D.wt),
             brier_loso=float(np.average((p_lo - D.F) ** 2, weights=D.wt)), cal_slope_loso=sl_lo,
             auc_ext=wauc(X.F, p_x, X.wt), brier_ext=float(np.average((p_x - X.F) ** 2, weights=X.wt)), cal_slope_ext=sl, cal_int_ext=ic)
    for lev in ("L2", "L4"):
        s = D.level == lev; r[f"auc_loso_{lev}"] = wauc(D.F[s], p_lo[s], D.wt[s])
    for lev in ("L2x", "L4x"):
        s = X.level == lev; r[f"auc_ext_{lev}"] = wauc(X.F[s], p_x[s], X.wt[s])
    rows.append(r)
    if name == N1_MAIN:
        def fn(T, mlt, cols=cols):
            Xb, _, _ = zfit(T, cols, T); m_ = logit(Xb, T.F, T.wt * mlt); return m_.coef_[0]
        B = site_boot(D, fn, "n1coef")
        for j, c in enumerate(cols):
            coefs.append(dict(model=name, term=c, OR_per_SD=float(np.exp(mdl.coef_[0, j])),
                              lo=float(np.exp(np.percentile(B[:, j], 2.5))), hi=float(np.exp(np.percentile(B[:, j], 97.5)))))
        D["p_n1_loso"] = p_lo; X["p_n1"] = p_x
N1R = pd.DataFrame(rows); N1C = pd.DataFrame(coefs)
say("\nN1 failure model (F = |f_FR| > |f_NR|), primary sample\n", N1R.round(3).to_string(), "\n", N1C.round(3).to_string())

# per-k failure share and LOSO AUC (main model)
pk = []
for k, t in D.groupby("k"):
    pk.append(dict(set="dev", k=k, fail_share=float(np.average(t.F, weights=t.wt)), auc_loso=wauc(t.F, t.p_n1_loso, t.wt)))
for k, t in X.groupby("k"):
    pk.append(dict(set="ext", k=k, fail_share=float(np.average(t.F, weights=t.wt)), auc=wauc(t.F, t.p_n1, t.wt)))
PK = pd.DataFrame(pk); say(PK.round(3).to_string())

# univariate standardized ORs (development, primary) for orientation
uni = []
for c in ["l_nd", "same_unit", "l_abs_lc", "l_cv_r", "l_snr", "cv_g", "sd_ta", "cov_g", "abs_cs", "abs_o_smd_g", "abs_o_smd_ta", "o_w1_ta"]:
    Xd, _, _ = zfit(D, [c], D); m_ = logit(Xd, D.F, D.wt)
    uni.append(dict(term=c, OR_per_SD=float(np.exp(m_.coef_[0, 0])), auc=wauc(D.F, Xd[:, 0], D.wt)))
UNI = pd.DataFrame(uni); say(UNI.round(3).to_string())

# ------------------------------------------------------------------ Novelty 2: calibration error vs quantity, diversity, representativeness
N2 = {"quantity": ["l_nd"],
      "quantity+context": ["l_nd", "same_unit", "l_cv_r"],
      "+diversity": ["l_nd", "same_unit", "l_cv_r", "cv_g", "sd_ta", "cov_g"],
      "+representativeness (knowable)": ["l_nd", "same_unit", "l_cv_r", "cv_g", "sd_ta", "cov_g", "abs_cs"],
      "+representativeness (oracle)": ["l_nd", "same_unit", "l_cv_r", "cv_g", "sd_ta", "cov_g", "abs_cs", "abs_o_smd_g", "abs_o_smd_ta", "o_w1_ta"]}


def wr2(y, p, wt):
    return 1 - np.average((y - p) ** 2, weights=wt) / np.average((y - np.average(y, weights=wt)) ** 2, weights=wt)


rows, coefs = [], []
for name, cols in N2.items():
    Xd, mu, sd = zfit(D, cols, D); lm = LinearRegression().fit(Xd, D.l_err, sample_weight=D.wt)
    p_lo = loso_pred(D, cols, kind="lin", ycol="l_err")
    p_x = lm.predict(((X[cols] - mu) / sd).values)
    rows.append(dict(model=name, n_par=len(cols), r2_in=wr2(D.l_err, lm.predict(Xd), D.wt), r2_loso=wr2(D.l_err, p_lo, D.wt),
                     mae_loso=float(np.average(np.abs(D.l_err - p_lo), weights=D.wt)), r2_ext=wr2(X.l_err, p_x, X.wt),
                     mae_ext=float(np.average(np.abs(X.l_err - p_x), weights=X.wt))))
    # raw-unit coefficients (per unit of each variable) for the elasticity interpretation
    lm_raw = LinearRegression().fit(D[cols].values, D.l_err, sample_weight=D.wt)
    if name in ("quantity+context", "+representativeness (knowable)", "+representativeness (oracle)"):
        def fn(T, mlt, cols=cols):
            return LinearRegression().fit(T[cols].values, T.l_err, sample_weight=T.wt * mlt).coef_
        B = site_boot(D, fn, "n2coef" + name)
        for j, c in enumerate(cols):
            coefs.append(dict(model=name, term=c, coef=float(lm_raw.coef_[j]), lo=float(np.percentile(B[:, j], 2.5)),
                              hi=float(np.percentile(B[:, j], 97.5))))
N2R = pd.DataFrame(rows); N2C = pd.DataFrame(coefs)
say("\nN2 log calibration error |ln c_hat - theta_fwd|\n", N2R.round(3).to_string(), "\n", N2C.round(4).to_string())

# equivalent days: a window at the 75th vs the 25th percentile of |cs_pos| (within k) expressed as a change in valid days
c = N2C[N2C.model == "+representativeness (knowable)"].set_index("term").coef
iqr_cs = float(D.groupby("k").abs_cs.quantile(0.75).mean() - D.groupby("k").abs_cs.quantile(0.25).mean())
say("abs_cs IQR (mean over k) %.3f; effect on ln error %.3f; equal to a factor %.2f in valid days" %
    (iqr_cs, c["abs_cs"] * iqr_cs, np.exp(c["abs_cs"] * iqr_cs / -c["l_nd"]) if c["l_nd"] < 0 else np.nan))

# stratified view: median calibration error by k and tercile of |cs_pos| (within k)
D["cs_t"] = D.groupby("k").abs_cs.transform(lambda s: pd.qcut(s, 3, labels=["near", "mid", "far"]))
X["cs_t"] = X.groupby("k").abs_cs.transform(lambda s: pd.qcut(s, 3, labels=["near", "mid", "far"]))
ST = []
for nm, T in (("dev", D), ("ext", X)):
    for (k, t3), t in T.groupby(["k", "cs_t"], observed=True):
        ST.append(dict(set=nm, k=k, cs_tercile=str(t3), windows=len(t), med_err_fr=EN.wmedian(t.err_fr.values, t.wt.values),
                       p90_err_fr=EN.wquant(t.err_fr.values, t.wt.values, 0.9), fail_share=float(np.average(t.F, weights=t.wt))))
ST = pd.DataFrame(ST); say(ST.round(4).to_string())

# sensitivity: all (overlapping) windows, main N1 and N2 models
cols = N1[N1_MAIN]; Xa, _, _ = zfit(DA, cols, DA)
p = loso_pred(DA, cols)
say("sensitivity all windows: N1 main LOSO AUC %.3f (n=%d)" % (wauc(DA.F, p, DA.wt), len(DA)))
for name in ("quantity+context", "+representativeness (knowable)"):
    p = loso_pred(DA, N2[name], kind="lin", ycol="l_err"); say("  N2 %s LOSO R2 %.3f" % (name, wr2(DA.l_err, p, DA.wt)))

with pd.ExcelWriter(os.path.join(W, "j02_n1_n2.xlsx")) as xw:
    for nm, t in (("N1_models", N1R), ("N1_coef", N1C), ("N1_by_k", PK), ("N1_univariate", UNI), ("N2_models", N2R), ("N2_coef", N2C), ("N2_strata", ST)):
        t.to_excel(xw, sheet_name=nm, index=False)
D.to_parquet(os.path.join(W, "j02_dev_primary.parquet")); X.to_parquet(os.path.join(W, "j02_ext_primary.parquet"))
open(os.path.join(W, "j02_log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
