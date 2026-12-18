"""JPV step 7: does screening anomalous days out of the calibration window help? (added to Novelty 3)

Only data of the calibration window are used (calibration-time rule). Screens:
  S1 robust   drop days whose ln(E/P) differs from the window median by more than Z * sigma0;
              sigma0 = median over development cases of the robust SD (1.4826 MAD) of ln(E/P) minus its 31-day
              rolling median (frozen from development data, applied unchanged externally)
  S2 cold     drop days with daily mean ambient temperature < 2 degC (snow risk; needs no fitted value)
  S3 both
If fewer than 2 days remain, the window is not screened (fallback, counted). The forward year is never screened:
the target is the energy actually produced. Strategies recomputed with the screened ln c_hat: FR and SH (same prior
mean m and weight w as the main analysis); context rule = SH for the same system, FR across systems.
Primary windows (non-overlapping, forward year available); case-balanced weights; two-way site-cluster bootstrap.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.environ.get("ECGB_STUDY", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "study")), "scripts"))
import ecgb_engine as EN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "work"); STUDY = os.environ.get("ECGB_STUDY", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "study"))
SEED, NB, Z = 20261219, 1000, 4.0
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def loss(e):
    a = np.abs(e); return a + 0.05 * (a > 0.05)


UD = pd.read_parquet(os.path.join(W, "j01_unit_days.parquet"))
D = pd.read_parquet(os.path.join(W, "j02_dev_primary.parquet")); D["set"] = "dev"
X = pd.read_parquet(os.path.join(W, "j02_ext_primary.parquet")); X["set"] = "ext"
CS = pd.read_csv(os.path.join(STUDY, "work", "cases.csv")); XC = pd.read_csv(os.path.join(W, "j01_ext_cases.csv"))
DT = pd.read_csv(os.path.join(STUDY, "work", "daily_case_tables.csv.gz"), parse_dates=["day"]).set_index("day")
G = {c: g[["E", "P"]] for c, g in DT.groupby("case") if c in set(D.case)}
for c, g in pd.read_parquet(os.path.join(W, "j01_ext_daily_cases.parquet")).groupby(level=0):
    G[c] = g.droplevel(0)[["E", "P"]]
TGT = {**dict(zip(CS.case, CS.tgt.astype(str))), **dict(zip(XC.case, XC.tgt.astype(str)))}


def daily(c):
    g = G[c]; idx = pd.date_range(g.index.min(), g.index.max(), freq="D"); gg = g.reindex(idx)
    ud = UD.loc[TGT[c]].reindex(idx)
    v = (gg.E.notna() & (gg.P > 0) & (gg.E > 0)).values
    return idx, v, np.where(v, gg.E.values, 0.0), np.where(v, gg.P.values, 0.0), (ud.sA / ud.nh).values


# sigma0 from development cases only
sd = []
for c in sorted(set(D.case)):
    idx, v, E, P, ta = daily(c)
    y = pd.Series(np.where(v, np.log(np.where(v, E / np.where(P > 0, P, 1), 1)), np.nan), index=idx)
    d = (y - y.rolling(31, center=True, min_periods=5).median()).dropna()
    sd.append(1.4826 * np.median(np.abs(d - d.median())))
SIG0 = float(np.median(sd))
say("sigma0 (development, frozen) = %.4f" % SIG0)


def screened(T, z=Z):
    out = []
    for c, Wc in T.groupby("case"):
        idx, v, E, P, ta = daily(c)
        y = np.log(np.where(v, E / np.where(P > 0, P, 1), 1.0))
        res = {m: [] for m in ("S1", "S2", "S3")}; fb = {m: [] for m in res}; nd = {m: [] for m in res}
        for i, k in zip(Wc.offset.values.astype(int), Wc.k.values):
            sl = slice(i, i + k); vv = v[sl]; yy = y[sl]; med = np.median(yy[vv])
            keep = {"S1": vv & (np.abs(yy - med) <= z * SIG0), "S2": vv & ~(ta[sl] < 2.0)}
            keep["S3"] = keep["S1"] & keep["S2"]
            for m, kp in keep.items():
                if kp.sum() < 2:
                    kp = vv; fb[m].append(True)
                else:
                    fb[m].append(False)
                res[m].append(np.log(E[sl][kp].sum() / P[sl][kp].sum())); nd[m].append(int(vv.sum() - kp.sum()))
        o = pd.DataFrame(index=Wc.index)
        for m in res:
            o["lc_" + m] = res[m]; o["fb_" + m] = fb[m]; o["drop_" + m] = nd[m]
        out.append(o)
    T = T.join(pd.concat(out))
    q = 1 + T.f_never.values                                # P_fwd / E_fwd
    T["e_FR_S0"], T["e_SH_S0"] = T.f_always, T.f_shrink
    for m in ("S1", "S2", "S3"):
        lc = T["lc_" + m].values
        T[f"e_FR_{m}"] = np.exp(lc) * q - 1
        T[f"e_SH_{m}"] = np.exp(T.m + T.w * (lc - T.m)) * q - 1
    for m in ("S0", "S1", "S2", "S3"):
        T[f"e_CX_{m}"] = np.where(T.same_unit == 1, T[f"e_SH_{m}"], T[f"e_FR_{m}"])
    return T


def summ(T, col):
    a = np.abs(T[col].values); w = T.wt.values
    return dict(loss=float(np.average(loss(T[col]), weights=w)), MAE=float(np.average(a, weights=w)), median=EN.wmedian(a, w),
                P90=EN.wquant(a, w, 0.9), exc5=float(np.average(a > 0.05, weights=w)))


def paired(T, a, b, tag):
    d = pd.Series((loss(T[a]) - loss(T[b])).values * T.wt.values, index=T.index)
    cv = d.groupby(T.case).sum() / T.groupby("case").wt.sum()
    cs = T.groupby("case")[["src_site", "tgt_site"]].first().loc[cv.index]; vals = []
    for wb in EN.unit_bootstrap_weights(cs.src_site.values, cs.tgt_site.values, EN.stream(SEED, tag), NB):
        vals.append(np.sum(wb * cv.values) / max(wb.sum(), 1e-9))
    return float(cv.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


RES, PR, AUX = [], [], []
TT = {}
for nm, T in (("dev", D), ("ext", X)):
    T = screened(T); TT[nm] = T
    for m in ("S1", "S2", "S3"):
        AUX.append(dict(set=nm, screen=m, fallback_share=float(np.average(T["fb_" + m], weights=T.wt)),
                        windows_with_drop=float(np.average(T["drop_" + m] > 0, weights=T.wt)),
                        mean_days_dropped_per_window=float(np.average(T["drop_" + m], weights=T.wt))))
    groups = [("all", T), ("cross-system", T[T.same_unit == 0]), ("same-system", T[T.same_unit == 1])] + \
             [(f"k={k}", t) for k, t in T.groupby("k")]
    for g, t in groups:
        for act in ("FR", "SH", "CX"):
            for m in ("S0", "S1", "S2", "S3"):
                RES.append(dict(set=nm, group=g, action=act, screen=m, **summ(t, f"e_{act}_{m}")))
    for m in ("S1", "S2", "S3"):
        for g, t in (("all", T), ("k<=7", T[T.k <= 7]), ("k>=30", T[T.k >= 30])):
            mm, lo, hi = paired(t, f"e_CX_{m}", "e_CX_S0", (nm, g, m))
            PR.append(dict(set=nm, group=g, comparison=f"context {m} - context S0", mean=mm, lo=lo, hi=hi))
RES = pd.DataFrame(RES); PR = pd.DataFrame(PR); AUX = pd.DataFrame(AUX)
say(AUX.round(3).to_string())
say(RES[RES.group.isin(["all", "cross-system", "same-system"]) & (RES.action == "CX")].round(4).to_string())
say(RES[RES.group.str.startswith("k=") & (RES.action == "CX")].pivot_table(index=["set", "group"], columns="screen", values="loss").round(4).to_string())
say(PR.round(4).to_string())

# sensitivity to Z (S1) and the cold limit is fixed at 2 degC
SEN = []
for z in (3.0, 5.0, 6.0):
    for nm, T in (("dev", D), ("ext", X)):
        t = screened(T, z)
        for m in ("S1", "S3"):
            SEN.append(dict(Z=z, set=nm, screen=m, **summ(t, f"e_CX_{m}")))
SEN = pd.DataFrame(SEN); say(SEN.round(4).to_string())

with pd.ExcelWriter(os.path.join(W, "j07_screening.xlsx")) as xw:
    RES.to_excel(xw, sheet_name="results", index=False); PR.to_excel(xw, sheet_name="paired", index=False)
    AUX.to_excel(xw, sheet_name="screen_activity", index=False); SEN.to_excel(xw, sheet_name="Z_sensitivity", index=False)
    pd.DataFrame([dict(sigma0=SIG0, Z=Z, cold_limit_C=2.0)]).to_excel(xw, sheet_name="frozen_values", index=False)
open(os.path.join(W, "j07_log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
