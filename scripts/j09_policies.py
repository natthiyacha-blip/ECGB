"""JPV step 9: calibration policies P0-P6 for the window estimate ln c_hat (calibration-time information only).

  P0  no recalibration (NR)
  P1  ratio of sums over all valid window days (the main-analysis FR)
  P2  snow screen: drop days with ERA5 snow on the ground (daily max depth > SNOW_M) or snowfall on that day
  P3  residual screen: drop days with |ln r_d - window median| > Z sigma0 (sigma0 frozen from development cases)
  P4  P2 + P3
  P5  Huber M-estimate of the P-weighted daily ln r (tuning 1.345, scale = max(window MAD, sigma0))
  P6  P-weighted median of daily ln r
  P7  control: drop at random as many days as P4 drops (equal sample size), ratio of sums
No window uses data after its last day; the forward year (365 days after the window) is never screened. If fewer than
2 days remain, the window is not screened (fallback, counted). Each estimate is applied as FR and inside the context
rule (SH with the main-analysis prior m and weight w for the same system, FR across systems).
Metrics: loss = |e| + 0.05 * 1(|e| > 5 %), MAE, median, P90, share > 5 %, failure rate |e| > |e_NR|.
Development thresholds frozen for the external hold-out. Two-way site-cluster bootstrap for paired differences.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.environ.get("ECGB_STUDY", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "study")), "scripts"))
import ecgb_engine as EN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "work"); STUDY = os.environ.get("ECGB_STUDY", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "study"))
SEED, NB = 20261220, 1000
Z, SNOW_M, SIG0 = 4.0, 0.01, None
POL = ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]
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
SR = {u: pd.read_csv(os.path.join(W, "era5_snow_rain", f"{u}.csv"), index_col=0, parse_dates=True) for u in set(TGT[c] for c in G)}


def daily(c):
    g = G[c]; idx = pd.date_range(g.index.min(), g.index.max(), freq="D"); gg = g.reindex(idx)
    v = (gg.E.notna() & (gg.P > 0) & (gg.E > 0)).values
    E, P = np.where(v, gg.E.values, 0.0), np.where(v, gg.P.values, 0.0)
    y = np.log(np.where(v, E / np.where(P > 0, P, 1), 1.0))
    ud = UD.loc[TGT[c]].reindex(idx); sr = SR[TGT[c]].reindex(idx)
    return idx, v, E, P, y, (ud.sA / ud.nh).values, sr.snow_depth_max_m.fillna(0).values, sr.snowfall_cm.fillna(0).values


sd = []
for c in sorted(set(D.case)):
    idx, v, E, P, y, *_ = daily(c)
    s = pd.Series(np.where(v, y, np.nan), index=idx); d = (s - s.rolling(31, center=True, min_periods=5).median()).dropna()
    sd.append(1.4826 * np.median(np.abs(d - d.median())))
SIG0 = float(np.median(sd)); say("sigma0 (development, frozen) = %.4f" % SIG0)


def wmed(y, w):
    o = np.argsort(y); cw = np.cumsum(w[o]); return float(y[o][np.searchsorted(cw, 0.5 * cw[-1])])


def huber(y, w, c=1.345):
    mu = wmed(y, w); s = max(1.4826 * wmed(np.abs(y - mu), w), SIG0)
    for _ in range(50):
        r = (y - mu) / s; hw = np.minimum(1.0, c / np.maximum(np.abs(r), 1e-12))
        new = np.sum(w * hw * y) / np.sum(w * hw)
        if abs(new - mu) < 1e-7: break
        mu = new
    return mu


def estimates(T, z=Z, snow_m=SNOW_M, cold=None):
    rng = np.random.default_rng(SEED); out = []
    for c, Wc in T.groupby("case"):
        idx, v, E, P, y, ta, sdep, sf = daily(c)
        snowday = (sdep > snow_m) | (sf > 0) if cold is None else (ta < cold)
        rows = []
        for i, k in zip(Wc.offset.values.astype(int), Wc.k.values):
            sl = slice(i, i + k); vv = v[sl]; yy, ee, pp = y[sl], E[sl], P[sl]
            med = np.median(yy[vv])
            keep = {"P1": vv, "P2": vv & ~snowday[sl], "P3": vv & (np.abs(yy - med) <= z * SIG0)}
            keep["P4"] = keep["P2"] & keep["P3"]
            r = {}
            for m, kp in keep.items():
                fb = kp.sum() < 2
                kp = vv if fb else kp
                r["lc_" + m] = np.log(ee[kp].sum() / pp[kp].sum()); r["fb_" + m] = fb; r["drop_" + m] = int(vv.sum() - kp.sum())
            r["lc_P5"] = huber(yy[vv], pp[vv]); r["lc_P6"] = wmed(yy[vv], pp[vv])
            nd = r["drop_P4"]; pos = np.flatnonzero(vv)
            kp = vv.copy()
            if 0 < nd <= len(pos) - 2:
                kp[rng.choice(pos, nd, replace=False)] = False
            r["lc_P7"] = np.log(ee[kp].sum() / pp[kp].sum())
            rows.append(r)
        out.append(pd.DataFrame(rows, index=Wc.index))
    T = T.join(pd.concat(out))
    q = 1 + T.f_never.values
    T["e_FR_P0"] = T["e_CX_P0"] = T.f_never
    for m in POL:
        lc = T["lc_" + m].values
        T[f"e_FR_{m}"] = np.exp(lc) * q - 1
        sh = np.exp(T.m + T.w * (lc - T.m)) * q - 1
        T[f"e_CX_{m}"] = np.where(T.same_unit == 1, sh, T[f"e_FR_{m}"])
    return T


def summ(T, col):
    a = np.abs(T[col].values); w = T.wt.values
    return dict(loss=float(np.average(loss(T[col]), weights=w)), MAE=float(np.average(a, weights=w)), median=EN.wmedian(a, w),
                P90=EN.wquant(a, w, 0.9), exc5=float(np.average(a > 0.05, weights=w)),
                fail=float(np.average(a > np.abs(T.f_never.values), weights=w)))


def paired(T, a, b, tag):
    d = pd.Series((loss(T[a]) - loss(T[b])).values * T.wt.values, index=T.index)
    cv = d.groupby(T.case).sum() / T.groupby("case").wt.sum()
    cs = T.groupby("case")[["src_site", "tgt_site"]].first().loc[cv.index]; vals = []
    for wb in EN.unit_bootstrap_weights(cs.src_site.values, cs.tgt_site.values, EN.stream(SEED, tag), NB):
        vals.append(np.sum(wb * cv.values) / max(wb.sum(), 1e-9))
    return float(cv.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


RES, PR, ACT, TT = [], [], [], {}
for nm, T0 in (("dev", D), ("ext", X)):
    T = estimates(T0); TT[nm] = T
    for m in ("P2", "P3", "P4"):
        ACT.append(dict(set=nm, policy=m, windows_with_drop=float(np.average(T["drop_" + m] > 0, weights=T.wt)),
                        mean_days_dropped=float(np.average(T["drop_" + m], weights=T.wt)), fallback=float(np.average(T["fb_" + m], weights=T.wt))))
    groups = [("all", T), ("cross-system", T[T.same_unit == 0]), ("same-system", T[T.same_unit == 1])] + \
             [(f"k={k}", t) for k, t in T.groupby("k")] + [(f"site {s}", t) for s, t in T.groupby("tgt_site")]
    for g, t in groups:
        for act in ("FR", "CX"):
            for m in ["P0"] + POL:
                RES.append(dict(set=nm, group=g, action=act, policy=m, windows=len(t), **summ(t, f"e_{act}_{m}")))
    for m in ("P2", "P3", "P4", "P5", "P6", "P7"):
        for g, t in (("all", T), ("k<=7", T[T.k <= 7]), ("k>=30", T[T.k >= 30])):
            mm, lo, hi = paired(t, f"e_CX_{m}", "e_CX_P1", (nm, g, m, "P1"))
            PR.append(dict(set=nm, group=g, comparison=f"{m} - P1", mean=mm, lo=lo, hi=hi))
    mm, lo, hi = paired(T, "e_CX_P4", "e_CX_P7", (nm, "P4", "P7")); PR.append(dict(set=nm, group="all", comparison="P4 - P7 (equal days)", mean=mm, lo=lo, hi=hi))
RES = pd.DataFrame(RES); PR = pd.DataFrame(PR); ACT = pd.DataFrame(ACT)
say(ACT.round(3).to_string())
say(RES[(RES.group == "all")].round(4).to_string())
say(RES[RES.group.str.startswith("k=") & (RES.action == "CX")].pivot_table(index=["set", "group"], columns="policy", values="loss").round(4).to_string())
say(RES[RES.group.str.startswith("site") & (RES.action == "CX")].pivot_table(index=["set", "group"], columns="policy", values="loss").round(4).to_string())
say(PR.round(4).to_string())

# threshold sensitivity (development values frozen elsewhere)
SEN = []
for label, kw in (("Z=3", dict(z=3.0)), ("Z=5", dict(z=5.0)), ("Z=6", dict(z=6.0)), ("snow>0.001 m", dict(snow_m=0.001)),
                  ("snow>0.05 m", dict(snow_m=0.05)), ("cold<0 C", dict(cold=0.0)), ("cold<2 C", dict(cold=2.0)), ("cold<4 C", dict(cold=4.0))):
    for nm, T0 in (("dev", D), ("ext", X)):
        T = estimates(T0, **kw)
        for m in ("P2", "P3", "P4"):
            SEN.append(dict(setting=label, set=nm, policy=m, **summ(T, f"e_CX_{m}")))
        SEN.append(dict(setting=label, set=nm, policy="P1", **summ(T, "e_CX_P1")))
SEN = pd.DataFrame(SEN); say(SEN.pivot_table(index=["set", "setting"], columns="policy", values="loss").round(4).to_string())

with pd.ExcelWriter(os.path.join(W, "j09_policies.xlsx")) as xw:
    RES.to_excel(xw, sheet_name="results", index=False); PR.to_excel(xw, sheet_name="paired", index=False)
    ACT.to_excel(xw, sheet_name="screen_activity", index=False); SEN.to_excel(xw, sheet_name="thresholds", index=False)
    pd.DataFrame([dict(sigma0=SIG0, Z=Z, snow_depth_m=SNOW_M, huber_c=1.345)]).to_excel(xw, sheet_name="frozen_values", index=False)
for nm, T in TT.items():
    T.to_parquet(os.path.join(W, f"j09_windows_{nm}.parquet"))
open(os.path.join(W, "j09_log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
