"""JPV step 4: where does the calibration error floor come from?

The calibration error of full recalibration is eps = ln c_hat - theta_fwd, i.e. the difference between the
measured/modelled energy ratio of the calibration window and that of the following year. Per case, the daily log
ratio ln(E/P) is regressed (P-weighted, whole record) on four driver groups:
  geometry     clear-sky incidence-angle (reflection) loss of the day, from geometry only (not in the PVWatts-type model)
  temperature  daily mean ambient temperature (temperature-coefficient and thermal-model mismatch)
  irradiance   daily mean plane-of-array irradiance (low-light / irradiance-level mismatch)
  trend        time since the first day (degradation, drift, slow soiling)
For each window, a driver's contribution is its coefficient times (P-weighted window mean - P-weighted forward-year
mean). The share of the mean squared calibration error explained by each group is a Shapley value over the 16
subsets of groups (each subset refitted per case). This is an in-sample attribution, not a prediction.
"""
import os, itertools, math
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "work")
STUDY = os.environ.get("ECGB_STUDY", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "study"))
GROUPS = ["geometry", "temperature", "irradiance", "trend"]
COL = {"geometry": "iam", "temperature": "ta", "irradiance": "g", "trend": "t"}
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


UD = pd.read_parquet(os.path.join(W, "j01_unit_days.parquet"))
IAML = pd.read_csv(os.path.join(W, "j01_clearsky_iamloss_doy.csv"), index_col=0)
HCS = pd.read_csv(os.path.join(W, "j01_clearsky_H_doy.csv"), index_col=0)
D = pd.read_parquet(os.path.join(W, "j02_dev_primary.parquet")); D["set"] = "dev"
X = pd.read_parquet(os.path.join(W, "j02_ext_primary.parquet")); X["set"] = "ext"
CS = pd.read_csv(os.path.join(STUDY, "work", "cases.csv"))
DT = pd.read_csv(os.path.join(STUDY, "work", "daily_case_tables.csv.gz"), parse_dates=["day"]).set_index("day")
G = {c: g[["E", "P"]] for c, g in DT.groupby("case") if c in set(D.case)}
GX = pd.read_parquet(os.path.join(W, "j01_ext_daily_cases.parquet"))
for c, g in GX.groupby(level=0):
    G[c] = g.droplevel(0)[["E", "P"]]
TGT = dict(zip(CS.case, CS.tgt.astype(str)))
TGT.update(dict(zip(pd.read_csv(os.path.join(W, "j01_ext_cases.csv")).case, pd.read_csv(os.path.join(W, "j01_ext_cases.csv")).tgt.astype(str))))


def c0(a):
    return np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)], axis=0)


rows = []
for c, Wc in pd.concat([D, X]).groupby("case"):
    u = TGT[c]; g = G[c]
    idx = pd.date_range(g.index.min(), g.index.max(), freq="D"); gg = g.reindex(idx)
    v = gg.E.notna().values & (gg.P.fillna(0).values > 0) & (gg.E.fillna(0).values > 0)
    ud = UD.loc[u].reindex(idx)
    x = pd.DataFrame({"iam": IAML[u].values[idx.dayofyear - 1], "ta": (ud.sA / ud.nh).values, "g": (ud.sG / ud.nh).values / 1000.0,
                      "t": (idx - idx[0]).days.values / 365.25})
    v &= x.notna().all(1).values
    y = np.where(v, np.log(np.where(v, gg.E.values / gg.P.values, 1.0)), 0.0)
    P = np.where(v, gg.P.values, 0.0)
    X_ = np.nan_to_num(x.values)
    # P-weighted whole-record fits for every subset of groups
    fits = {}
    for r in range(5):
        for S in itertools.combinations(range(4), r):
            A = np.column_stack([np.ones(len(idx))] + [X_[:, j] for j in S])
            sw = np.sqrt(P)
            b = np.linalg.lstsq(A[v] * sw[v, None], y[v] * sw[v], rcond=None)[0]
            fits[S] = b
    CP = c0(P); CY = c0(P * y); CX = c0(P[:, None] * X_)
    k = Wc.k.values; i = Wc.offset.values.astype(int); j1 = np.minimum(i + k + 365, len(idx))
    Pw, Pf = CP[i + k] - CP[i], CP[j1] - CP[i + k]
    yw, yf = (CY[i + k] - CY[i]) / Pw, (CY[j1] - CY[i + k]) / Pf
    dx = (CX[i + k] - CX[i]) / Pw[:, None] - (CX[j1] - CX[i + k]) / Pf[:, None]
    # residual day-to-day noise of the full model -> expected noise variance of a window mean
    A = np.column_stack([np.ones(len(idx)), X_]); res = y - A @ fits[(0, 1, 2, 3)]
    s2d = np.average(res[v] ** 2, weights=P[v])
    out = pd.DataFrame({"case": c, "k": k, "offset": i, "set": Wc.set.values, "level": Wc.level.values, "wt": Wc.wt.values,
                        "eps": np.log1p(Wc.f_always.values), "eps_lin": yw - yf, "nd": Wc.nd.values, "noise_var": s2d / Wc.nd.values,
                        "d_iam": dx[:, 0], "d_ta": dx[:, 1], "d_g": dx[:, 2], "d_t": dx[:, 3]})
    for S, b in fits.items():
        out["hat_" + "".join(map(str, S))] = dx[:, list(S)] @ b[1:] if S else 0.0
    out["b_iam"] = fits[(0, 1, 2, 3)][1]; out["b_ta"] = fits[(0, 1, 2, 3)][2]; out["b_g"] = fits[(0, 1, 2, 3)][3]; out["b_t"] = fits[(0, 1, 2, 3)][4]
    rows.append(out)
A = pd.concat(rows, ignore_index=True)
say("windows", len(A), "corr(eps, P-weighted log approx) dev %.3f ext %.3f" %
    tuple(np.corrcoef(A[A.set == s].eps, A[A.set == s].eps_lin)[0, 1] for s in ("dev", "ext")))


def v(T, S):
    key = "hat_" + "".join(map(str, S))
    return 1 - np.average((T.eps_lin - T[key]) ** 2, weights=T.wt) / np.average(T.eps_lin ** 2, weights=T.wt)


def shapley(T):
    out = {}
    for j in range(4):
        s = 0.0
        others = [m for m in range(4) if m != j]
        for r in range(4):
            for S in itertools.combinations(others, r):
                wgt = math.factorial(r) * math.factorial(3 - r) / math.factorial(4)
                s += wgt * (v(T, tuple(sorted(S + (j,)))) - v(T, S))
        out[GROUPS[j]] = s
    out["unexplained"] = 1 - v(T, (0, 1, 2, 3))
    out["expected_noise_share"] = float(np.average(T.noise_var, weights=T.wt) / np.average(T.eps_lin ** 2, weights=T.wt))
    out["rms_eps"] = float(np.sqrt(np.average(T.eps_lin ** 2, weights=T.wt)))
    return out


SH = []
for (s, k), T in A.groupby(["set", "k"]):
    SH.append(dict(set=s, k=k, windows=len(T), **shapley(T)))
for s, T in A.groupby("set"):
    SH.append(dict(set=s, k="all", windows=len(T), **shapley(T)))
for (s, lev), T in A.groupby(["set", "level"]):
    SH.append(dict(set=s, k=f"all {lev}", windows=len(T), **shapley(T)))
# robustness: squared-error shares are tail-sensitive; repeat without the largest 5 % |eps| (case-balanced) per set
for s, T in A.groupby("set"):
    q = np.quantile(np.abs(T.eps_lin), 0.95)  # unweighted window quantile
    SH.append(dict(set=s, k="all, |eps| <= P95", windows=int((np.abs(T.eps_lin) <= q).sum()), **shapley(T[np.abs(T.eps_lin) <= q])))
SH = pd.DataFrame(SH); say(SH.round(3).to_string())

# physical size of the drivers: case coefficients (median, IQR) and window differences
CO = A.groupby(["set", "case"])[["b_iam", "b_ta", "b_g", "b_t"]].first().groupby("set").describe(percentiles=[.25, .5, .75]).T
say(CO.round(4).to_string())
A.to_parquet(os.path.join(W, "j04_attribution_windows.parquet"))
with pd.ExcelWriter(os.path.join(W, "j04_attribution.xlsx")) as xw:
    SH.to_excel(xw, sheet_name="shapley", index=False); CO.to_excel(xw, sheet_name="coefficients")
open(os.path.join(W, "j04_log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
