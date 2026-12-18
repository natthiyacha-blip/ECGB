"""JPV step 6: what is in the unexplained part of the calibration error?

Per case, the daily log ratio y = ln(E/P) is fitted on the four driver groups of j04 (whole record, P-weighted);
the residual r of each valid day is split additively into
  anomaly  days with |r - 31-day rolling median| > 4 robust SD (MAD), split into
           snow-like  (negative, daily mean ambient temperature < 2 degC, Nov-Mar)
           low        (other negative: outages of strings/inverter, curtailment, partial shading, data faults)
           high       (positive: sensor faults, irradiance under-reading)
  slow     31-day centred P-weighted rolling mean of the non-anomalous residual (soiling and cleaning, sensor drift,
           multi-week weather regimes)
  fast     the rest (day-to-day weather noise)
The unexplained part of a window, U = (window - forward) P-weighted mean residual, is the sum of the same differences
of each component. Shares are E[U_j U] / E[U^2] (case-balanced), which add to 1. The fast part is compared with the
value expected for independent days, sum of P^2 s^2 / (sum P)^2, to show residual autocorrelation.
"""
import os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "work"); STUDY = os.environ.get("ECGB_STUDY", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "study"))
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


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
COMP = ["snow", "low", "high", "slow", "fast"]


def c0(a):
    return np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)], axis=0)


rows, days = [], []
for c, Wc in pd.concat([D, X]).groupby("case"):
    u = TGT[c]; g = G[c]
    idx = pd.date_range(g.index.min(), g.index.max(), freq="D"); gg = g.reindex(idx)
    ud = UD.loc[u].reindex(idx)
    x = pd.DataFrame({"iam": IAML[u].values[idx.dayofyear - 1], "ta": (ud.sA / ud.nh).values, "g": (ud.sG / ud.nh).values / 1000.0,
                      "t": (idx - idx[0]).days.values / 365.25}, index=idx)
    v = (gg.E.notna() & (gg.P > 0) & (gg.E > 0)).values & x.notna().all(1).values
    y = np.where(v, np.log(np.where(v, gg.E.values / gg.P.values, 1.0)), 0.0); P = np.where(v, gg.P.values, 0.0)
    A_ = np.column_stack([np.ones(len(idx)), np.nan_to_num(x.values)]); sw = np.sqrt(P)
    b = np.linalg.lstsq(A_[v] * sw[v, None], y[v] * sw[v], rcond=None)[0]
    r = pd.Series(np.where(v, y - A_ @ b, np.nan), index=idx)
    med = r.rolling(31, center=True, min_periods=5).median()
    dev = r - med
    mad = 1.4826 * np.nanmedian(np.abs(dev - np.nanmedian(dev)))
    anom = (np.abs(dev) > 4 * mad) & r.notna()
    cold = (x.ta < 2.0) & idx.month.isin([11, 12, 1, 2, 3])
    snow = anom & (dev < 0) & cold; low = anom & (dev < 0) & ~cold; high = anom & (dev > 0)
    clean = r.where(~anom)
    Pc = pd.Series(np.where(~anom & v, P, 0.0), index=idx)
    slow = (clean.fillna(0) * Pc).rolling(31, center=True, min_periods=1).sum() / Pc.rolling(31, center=True, min_periods=1).sum()
    slow = slow.where(~anom & v, 0.0).fillna(0.0)
    fast = (clean - slow).where(~anom & v, 0.0).fillna(0.0)
    parts = {"snow": r.where(snow, 0.0).fillna(0.0), "low": r.where(low, 0.0).fillna(0.0), "high": r.where(high, 0.0).fillna(0.0),
             "slow": slow, "fast": fast}
    s2f = np.average(fast.values[v & ~anom.values] ** 2, weights=P[v & ~anom.values])
    CP, CP2 = c0(P), c0(P ** 2); CC = {k_: c0(P * p.values) for k_, p in parts.items()}
    k = Wc.k.values; i = Wc.offset.values.astype(int); j1 = np.minimum(i + k + 365, len(idx))
    Pw, Pf = CP[i + k] - CP[i], CP[j1] - CP[i + k]
    out = pd.DataFrame({"case": c, "set": Wc.set.values, "level": Wc.level.values, "k": k, "wt": Wc.wt.values})
    for k_ in COMP:
        out[k_] = (CC[k_][i + k] - CC[k_][i]) / Pw - (CC[k_][j1] - CC[k_][i + k]) / Pf
        out[k_ + "_win"] = (CC[k_][i + k] - CC[k_][i]) / Pw          # window side only (what screening can remove)
    out["U"] = out[COMP].sum(1)
    out["fast_iid_var"] = s2f * ((CP2[i + k] - CP2[i]) / Pw ** 2 + (CP2[j1] - CP2[i + k]) / Pf ** 2)
    rows.append(out)
    days.append(dict(case=c, set=Wc.set.iloc[0], valid_days=int(v.sum()), snow_days=int(snow.sum()), low_days=int(low.sum()),
                     high_days=int(high.sum()), mad=mad, sd_slow=float(np.sqrt(np.average(slow.values[v] ** 2, weights=P[v]))),
                     sd_fast=float(np.sqrt(s2f)), ac1_fast=float(pd.Series(np.where(v & ~anom.values, fast, np.nan)).autocorr(1))))
U = pd.concat(rows, ignore_index=True); DY = pd.DataFrame(days)

res = []
for key, T in [((s, "all"), t) for s, t in U.groupby("set")] + [((s, k), t) for (s, k), t in U.groupby(["set", "k"])]:
    den = np.average(T.U ** 2, weights=T.wt)
    r_ = dict(set=key[0], k=key[1], windows=len(T), rms_U=float(np.sqrt(den)))
    for k_ in COMP:
        r_[k_] = float(np.average(T[k_] * T.U, weights=T.wt) / den)
    for k_ in ("snow", "low", "high"):
        r_[k_ + "_window_side"] = float(np.average(T[k_ + "_win"] * T.U, weights=T.wt) / den)
    r_["fast_if_independent_days"] = float(np.average(T.fast_iid_var, weights=T.wt) / den)
    res.append(r_)
RES = pd.DataFrame(res)
say("shares of the unexplained mean square (add to 1)\n", RES.round(3).to_string())
say("\nanomalous days per case (median over cases) and residual properties\n",
    DY.groupby("set")[["valid_days", "snow_days", "low_days", "high_days", "mad", "sd_slow", "sd_fast", "ac1_fast"]].median().round(4).to_string())
say("\nshare of anomalous days:", (DY.groupby("set")[["snow_days", "low_days", "high_days"]].sum().div(DY.groupby("set").valid_days.sum(), axis=0) * 100).round(2).to_dict())
with pd.ExcelWriter(os.path.join(W, "j06_unexplained.xlsx")) as xw:
    RES.to_excel(xw, sheet_name="shares", index=False); DY.to_excel(xw, sheet_name="cases", index=False)
open(os.path.join(W, "j06_log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
