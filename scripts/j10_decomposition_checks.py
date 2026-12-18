"""JPV step 10: checks of the five-part decomposition of the unexplained calibration error (j06).

(a) arithmetic: the five component differences add to U exactly, so the shares E[U_j U]/E[U^2] add to 1;
(b) sensitivity to the smoothing span of the slow part (15, 31, 61 days) and to the anomaly threshold (3, 4, 5 MAD);
(c) the shift of dominance with window length, per target site (systems and climates);
(d) ERA5 plausibility checks (open units only):
    snow-like anomalous days vs ERA5 snow on the ground or snowfall (odds ratio);
    slow residual vs days since the last rain >= 1 mm (soiling hypothesis);
    rain events (>= 5 mm after >= 7 dry days): mean residual 1-7 days after minus 1-7 days before.
All of this is in-sample attribution with whole-record fits; it is not used by any calibration-time rule.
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
SR = {u: pd.read_csv(os.path.join(W, "era5_snow_rain", f"{u}.csv"), index_col=0, parse_dates=True) for u in set(TGT[c] for c in G)}
COMP = ["snow", "low", "high", "slow", "fast"]
ALLW = pd.concat([D, X])


def c0(a):
    return np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)], axis=0)


def decompose(c, Wc, span=31, zmad=4.0, keep_days=False):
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
    CP = c0(P); CC = {k_: c0(P * p.values) for k_, p in parts.items()}; CR = c0(P * np.nan_to_num(r.values))
    k = Wc.k.values; i = Wc.offset.values.astype(int); j1 = np.minimum(i + k + 365, len(idx))
    Pw, Pf = CP[i + k] - CP[i], CP[j1] - CP[i + k]
    out = pd.DataFrame({"case": c, "set": Wc.set.values, "k": k, "wt": Wc.wt.values, "tgt_site": Wc.tgt_site.values})
    for k_ in COMP:
        out[k_] = (CC[k_][i + k] - CC[k_][i]) / Pw - (CC[k_][j1] - CC[k_][i + k]) / Pf
    out["U"] = out[COMP].sum(1)
    out["U_direct"] = (CR[i + k] - CR[i]) / Pw - (CR[j1] - CR[i + k]) / Pf
    days = None
    if keep_days:
        days = pd.DataFrame({"unit": u, "r": r, "v": v, "snow_like": snow, "anom": anom, "slow": slow.where(v), "cold": cold}, index=idx)
    return out, days


def shares(T):
    den = np.average(T.U ** 2, weights=T.wt)
    return {k_: float(np.average(T[k_] * T.U, weights=T.wt) / den) for k_ in COMP}


# (a) + (b)
SEN, base_days = [], []
for span in (15, 31, 61):
    for zmad in (3.0, 4.0, 5.0):
        rows = []
        for c, Wc in ALLW.groupby("case"):
            o, dd = decompose(c, Wc, span, zmad, keep_days=(span == 31 and zmad == 4.0))
            rows.append(o)
            if dd is not None: base_days.append(dd.assign(case=c))
        U = pd.concat(rows, ignore_index=True)
        if span == 31 and zmad == 4.0:
            say("(a) max |sum of components - direct U| = %.2e" % float(np.abs(U.U - U.U_direct).max()))
            BASE = U
        for (s, kk), t in [((s, "all"), t) for s, t in U.groupby("set")] + [((s, k), t) for (s, k), t in U.groupby(["set", "k"])]:
            SEN.append(dict(span=span, zmad=zmad, set=s, k=kk, **shares(t)))
SEN = pd.DataFrame(SEN)
SEN["anomaly"] = SEN[["snow", "low", "high"]].sum(1)
say("(b) anomaly (snow+low+high) and slow shares by k\n",
    SEN[SEN.k != "all"].pivot_table(index=["set", "span", "zmad"], columns="k", values=["anomaly", "slow"]).round(2).to_string())

# (c) per target site, k <= 7 vs k >= 30
PS = []
for (s, site), t in BASE.groupby(["set", "tgt_site"]):
    for lab, tt in (("k<=7", t[t.k <= 7]), ("k>=30", t[t.k >= 30])):
        if len(tt) < 20: continue
        sh = shares(tt); PS.append(dict(set=s, site=site, window=lab, windows=len(tt), anomaly=sh["snow"] + sh["low"] + sh["high"], **sh))
PS = pd.DataFrame(PS)
say("(c) per site\n", PS.pivot_table(index=["set", "site"], columns="window", values=["anomaly", "slow", "fast"]).round(2).to_string())
piv = PS.pivot_table(index=["set", "site"], columns="window", values="slow").dropna()
say("sites where the slow share is larger for k>=30 than for k<=7: %d of %d" % (int((piv["k>=30"] > piv["k<=7"]).sum()), len(piv)))

# (d) ERA5 checks on unit-days (each unit once)
DD = pd.concat(base_days).reset_index().rename(columns={"index": "day"}).drop_duplicates(["unit", "day"])
DD = DD[DD.v]
SRd = pd.concat({u: s for u, s in SR.items()}, names=["unit", "day"]).reset_index()
DD = DD.merge(SRd, on=["unit", "day"], how="left")
DD["era5_snow"] = (DD.snow_depth_max_m > 0.01) | (DD.snowfall_cm > 0)
res = []
for lab, t in (("all days", DD), ("cold-season days (Nov-Mar, Ta<2 C)", DD[DD.cold])):
    a = ((t.snow_like) & t.era5_snow).sum(); b = ((t.snow_like) & ~t.era5_snow).sum()
    c_ = ((~t.snow_like) & t.era5_snow).sum(); d_ = ((~t.snow_like) & ~t.era5_snow).sum()
    res.append(dict(subset=lab, snow_like_days=int(a + b), share_snow_like_with_era5_snow=a / max(a + b, 1),
                    share_other_days_with_era5_snow=c_ / max(c_ + d_, 1), odds_ratio=(a * d_) / max(b * c_, 1)))
SNOWCHK = pd.DataFrame(res); say("(d) snow check\n", SNOWCHK.round(3).to_string())

# soiling: days since rain >= 1 mm, per unit; slow residual by bins
ds = []
for u, t in DD.groupby("unit"):
    s = SR[u].reindex(pd.date_range(t.day.min() - pd.Timedelta(days=60), t.day.max()))
    cnt, last = [], None
    for dday, rr in zip(s.index, s.precip_mm.fillna(0).values):
        last = dday if rr >= 1.0 else last
        cnt.append(np.nan if last is None else (dday - last).days)
    ds.append(pd.DataFrame({"unit": u, "day": s.index, "dsr": cnt}))
DD = DD.merge(pd.concat(ds), on=["unit", "day"], how="left")
DD["dsr_bin"] = pd.cut(DD.dsr, [-1, 0, 3, 7, 14, 30, 400], labels=["0", "1-3", "4-7", "8-14", "15-30", ">30"])
SOIL = DD[~DD.anom].groupby(["unit", "dsr_bin"], observed=True).slow.mean().unstack()
say("(d) mean slow residual (log ratio) by days since rain >= 1 mm, per unit\n", SOIL.round(4).to_string())
from scipy.stats import spearmanr
sp = DD[~DD.anom].groupby("unit").apply(lambda t: spearmanr(t.dsr, t.slow, nan_policy="omit")[0], include_groups=False)
say("Spearman(days since rain, slow residual) per unit:", sp.round(2).to_dict(), "| negative in %d of %d units" % (int((sp < 0).sum()), sp.notna().sum()))

# rain events after dry spells
EV = []
for u, t in DD.groupby("unit"):
    s = SR[u]; tt = t.set_index("day")
    rain = s.precip_mm.fillna(0)
    for dday in rain.index[rain >= 5.0]:
        prev = rain.loc[dday - pd.Timedelta(days=7): dday - pd.Timedelta(days=1)]
        if len(prev) == 7 and (prev < 1.0).all():
            before = tt.r.reindex(pd.date_range(dday - pd.Timedelta(days=7), dday - pd.Timedelta(days=1))).dropna()
            after = tt.r.reindex(pd.date_range(dday + pd.Timedelta(days=1), dday + pd.Timedelta(days=7))).dropna()
            if len(before) >= 3 and len(after) >= 3:
                EV.append(dict(unit=u, day=dday, jump=after.mean() - before.mean()))
EV = pd.DataFrame(EV)
if len(EV):
    sm = EV.groupby("unit").jump.agg(["count", "mean", "median"])
    say("(d) rain-event step (mean residual after - before), per unit\n", sm.round(4).to_string())
    say("pooled: events %d, mean %.4f, median %.4f, share positive %.2f" % (len(EV), EV.jump.mean(), EV.jump.median(), (EV.jump > 0).mean()))

with pd.ExcelWriter(os.path.join(W, "j10_decomposition_checks.xlsx")) as xw:
    SEN.to_excel(xw, sheet_name="span_threshold", index=False); PS.to_excel(xw, sheet_name="per_site", index=False)
    SNOWCHK.to_excel(xw, sheet_name="era5_snow", index=False); SOIL.to_excel(xw, sheet_name="days_since_rain")
    sp.rename("spearman").to_frame().to_excel(xw, sheet_name="dsr_spearman")
    if len(EV): EV.to_excel(xw, sheet_name="rain_events", index=False)
open(os.path.join(W, "j10_log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
