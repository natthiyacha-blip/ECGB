"""JPV reframing, step 1: window-level data audit and features.

Builds one table per calibration window (open development cases L2-L4 and the external hold-out L2x/L4x) with
  * the forward errors of the never (NR), always (FR) and shrink (SH) strategies (365 days after the window),
  * calibration-time features (knowable when the window closes): k, valid days and hours, daily-ratio variability,
    hourly irradiance and temperature statistics, bin coverage, |ln c_hat|, prior-conflict statistic, clear-sky
    seasonal position of the window (from geometry only),
  * oracle representativeness features (window vs the forward evaluation year; used only to study the mechanism).
Restricted (Chiang Rai) data are not read. Outputs go to ../work.
"""
import os, sys, json, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.environ.get("ECGB_STUDY", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "study"))
sys.path.insert(0, os.path.join(STUDY, "scripts"))
os.environ["ECGB_OPEN_ONLY"] = "1"  # never read restricted data
import ecgb_core as C
import ecgb_engine as EN
import pvlib

OUT = os.path.join(os.path.dirname(HERE), "work"); os.makedirs(OUT, exist_ok=True)
KS = [3, 7, 14, 30, 60]
STR = ["never", "always", "threshold", "shrink", "prior", "seasonal", "shrink_cc"]
EXT_USED = [2, 33, 36, 1229, 1230, 1231, 1277, 1419, 3]
GB = np.r_[np.arange(0, 1201, 100), np.inf]          # 13 irradiance bins (W m-2)
TB = np.r_[-np.inf, np.arange(-10, 76, 5), np.inf]   # temperature bins (degC)
t0 = time.time()
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


# ------------------------------------------------------------------ cases, sites (as p09)
CS = pd.read_csv(os.path.join(STUDY, "work", "cases.csv"))
DT = pd.read_csv(os.path.join(STUDY, "work", "daily_case_tables.csv.gz"), parse_dates=["day"]).set_index("day")
DTG = {c: g[["E", "P", "n"]] for c, g in DT.groupby("case")}
CS["src_unit"] = CS.src.astype(str).str.split(":").str[0]
CS["tgt_unit"] = CS.tgt.astype(str)
CS["access"] = np.where(CS.src_unit.isin({"9002", "9003"}) | CS.tgt_unit.isin({"9002", "9003"}), "restricted", "open")
ME = json.load(open(os.path.join(C.DATA, "meta_ext.json")))
META_ALL = C.META  # open units only (open-only mode filters out the restricted units)
coord = {str(u): (META_ALL[str(u)]["lat"], META_ALL[str(u)]["lon"]) for u in C.PVDAQ_MAIN}
for u in EXT_USED:
    coord[str(u)] = (ME[str(u)]["lat"], ME[str(u)]["lon"])


def km(a, b):
    p1, p2 = np.radians(a[0]), np.radians(b[0]); dl = np.radians(b[1] - a[1])
    return 6371 * np.arccos(np.clip(np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl), -1, 1))


units = sorted(coord, key=int); parent = {u: u for u in units}
def root(u):
    while parent[u] != u: u = parent[u]
    return u
for i, a in enumerate(units):
    for b in units[i + 1:]:
        if km(coord[a], coord[b]) < 2.0: parent[root(b)] = root(a)
SITE = {u: "site_" + root(u) for u in units}
CS["src_site"] = CS.src_unit.map(lambda u: SITE.get(u, "lab"))
CS["tgt_site"] = CS.tgt_unit.map(lambda u: SITE.get(u, "lab"))
DEV = CS[(CS.access == "open") & CS.level.isin(["L2", "L3", "L4"])].copy()
say("development cases", len(DEV), DEV.level.value_counts().to_dict(), "sites", sorted(set(DEV.tgt_site)))

# ------------------------------------------------------------------ development windows (core table, open priors)
W = pd.read_parquet(os.path.join(STUDY, "work", "r2_windows_core.parquet"))
W = W[W.case.isin(DEV.case)]
keep = ["case", "level", "k", "fok", "lc", "conflict", "s2", "offset", "w", "m"] + [f"{p}_{s}" for s in STR for p in ("e", "f")]
W = W[keep].copy()
say("development windows", len(W), "with forward year", int(W.fok.sum()))

# ------------------------------------------------------------------ external windows (replicates p09 lines 367-430)
OPEN = CS[CS.access == "open"]
PROF = {}
SRC, SIG = {}, {}
for s in C.PVDAQ_MAIN:
    h = C.load(s); P = C.fit(h); SRC[s] = P
    dly = C.daily(h, C.predict(P, h)); PROF[str(s)] = EN.month_profile(dly); SIG[s] = C.sigma_k(dly, KS)


def split_years(h):
    d0 = h.day.min()
    return (h[h.day < d0 + pd.Timedelta(days=365)], h[(h.day >= d0 + pd.Timedelta(days=365)) & (h.day < d0 + pd.Timedelta(days=730))])


def load_ext(sid):
    m = ME[str(sid)]
    std = int(round(-m["lon"] / 15.0))
    shift = std - int(m["utc_shift_h"]) if abs(std - int(m["utc_shift_h"])) == 1 else 0
    if not shift:
        return C.load(sid, ext=True)
    tmp = os.path.join(C.DATA, "pvdaq_ext", f"hourly_{sid}_std.csv")  # written by p09 earlier (same content)
    if not os.path.exists(tmp):
        raw = pd.read_csv(C.hourly_path(sid, True), index_col=0, parse_dates=True)
        raw.index = raw.index + pd.Timedelta(hours=shift); raw.to_csv(tmp)
    bak = C.hourly_path
    C.hourly_path = lambda s, e=False, _t=tmp: _t if (s == sid and e) else bak(s, e)
    h = C.load(sid, ext=True); C.hourly_path = bak
    return h


HX = {s: load_ext(s) for s in EXT_USED}
xc, GX, XPROF = [], {}, {}
for t, h in HX.items():
    for s in C.PVDAQ_MAIN:
        cid = 10000 + len(xc); g = C.daily(h, C.predict(SRC[s], h)); GX[cid] = g; XPROF[cid] = PROF[str(s)]
        xc.append(dict(case=cid, level="L4x", src=str(s), tgt=str(t), src_unit=str(s), tgt_unit=str(t), src_site=SITE[str(s)],
                       tgt_site=SITE[str(t)], ln_true_scale=float(np.log(g.E.sum() / g.P.sum())), **{f"sig2_k{k}": SIG[s][k] for k in KS},
                       n_days=len(g)))
    tm_share = float(h.tmod.notna().mean())
    hh = h.dropna(subset=["tmod"]); hh = hh[hh.tmod.between(-30, 90)]
    a, b = split_years(hh) if len(hh) else (hh, hh)
    if len(hh) and tm_share > 0.8 and a.day.nunique() >= 200 and b.day.nunique() >= 200:
        for sh, th, tag in ((a, b, "A->B"), (b, a, "B->A")):
            Ps = C.fit(sh); sg = C.sigma_k(C.daily(sh, C.predict(Ps, sh)), KS)
            cid = 10000 + len(xc); g = C.daily(th, C.predict(Ps, th)); GX[cid] = g
            XPROF[cid] = EN.month_profile(C.daily(sh, C.predict(Ps, sh)))
            xc.append(dict(case=cid, level="L2x", src=f"{t}:{tag}", tgt=str(t), src_unit=str(t), tgt_unit=str(t), src_site=SITE[str(t)],
                           tgt_site=SITE[str(t)], ln_true_scale=float(np.log(g.E.sum() / g.P.sum())), **{f"sig2_k{k}": sg[k] for k in KS},
                           n_days=len(g)))
XC = pd.DataFrame(xc)
PRI = {"L2x": OPEN[OPEN.level == "L2"].ln_true_scale, "L4x": OPEN[OPEN.level == "L4"].ln_true_scale}
wx = []
for _, r in XC.iterrows():
    m, tau2 = float(PRI[r.level].mean()), float(PRI[r.level].var())
    for k in KS:
        s2 = r[f"sig2_k{k}"]
        e = EN.evaluate(GX[r.case], k, m, tau2, s2, XPROF[r.case])
        if not len(e): continue
        X = pd.DataFrame({"case": r.case, "level": r.level, "k": k, "fok": e.fok.values, "lc": e.ln_c_hat.values,
                          "conflict": np.abs(e.ln_c_hat.values - m) > 2.576 * np.sqrt(tau2 + s2), "s2": s2,
                          "offset": e.offset.values, "w": tau2 / (tau2 + s2), "m": m})
        for s_ in STR:
            X[f"e_{s_}"] = e[f"e_{s_}"].values; X[f"f_{s_}"] = e[f"f_{s_}"].values
        wx.append(X)
WX = pd.concat(wx, ignore_index=True)
say("external cases", len(XC), XC.level.value_counts().to_dict(), "windows", len(WX), "fwd", int(WX.fok.sum()), "%.0f s" % (time.time() - t0))

# ------------------------------------------------------------------ prior variance per case (tau2) for the conflict statistic
TAU2 = {}
for _, r in DEV.iterrows():
    bad = {r.src_unit, r.tgt_unit}
    o = OPEN[(OPEN.level == r.level) & ~OPEN.tgt_unit.isin(bad) & ~OPEN.src_unit.isin(bad)]
    TAU2[r.case] = float(o.ln_true_scale.var())
for _, r in XC.iterrows():
    TAU2[r.case] = float(PRI[r.level].var())


# ------------------------------------------------------------------ per-unit daily aggregates of hourly conditions
def day_aggs(h):
    h = h.copy()
    h["tm"] = h["tmod"] if "tmod" in h else np.nan
    g = h.groupby("day")
    d = pd.DataFrame({"nh": g.size(), "sG": g.poa.sum(), "sG2": (h.poa ** 2).groupby(h.day).sum(),
                      "nT": g.tm.count(), "sT": g.tm.sum(), "sT2": (h.tm ** 2).groupby(h.day).sum(),
                      "sA": g.ta.sum(), "sA2": (h.ta ** 2).groupby(h.day).sum()})
    gb = pd.cut(h.poa, GB, right=False, labels=False)
    tb = pd.cut(h.tm, TB, right=False, labels=False)
    ab = pd.cut(h.ta, TB, right=False, labels=False)
    for name, b, nb in (("g", gb, len(GB) - 1), ("t", tb, len(TB) - 1), ("a", ab, len(TB) - 1)):
        ct = pd.crosstab(h.day, b).reindex(columns=range(nb), fill_value=0)
        ct.columns = [f"{name}{j}" for j in range(nb)]
        d = d.join(ct)
    d.index = pd.to_datetime(d.index)
    return d.fillna(0.0)


UNIT_D = {}
for s in C.PVDAQ_MAIN:
    UNIT_D[str(s)] = day_aggs(C.load(s))
for s, h in HX.items():
    UNIT_D[str(s)] = day_aggs(h)
say("unit day aggregates", len(UNIT_D), "%.0f s" % (time.time() - t0))


# ------------------------------------------------------------------ clear-sky daily POA insolation by day of year (geometry only)
def clearsky_doy(meta):
    loc = pvlib.location.Location(meta["lat"], meta["lon"])
    t = pd.date_range("2019-01-01 00:30", "2019-12-31 23:30", freq="1h", tz="UTC")
    sp = loc.get_solarposition(t); cs = loc.get_clearsky(t, model="ineichen", solar_position=sp)
    poa = pvlib.irradiance.get_total_irradiance(meta["tilt"], meta["azimuth"], sp.apparent_zenith, sp.azimuth,
                                                cs.dni, cs.ghi, cs.dhi, albedo=0.2, model="isotropic")["poa_global"]
    poa = poa.where(sp.apparent_elevation > 5.0, 0.0).clip(lower=0)
    loc_day = (t + pd.Timedelta(hours=meta["lon"] / 15.0)).dayofyear  # local solar day
    H = poa.groupby(loc_day).sum() / 1000.0  # kWh m-2 d-1
    H = H.reindex(range(1, 367)); H[366] = H[365]
    # clear-sky reflection (incidence-angle) loss of the day, physical IAM model, beam + isotropic diffuse
    aoi = pvlib.irradiance.aoi(meta["tilt"], meta["azimuth"], sp.apparent_zenith, sp.azimuth)
    comp = pvlib.irradiance.get_total_irradiance(meta["tilt"], meta["azimuth"], sp.apparent_zenith, sp.azimuth,
                                                 cs.dni, cs.ghi, cs.dhi, albedo=0.2, model="isotropic")
    ok = sp.apparent_elevation > 5.0
    bl = (comp["poa_direct"] * (1 - pvlib.iam.physical(aoi))).where(ok, 0.0).clip(lower=0)
    dl = (comp["poa_diffuse"] * (1 - pvlib.iam.physical(59.0))).where(ok, 0.0).clip(lower=0)  # ~effective diffuse angle
    L = (bl + dl).groupby(loc_day).sum() / 1000.0
    L = L.reindex(range(1, 367)); L[366] = L[365]
    return H.values, (L / H).values


CSK, IAML = {}, {}
for u in coord:
    CSK[u], IAML[u] = clearsky_doy(META_ALL[u] if u in META_ALL else ME[u])
pd.DataFrame(CSK, index=range(1, 367)).to_csv(os.path.join(OUT, "j01_clearsky_H_doy.csv"))
pd.DataFrame(IAML, index=range(1, 367)).to_csv(os.path.join(OUT, "j01_clearsky_iamloss_doy.csv"))
pd.concat({u: d[["nh", "sG", "nT", "sT", "sA"]] for u, d in UNIT_D.items()}, names=["unit", "day"]).to_parquet(
    os.path.join(OUT, "j01_unit_days.parquet"))
pd.concat({c: g for c, g in GX.items()}, names=["case", "day"]).to_parquet(os.path.join(OUT, "j01_ext_daily_cases.parquet"))
XC.to_csv(os.path.join(OUT, "j01_ext_cases.csv"), index=False)


# ------------------------------------------------------------------ window features via cumulative sums on each case's calendar index
def c0(a):
    return np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)], axis=0)


def case_features(case, tgt_unit, G, Wc, tau2):
    g = G[case]
    idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
    gg = g.reindex(idx)
    v = gg.E.notna().values
    r = np.where(v, gg.E.values / np.where(gg.P.values > 0, gg.P.values, np.nan), 0.0); r = np.nan_to_num(r)
    D = UNIT_D[tgt_unit].reindex(idx).fillna(0.0)
    D.loc[~v, :] = 0.0                        # only the case's valid days
    cols = list(D.columns)
    A = c0(np.column_stack([v.astype(float), r, r ** 2, D.values]))
    j = {c: 3 + n for n, c in enumerate(cols)}
    H = CSK[tgt_unit][idx.dayofyear.values - 1]
    CH = c0(np.where(v, H, 0.0)); Hann = float(np.mean(CSK[tgt_unit][:365]))
    out = []
    for k, wk in Wc.groupby("k"):
        i = wk.offset.values.astype(int)
        S = A[i + k] - A[i]                                  # window sums
        j1 = np.minimum(i + k + 365, len(idx))
        F = A[j1] - A[i + k]                                 # forward-year sums
        nd = S[:, 0]
        mr = S[:, 1] / nd; sdr = np.sqrt(np.clip(S[:, 2] / nd - mr ** 2, 0, None) * nd / np.maximum(nd - 1, 1))

        def mom(Z, a, b, n):
            mu = Z[:, j[a]] / np.maximum(Z[:, j[n]], 1); sd = np.sqrt(np.clip(Z[:, j[b]] / np.maximum(Z[:, j[n]], 1) - mu ** 2, 0, None))
            return mu, sd
        mG, sG = mom(S, "sG", "sG2", "nh"); fG, fsG = mom(F, "sG", "sG2", "nh")
        mT, sT = mom(S, "sT", "sT2", "nT"); fT, fsT = mom(F, "sT", "sT2", "nT")
        mA, sA = mom(S, "sA", "sA2", "nh"); fA, fsA = mom(F, "sA", "sA2", "nh")
        hasT = S[:, j["nT"]] >= 0.8 * S[:, j["nh"]]

        def binstats(Z, Zf, p, nb):
            c = Z[:, [j[f"{p}{b}"] for b in range(nb)]]; cf = Zf[:, [j[f"{p}{b}"] for b in range(nb)]]
            cov = (c >= 3).sum(1)                             # bins with >= 3 hours
            pw = c / np.maximum(c.sum(1, keepdims=True), 1); pf = cf / np.maximum(cf.sum(1, keepdims=True), 1)
            share_fwd_covered = (pf * (c >= 3)).sum(1)        # share of forward hours in bins seen in the window
            return cov, share_fwd_covered, np.abs(np.cumsum(pw - pf, 1)).sum(1)   # W1 in bin units
        covG, shG, w1G = binstats(S, F, "g", len(GB) - 1)
        covT, shT, w1T = binstats(S, F, "t", len(TB) - 1)
        covA, shA, w1A = binstats(S, F, "a", len(TB) - 1)
        Hw = (CH[i + k] - CH[i]) / nd
        X = pd.DataFrame({
            "nd": nd, "nh": S[:, j["nh"]], "cv_r": sdr / mr, "se_r": sdr / mr / np.sqrt(nd),
            "mean_g": mG, "cv_g": sG / np.maximum(mG, 1), "mean_ta": mA, "sd_ta": sA, "mean_tm": np.where(hasT, mT, np.nan),
            "sd_tm": np.where(hasT, sT, np.nan), "cov_g": covG, "cov_ta": covA, "cov_tm": np.where(hasT, covT, np.nan),
            "cs_pos": np.log(Hw / Hann),                       # clear-sky seasonal position (geometry only)
            "z_conf": np.abs(wk.lc.values - wk.m.values) / np.sqrt(tau2 + wk.s2.values),
            # oracle (forward year) representativeness
            "o_smd_g": (mG - fG) / np.maximum(fsG, 1), "o_smd_ta": (mA - fA) / np.maximum(fsA, 1e-6),
            "o_smd_tm": np.where(hasT, (mT - fT) / np.maximum(fsT, 1e-6), np.nan),
            "o_w1_g": w1G, "o_w1_ta": w1A, "o_w1_tm": np.where(hasT, w1T, np.nan),
            "o_share_g": shG, "o_share_ta": shA, "o_share_tm": np.where(hasT, shT, np.nan)}, index=wk.index)
        out.append(X)
    return pd.concat(out)


def build(Wall, cases, G):
    feats = []
    for c, Wc in Wall.groupby("case"):
        r = cases.loc[c]
        feats.append(case_features(c, str(r.tgt_unit), G, Wc, TAU2[c]))
    F = pd.concat(feats)
    T = Wall.join(F)
    T = T.merge(cases[["src_unit", "tgt_unit", "src_site", "tgt_site", "ln_true_scale"]], left_on="case", right_index=True)
    T["abs_lc"] = np.abs(T.lc)
    T["same_unit"] = (T.src_unit == T.tgt_unit).astype(int)
    return T


DEVI = DEV.set_index("case"); XCI = XC.set_index("case")
TD = build(W, DEVI, DTG)
TX = build(WX, XCI, GX)
TD.to_parquet(os.path.join(OUT, "j01_windows_dev.parquet")); TX.to_parquet(os.path.join(OUT, "j01_windows_ext.parquet"))

# ------------------------------------------------------------------ audit
aud = []
for name, T in (("dev", TD), ("ext", TX)):
    for (lev, k), t in T.groupby(["level", "k"]):
        f = t[t.fok]
        aud.append(dict(set=name, level=lev, k=k, cases=t.case.nunique(), target_units=t.tgt_unit.nunique(), target_sites=t.tgt_site.nunique(),
                        windows=len(t), windows_fwd=len(f), nonoverlap_fwd=int((f.offset % k == 0).sum()),
                        share_tm=float(t.mean_tm.notna().mean()), fail_share_fwd=float((np.abs(f.f_always) > np.abs(f.f_never)).mean()),
                        med_nd=float(t.nd.median()), med_cv_r=float(t.cv_r.median()), med_abs_cs_pos=float(t.cs_pos.abs().median())))
AUD = pd.DataFrame(aud)
AUD.to_csv(os.path.join(OUT, "j01_audit.csv"), index=False)
miss = pd.DataFrame({n: T.isna().mean() for n, T in (("dev", TD), ("ext", TX))})
miss.to_csv(os.path.join(OUT, "j01_missing_share.csv"))
say(AUD.to_string())
say("done %.0f s" % (time.time() - t0))
open(os.path.join(OUT, "j01_log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
