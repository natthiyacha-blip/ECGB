"""JPV step 5 (revised Novelty 3): a geometry-based, data-availability-aware timing rule for calibration windows.

The clear-sky seasonal position of a window, cs = ln(mean clear-sky POA insolation of ALL its calendar days / annual
mean), depends on the array geometry and the calendar only (rev3; rev1-rev2 averaged over valid days only). A window is
usable when >= 60 % of its days are valid; this availability check uses data up to the window end only.
rev3 (5.1): stopping days are chosen with calibration_stats() alone; evaluation_stats() (the 365 days after a window)
is computed only after the stopping days of all policies are fixed, and starts without a valid evaluation are dropped
jointly for all policies. Policies for full recalibration (FR) from a start day:
  P0  fixed      stop after the nominal k days
  P1  timing     stop after k days if cs >= C_STOP; otherwise keep collecting until the window's cs >= C_STOP
                 (cap K_MAX days)
  P2  matched    every start of a case-k cell stops after the mean P1 length of that cell, i.e. the same amount of
                 extra data spent without regard to season
P2 separates "more days" from "more representative days". The threshold C_STOP = -0.15 was read off the
development tables (FR loss jumps below it) and is frozen for the external test; a grid is a sensitivity.
Forward evaluation: the 365 days after the window (>= 180 valid days), as in the main analysis.
Start days every 7 days; weights: every case-k cell totals 1; intervals: two-way site-cluster bootstrap.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.environ.get("ECGB_STUDY", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "study")), "scripts"))
import ecgb_engine as EN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "work"); STUDY = os.environ.get("ECGB_STUDY", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "study"))
SEED, NB = 20261218, 1000
C_STOP, K_MAX, STEP = -0.15, 180, 7
ND = 50   # draws of the equal-budget control (rev2)
ND_MAX = 200   # rev3: stability check with more draws (the first ND draws are the rev2 setting)
CS_MODE = os.environ.get("ECGB_CS_MODE", "all")   # "all" (main) or "valid" (attribution run: rev2 cs, rev3 split)
SFX = "" if CS_MODE == "all" else "_csvalid"
KS = [7, 14, 30]
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def loss(e):
    a = np.abs(e); return a + 0.05 * (a > 0.05)


HCS = pd.read_csv(os.path.join(W, "j01_clearsky_H_doy.csv"), index_col=0)
CS = pd.read_csv(os.path.join(STUDY, "work", "cases.csv"))
XC = pd.read_csv(os.path.join(W, "j01_ext_cases.csv"))
DEVW = pd.read_parquet(os.path.join(W, "j02_dev_primary.parquet"))
dev_ids = set(DEVW.case)
SITE = pd.concat([DEVW.groupby("case")[["src_site", "tgt_site", "src_unit", "tgt_unit"]].first(),
                  XC.set_index("case")[["src_site", "tgt_site", "src_unit", "tgt_unit"]].astype(str)])
DT = pd.read_csv(os.path.join(STUDY, "work", "daily_case_tables.csv.gz"), parse_dates=["day"]).set_index("day")
G = {c: g[["E", "P"]] for c, g in DT.groupby("case") if c in dev_ids}
for c, g in pd.read_parquet(os.path.join(W, "j01_ext_daily_cases.parquet")).groupby(level=0):
    G[c] = g.droplevel(0)[["E", "P"]]


def c0(a):
    return np.concatenate([[0.0], np.cumsum(a)])


def case_policies(c, c_stop=C_STOP):
    u = str(SITE.loc[c, "tgt_unit"]); g = G[c]
    idx = pd.date_range(g.index.min(), g.index.max(), freq="D"); gg = g.reindex(idx)
    v = (gg.E.notna() & (gg.P > 0) & (gg.E > 0)).values
    E, P = np.where(v, gg.E.values, 0.0), np.where(v, gg.P.values, 0.0)
    H = HCS[u].values[idx.dayofyear - 1]; Hann = HCS[u].values[:365].mean()
    # rev3 (5.2): cs from ALL calendar days of the window (clear-sky geometry only, no data-availability mask)
    CE, CPp, CV, CH = c0(E), c0(P), c0(v.astype(float)), c0(H if CS_MODE == "all" else np.where(v, H, 0.0))
    n = len(idx); out = []; cnt_rows = []

    # rev3 (5.1): the stopping decision uses ONLY calibration_stats (data up to the window end); evaluation_stats
    # (the 365 days after a window) is called only after every policy's stopping day has been fixed.
    def calibration_stats(i, L):
        if i + L > n: return None
        nd, Ew, Pw = CV[i + L] - CV[i], CE[i + L] - CE[i], CPp[i + L] - CPp[i]
        if nd < 0.6 * L or Ew <= 0 or Pw <= 0: return None
        return dict(nd=nd, lc=np.log(Ew / Pw))

    def cs_geom(i, L):
        if CS_MODE == "all": return np.log((CH[i + L] - CH[i]) / L / Hann)
        nd = CV[i + L] - CV[i]                     # attribution variant: rev2 valid-day cs (still calibration-only)
        return np.log((CH[i + L] - CH[i]) / nd / Hann) if nd > 0 else -np.inf

    def evaluation_stats(lc, e0):
        if e0 >= n: return np.nan
        j1 = min(e0 + 365, n); Ef, Pf, Vf = CE[j1] - CE[e0], CPp[j1] - CPp[e0], CV[j1] - CV[e0]
        if Vf < 180 or Ef <= 0 or Pf <= 0: return np.nan
        return np.exp(lc) * Pf / Ef - 1

    for k in KS:
        rows = []; cn = dict(case=c, k=k, c_stop=c_stop, candidates=0, cal_invalid_k=0, no_stop_in_record=0,
                             matched_cal_invalid=0, eval_invalid=0, kept=0)
        for i in range(0, n - k, STEP):
            cn["candidates"] += 1
            s0 = calibration_stats(i, k)
            if s0 is None: cn["cal_invalid_k"] += 1; continue
            cs0 = cs_geom(i, k); k1, s1 = k, s0
            if cs0 < c_stop:
                s1 = None
                for kk in range(k + 1, K_MAX + 1):
                    if i + kk > n: break
                    if cs_geom(i, kk) >= c_stop:
                        t = calibration_stats(i, kk)
                        if t is not None: s1, k1 = t, kk; break
                if s1 is None:                     # never representative within the cap: stop at the cap
                    k1 = K_MAX; s1 = calibration_stats(i, k1)
                    if s1 is None: cn["no_stop_in_record"] += 1; continue
            capped = bool(k1 > k and cs_geom(i, k1) < c_stop)
            rows.append(dict(case=c, k=k, start=i, cs0=cs0, nd0=s0["nd"], lc0=s0["lc"], days1=k1, nd1=s1["nd"], lc1=s1["lc"],
                             extended=k1 > k, capped=capped))
        R = pd.DataFrame(rows)
        if not len(R): cnt_rows.append(cn); continue
        km = int(round(R.days1.mean()))           # P2: the same mean length, regardless of season (no outcome data used)
        s2 = [calibration_stats(i, km) for i in R.start]
        R["days2"] = km; R["nd2"] = [x["nd"] if x else np.nan for x in s2]; R["lc2"] = [x["lc"] if x else np.nan for x in s2]
        cn["matched_cal_invalid"] = int(R.lc2.isna().sum()); R = R[R.lc2.notna()].reset_index(drop=True)
        # all stopping days are now fixed: evaluate each policy on the 365 days after its own window
        R["f0"] = [evaluation_stats(a, i + k) for a, i in zip(R.lc0, R.start)]
        R["f1"] = [evaluation_stats(a, i + int(L)) for a, i, L in zip(R.lc1, R.start, R.days1)]
        R["f2"] = [evaluation_stats(a, i + km) for a, i in zip(R.lc2, R.start)]
        bad = R[["f0", "f1", "f2"]].isna().any(axis=1)   # starts dropped jointly for all policies
        cn["eval_invalid"] = int(bad.sum()); R = R[~bad].reset_index(drop=True); cn["kept"] = len(R); cnt_rows.append(cn)
        if not len(R): continue
        # common evaluation year (revision 5.2): for each start, all three policies are scored on the same 365 days,
        # beginning after the longest of the three windows
        fc = {0: [], 1: [], 2: []}
        for i, k1_, in zip(R.start.values, R.days1.values):
            e0 = i + max(k, int(k1_), km)
            if e0 < n:
                j1 = min(e0 + 365, n)
                Ef, Pf, Vf = CE[j1] - CE[e0], CPp[j1] - CPp[e0], CV[j1] - CV[e0]
                ok = Vf >= 180 and Ef > 0 and Pf > 0
            else:
                ok = False
            for p_, kk in ((0, k), (1, int(k1_)), (2, km)):
                if ok and i + kk <= n and CPp[i + kk] - CPp[i] > 0 and CE[i + kk] - CE[i] > 0:
                    fc[p_].append((CE[i + kk] - CE[i]) / (CPp[i + kk] - CPp[i]) * Pf / Ef - 1)
                else:
                    fc[p_].append(np.nan)
        R["f0c"], R["f1c"], R["f2c"] = fc[0], fc[1], fc[2]
        e0c = np.minimum(R.start.values + np.maximum(np.maximum(k, R.days1.values.astype(int)), km), n)
        R["vfc"] = CV[np.minimum(e0c + 365, n)] - CV[e0c]          # valid days in the common evaluation year
        # rev2: equal-budget season-blind control. The extensions the timing rule makes in this case-k cell
        # (days1 - k, zero for non-extended starts) are randomly re-assigned to the cell's starts (ND draws), so the
        # control spends exactly the same extra days in the same case, without regard to season. Each draw scores
        # timing and control on the same evaluation year (after the longer of the two windows).
        st = R.start.values.astype(int); Lt = R.days1.values.astype(int); ext_d = Lt - k
        rng = np.random.default_rng(abs(hash((int(c), int(k)))) % (2 ** 32))
        lt_sum, lr_sum, cnt, ndr_sum = np.zeros(len(R)), np.zeros(len(R)), np.zeros(len(R)), np.zeros(len(R))

        def fw(i, L, e0):
            # rev3 (5.3): the same 60 % valid-day criterion as every other policy
            j1 = np.minimum(e0 + 365, n); ok = (e0 < n) & (i + L <= n)
            i2 = np.minimum(i + L, n); e0 = np.minimum(e0, n)
            Ew, Pw, Nw = CE[i2] - CE[i], CPp[i2] - CPp[i], CV[i2] - CV[i]
            Ef, Pf, Vf = CE[j1] - CE[e0], CPp[j1] - CPp[e0], CV[j1] - CV[e0]
            ok &= (Ew > 0) & (Pw > 0) & (Nw >= 0.6 * L) & (Ef > 0) & (Pf > 0) & (Vf >= 180)
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(ok, Ew / Pw * Pf / Ef - 1, np.nan), Nw
        for d in range(ND_MAX):
            Lr = k + rng.permutation(ext_d); e0 = st + np.maximum(Lt, Lr)
            (ft, _), (fr, nr) = fw(st, Lt, e0), fw(st, Lr, e0); ok = np.isfinite(ft) & np.isfinite(fr)
            lt_sum[ok] += loss(ft[ok]); lr_sum[ok] += loss(fr[ok]); cnt[ok] += 1; ndr_sum[ok] += nr[ok]
            if d + 1 == ND:                         # snapshot after the first ND draws (rev2 setting)
                with np.errstate(invalid="ignore"):
                    R["loss_t_eb"], R["loss_r_eb"], R["eb_draws"] = lt_sum / cnt, lr_sum / cnt, cnt.copy()
        with np.errstate(invalid="ignore"):
            R["loss_t_eb200"], R["loss_r_eb200"], R["eb_draws200"] = lt_sum / cnt, lr_sum / cnt, cnt.copy()
            R["nd_eb"] = ndr_sum / cnt
        out.append(R)
    CNT.extend(cnt_rows)
    return pd.concat(out) if out else pd.DataFrame()


CNT = []   # rev3: start accounting per case-k cell and threshold


def run(cases, c_stop):
    T = pd.concat([case_policies(c, c_stop) for c in cases], ignore_index=True)
    T = T.dropna(subset=["f0", "f1", "f2"])
    T["wt"] = 1.0 / T.groupby(["case", "k"]).case.transform("size")
    T = T.join(SITE, on="case")
    T["same_unit"] = (T.src_unit.astype(str) == T.tgt_unit.astype(str)).astype(int)
    return T


def summ(T, col, days):
    a = np.abs(T[col].values); w = T.wt.values
    return dict(loss=float(np.average(loss(T[col]), weights=w)), MAE=float(np.average(a, weights=w)), median=EN.wmedian(a, w),
                P90=EN.wquant(a, w, 0.9), exc5=float(np.average(a > 0.05, weights=w)), mean_days=float(np.average(T[days], weights=w)))


def paired(T, a, b, tag):
    d = pd.Series((loss(T[a]) - loss(T[b])).values * T.wt.values, index=T.index)
    cv = d.groupby(T.case).sum() / T.groupby("case").wt.sum()
    cs = T.groupby("case")[["src_site", "tgt_site"]].first().loc[cv.index]; vals = []
    for wb in EN.unit_bootstrap_weights(cs.src_site.values, cs.tgt_site.values, EN.stream(SEED, tag), NB):
        vals.append(np.sum(wb * cv.values) / max(wb.sum(), 1e-9))
    return float(cv.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


DEVC = sorted(dev_ids); EXTC = sorted(XC.case)
RES, PR, ALLT = [], [], {}
for nm, cases in (("dev", DEVC), ("ext", EXTC)):
    T = run(cases, C_STOP); ALLT[nm] = T
    for grp, t in [("cross-system", T[T.same_unit == 0]), ("same-system", T[T.same_unit == 1])]:
        for k, tk in [("all", t)] + list(t.groupby("k")):
            r0 = dict(set=nm, group=grp, k=k, starts=len(tk), share_extended=float(np.average(tk.extended, weights=tk.wt)))
            for pol, col, dcol in (("P0 fixed", "f0", "k"), ("P1 timing", "f1", "days1"), ("P2 matched length", "f2", "days2")):
                RES.append(dict(r0, policy=pol, **summ(tk, col, dcol)))
        for a, b in (("f1", "f0"), ("f1", "f2")):
            m, lo, hi = paired(t, a, b, (nm, grp, a, b)); PR.append(dict(set=nm, group=grp, diff=f"{a}-{b}", mean=m, lo=lo, hi=hi))
        # among the starts that the rule extends only
        te = t[t.extended]
        for a, b in (("f1", "f0"), ("f1", "f2")):
            m, lo, hi = paired(te, a, b, (nm, grp, a, b, "ext")); PR.append(dict(set=nm, group=grp + " (extended starts)", diff=f"{a}-{b}", mean=m, lo=lo, hi=hi))
RES = pd.DataFrame(RES); PR = pd.DataFrame(PR)
say(RES[RES.k == "all"].round(4).to_string()); say(RES[(RES.k != "all") & (RES.group == "cross-system")].round(4).to_string())
say(PR.round(4).to_string())

# revision 5.2: common evaluation year for all three policies, waiting time and capped windows
CM, CPR, WAIT = [], [], []
for nm, T in ALLT.items():
    for grp, t in [("cross-system", T[T.same_unit == 0]), ("same-system", T[T.same_unit == 1])]:
        t = t.dropna(subset=["f0c", "f1c", "f2c"]).copy()
        t["wt"] = 1.0 / t.groupby(["case", "k"]).case.transform("size")
        for pol, col, dcol in (("P0 fixed", "f0c", "k"), ("P1 timing", "f1c", "days1"), ("P2 matched length", "f2c", "days2")):
            CM.append(dict(set=nm, group=grp, starts=len(t), policy=pol, **summ(t, col, dcol)))
        for a, b in (("f1c", "f0c"), ("f1c", "f2c")):
            m, lo, hi = paired(t, a, b, (nm, grp, a, b, "common")); CPR.append(dict(set=nm, group=grp, diff=f"{a}-{b}", mean=m, lo=lo, hi=hi))
        te = t[t.extended]
        if len(te):
            m, lo, hi = paired(te, "f1c", "f2c", (nm, grp, "ext", "common")); CPR.append(dict(set=nm, group=grp + " (extended starts)", diff="f1c-f2c", mean=m, lo=lo, hi=hi))
    for k, t in T[T.same_unit == 0].groupby("k"):
        e = t[t.extended]
        WAIT.append(dict(set=nm, k=k, share_extended=float(np.average(t.extended, weights=t.wt)),
                         mean_extra_days_if_extended=float(np.average(e.days1 - e.k, weights=e.wt)) if len(e) else 0.0,
                         median_extra_days_if_extended=float(np.median(e.days1 - e.k)) if len(e) else 0.0,
                         share_capped_of_extended=float(np.average(e.capped, weights=e.wt)) if len(e) else 0.0))
CM = pd.DataFrame(CM); CPR = pd.DataFrame(CPR); WAIT = pd.DataFrame(WAIT)
say("common evaluation year\n", CM.round(4).to_string()); say(CPR.round(4).to_string()); say(WAIT.round(3).to_string())


def paired_d(T, d, tag):
    """Case-balanced mean of a per-start difference d (already a loss difference), site-cluster bootstrap."""
    dd = pd.Series(np.asarray(d) * T.wt.values, index=T.index)
    cv = dd.groupby(T.case).sum() / T.groupby("case").wt.sum()
    cs = T.groupby("case")[["src_site", "tgt_site"]].first().loc[cv.index]; vals = []
    for wb in EN.unit_bootstrap_weights(cs.src_site.values, cs.tgt_site.values, EN.stream(SEED, tag), NB):
        vals.append(np.sum(wb * cv.values) / max(wb.sum(), 1e-9))
    return float(cv.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# rev2 (a): equal-budget season-blind control (extensions permuted within the case-k cell), cross-system and same-system
EB = []
for nm, T in ALLT.items():
    for grp, t in [("cross-system", T[T.same_unit == 0]), ("same-system", T[T.same_unit == 1])]:
        t = t.dropna(subset=["loss_t_eb", "loss_r_eb"]).copy()
        t["wt"] = 1.0 / t.groupby(["case", "k"]).case.transform("size")
        m, lo, hi = paired_d(t, t.loss_t_eb - t.loss_r_eb, (nm, grp, "eb"))
        m2, lo2, hi2 = paired_d(t, t.loss_t_eb200 - t.loss_r_eb200, (nm, grp, "eb200"))
        EB.append(dict(set=nm, group=grp, starts=len(t), loss_timing=float(np.average(t.loss_t_eb, weights=t.wt)),
                       loss_equal_budget=float(np.average(t.loss_r_eb, weights=t.wt)), diff=m, lo=lo, hi=hi,
                       mean_valid_draws=float(np.average(t.eb_draws, weights=t.wt)),
                       diff_ND200=m2, lo_ND200=lo2, hi_ND200=hi2,
                       mean_valid_draws_ND200=float(np.average(t.eb_draws200, weights=t.wt)),
                       valid_cal_days_timing=float(np.average(t.nd1, weights=t.wt)),
                       valid_cal_days_equal_budget=float(np.average(t.nd_eb, weights=t.wt))))
EB = pd.DataFrame(EB); say("equal-budget control\n", EB.round(4).to_string())

# rev3 (5.3): nominal and actual (valid) calibration days per policy, and start accounting
CD = []
for nm, T in ALLT.items():
    for grp, t in [("cross-system", T[T.same_unit == 0]), ("same-system", T[T.same_unit == 1])]:
        for k, tk in [("all", t)] + list(t.groupby("k")):
            r = dict(set=nm, group=grp, k=k, starts=len(tk))
            for pol, dn, dv in (("fixed", "k", "nd0"), ("timing", "days1", "nd1"), ("matched", "days2", "nd2")):
                r[f"{pol} nominal"] = float(np.average(tk[dn], weights=tk.wt)); r[f"{pol} valid"] = float(np.average(tk[dv], weights=tk.wt))
            CD.append(r)
CD = pd.DataFrame(CD); say("calibration days\n", CD.round(2).to_string())
CNTD = pd.DataFrame(CNT); CNTD["set"] = np.where(CNTD.case.isin(dev_ids), "dev", "ext")
EXCL = CNTD.groupby(["c_stop", "set", "k"])[["candidates", "cal_invalid_k", "no_stop_in_record", "matched_cal_invalid", "eval_invalid", "kept"]].sum().reset_index()
say("start accounting\n", EXCL.to_string())

# rev2 (b): coverage of the common evaluation year (valid days >= 180 / 270 / 330), cross-system
COV = []
for nm, T in ALLT.items():
    for vmin in (180, 270, 330):
        t = T[(T.same_unit == 0) & (T.vfc >= vmin)].dropna(subset=["f0c", "f1c", "f2c"]).copy()
        if not len(t): continue
        t["wt"] = 1.0 / t.groupby(["case", "k"]).case.transform("size")
        row = dict(set=nm, min_valid_days=vmin, cases=t.case.nunique(), target_sites=t.tgt_site.nunique(), starts=len(t))
        for pol, col in (("fixed", "f0c"), ("timing", "f1c"), ("matched", "f2c")):
            row[f"loss {pol}"] = float(np.average(loss(t[col]), weights=t.wt))
        for a, b in (("f1c", "f0c"), ("f1c", "f2c")):
            m, lo, hi = paired(t, a, b, (nm, vmin, a, b, "cov"))
            row[f"{a}-{b}"], row[f"{a}-{b} lo"], row[f"{a}-{b} hi"] = m, lo, hi
        COV.append(row)
COV = pd.DataFrame(COV); say("coverage sensitivity\n", COV.round(4).to_string())

# sensitivity to the stopping threshold (cross-system, all k)
SEN, SENC = [], []
for cst in (-0.05, -0.10, -0.20, -0.30):
    for nm, cases in (("dev", DEVC), ("ext", EXTC)):
        T = run(cases, cst); t = T[T.same_unit == 0]
        for pol, col, dcol in (("P0 fixed", "f0", "k"), ("P1 timing", "f1", "days1"), ("P2 matched length", "f2", "days2")):
            SEN.append(dict(c_stop=cst, set=nm, policy=pol, **summ(t, col, dcol)))
        # rev2: the same thresholds scored on the common evaluation year, with paired differences
        tc = t.dropna(subset=["f0c", "f1c", "f2c"]).copy(); tc["wt"] = 1.0 / tc.groupby(["case", "k"]).case.transform("size")
        row = dict(c_stop=cst, set=nm, share_extended=float(np.average(tc.extended, weights=tc.wt)),
                   mean_days_timing=float(np.average(tc.days1, weights=tc.wt)))
        for pol, col in (("fixed", "f0c"), ("timing", "f1c"), ("matched", "f2c")):
            row[f"loss {pol}"] = float(np.average(loss(tc[col]), weights=tc.wt))
        for a, b in (("f1c", "f0c"), ("f1c", "f2c")):
            m, lo, hi = paired(tc, a, b, (nm, cst, a, b, "senc"))
            row[f"{a}-{b}"], row[f"{a}-{b} lo"], row[f"{a}-{b} hi"] = m, lo, hi
        SENC.append(row)
SEN = pd.DataFrame(SEN); say(SEN.round(4).to_string())
SENC = pd.DataFrame(SENC); say("threshold, common evaluation year\n", SENC.round(4).to_string())

# planning table: FR calibration error by window-centre month and k (fixed windows, cross-system), northern hemisphere sites
PL = []
for nm, T in ALLT.items():
    t = T[T.same_unit == 0].copy()
    first = {c: G[c].index.min() for c in t.case.unique()}
    t["month"] = [(first[c] + pd.Timedelta(days=int(s + k / 2))).month for c, s, k in zip(t.case, t.start, t.k)]
    for (k, mth), tt in t.groupby(["k", "month"]):
        a = np.abs(tt.f0.values)
        PL.append(dict(set=nm, k=k, month=mth, starts=len(tt), median=EN.wmedian(a, tt.wt.values), P90=EN.wquant(a, tt.wt.values, 0.9),
                       mean_cs=float(np.average(tt.cs0, weights=tt.wt))))
PL = pd.DataFrame(PL)
say(PL.pivot_table(index=["set", "month"], columns="k", values="median").round(4).to_string())

with pd.ExcelWriter(os.path.join(W, f"j05_timing{SFX}.xlsx")) as xw:
    RES.to_excel(xw, sheet_name="policies", index=False); PR.to_excel(xw, sheet_name="paired", index=False)
    SEN.to_excel(xw, sheet_name="threshold", index=False); PL.to_excel(xw, sheet_name="month_planning", index=False)
    CM.to_excel(xw, sheet_name="common_eval", index=False); CPR.to_excel(xw, sheet_name="common_eval_paired", index=False)
    WAIT.to_excel(xw, sheet_name="waiting", index=False); EB.to_excel(xw, sheet_name="equal_budget", index=False)
    COV.to_excel(xw, sheet_name="coverage", index=False); SENC.to_excel(xw, sheet_name="threshold_common", index=False)
    CD.to_excel(xw, sheet_name="calibration_days", index=False)
    CNTD = pd.DataFrame(CNT); CNTD["set"] = np.where(CNTD.case.isin(dev_ids), "dev", "ext")
    CNTD.groupby(["c_stop", "set", "k"])[["candidates", "cal_invalid_k", "no_stop_in_record", "matched_cal_invalid", "eval_invalid", "kept"]].sum().reset_index().to_excel(xw, sheet_name="start_accounting", index=False)
for nm, T in ALLT.items():
    T.to_parquet(os.path.join(W, f"j05_policies_{nm}{SFX}.parquet"))
open(os.path.join(W, f"j05_log{SFX}.txt"), "w", encoding="utf-8").write("\n".join(LOG))
