"""JPV step 3: Novelty 3, an evidence-based choice between no recalibration (NR), full recalibration (FR) and
empirical-Bayes shrinkage (SH) from calibration-time variables only.

Window-level loss (prespecified): l = |e| + LAM * 1(|e| > EPS), EPS = 0.05, LAM = 0.05, with e the forward-year
relative energy error. Two rules are learned on the development set:
  R-EL  expected-loss rule: one gradient-boosted regressor per action predicts l; the action with the smallest
        predicted loss is chosen;
  R-LG  two-variable-family logistic rule: FR when the predicted failure probability P(|e_FR| > |e_NR|) < 0.5,
        otherwise SH.
Both are evaluated leave-one-site-out on the development set and, frozen, on the external hold-out. Baselines:
always NR, always FR, always SH, the shrink-with-conflict-check estimator (shrink_cc) and the oracle per window.
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.environ.get("ECGB_STUDY", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "study")), "scripts"))
import ecgb_engine as EN

W = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "work")
SEED, NB = 20261217, 1000
EPS, LAM = 0.05, 0.05
ACT = {"NR": "never", "FR": "always", "SH": "shrink"}
FEAT = ["l_nd", "same_unit", "l_abs_lc", "l_cv_r", "cv_g", "sd_ta", "cov_g", "abs_cs", "cs_pos", "z_conf", "w"]
LG = ["l_nd", "same_unit", "l_abs_lc", "su_x_abs_lc", "l_cv_r", "abs_cs"]
D = pd.read_parquet(os.path.join(W, "j02_dev_primary.parquet"))
X = pd.read_parquet(os.path.join(W, "j02_ext_primary.parquet"))
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def loss(e):
    a = np.abs(e); return a + LAM * (a > EPS)   # reads the current EPS, LAM (changed in the sensitivity loop)


for T in (D, X):
    T["su_x_abs_lc"] = T.same_unit * T.l_abs_lc


def fit_el(T):
    return {a: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100,
                                             l2_regularization=1.0, random_state=0).fit(T[FEAT], loss(T[f"f_{s}"]), sample_weight=T.wt)
            for a, s in ACT.items()}


def fit_lg(T):
    mu, sd = T[LG].mean(), T[LG].std()
    m = LogisticRegression(penalty=None, max_iter=2000).fit(((T[LG] - mu) / sd).values, T.F, sample_weight=T.wt)
    return m, mu, sd


def apply(T, el, lg):
    P = np.column_stack([el[a].predict(T[FEAT]) for a in ACT])
    ch_el = np.array(list(ACT))[P.argmin(1)]
    m, mu, sd = lg; p = m.predict_proba(((T[LG] - mu) / sd).values)[:, 1]
    ch_lg = np.where(p < 0.5, "FR", "SH")
    return ch_el, ch_lg, p


def choose(T, loso=True):
    ch_el = pd.Series("", index=T.index, dtype=object); ch_lg = ch_el.copy(); pf = pd.Series(np.nan, index=T.index)
    if loso:
        for s in sorted(set(T.tgt_site)):
            te = T.tgt_site == s; tr = (T.tgt_site != s) & (T.src_site != s)
            a, b, p = apply(T[te], fit_el(T[tr]), fit_lg(T[tr])); ch_el[te], ch_lg[te], pf[te] = a, b, p
    return ch_el, ch_lg, pf


D["ch_el"], D["ch_lg"], D["p_fail"] = choose(D)
EL_ALL, LG_ALL = fit_el(D), fit_lg(D)
X["ch_el"], X["ch_lg"], X["p_fail"] = apply(X, EL_ALL, LG_ALL)


def err_of(T, ch):
    e = np.full(len(T), np.nan)
    for a, s in ACT.items():
        m = (ch == a); e[m] = T[f"f_{s}"].values[m]
    return e


RULES = ["always NR", "always FR", "always SH", "shrink_cc", "context", "R-LG", "R-EL", "oracle"]


def rule_errors(T):
    L = {s: T[f"f_{s}"].values for s in ("never", "always", "shrink", "shrink_cc")}
    E = {"always NR": L["never"], "always FR": L["always"], "always SH": L["shrink"], "shrink_cc": L["shrink_cc"],
         "R-LG": err_of(T, T.ch_lg.values), "R-EL": err_of(T, T.ch_el.values),
         # context rule (no fitting): SH when the model was fitted on the same system, FR for a cross-system transfer
         "context": np.where(T.same_unit.values == 1, L["shrink"], L["always"])}
    lo = np.column_stack([loss(L[s]) for s in ("never", "always", "shrink")])
    E["oracle"] = np.column_stack([L["never"], L["always"], L["shrink"]])[np.arange(len(T)), lo.argmin(1)]
    return E


def metrics(e, wt):
    a = np.abs(e)
    return dict(MAE=float(np.average(a, weights=wt)), median=EN.wmedian(a, wt), P90=EN.wquant(a, wt, 0.9),
                exc5=float(np.average(a > 0.05, weights=wt)), exc10=float(np.average(a > 0.10, weights=wt)),
                loss=float(np.average(loss(e), weights=wt)))


rows = []
for nm, T in (("dev LOSO", D), ("external", X)):
    E = rule_errors(T)
    groups = [("all", np.ones(len(T), bool))] + [(lev, (T.level == lev).values) for lev in sorted(T.level.unique())] + \
             [(f"k={k}", (T.k == k).values) for k in sorted(T.k.unique())]
    for g, msk in groups:
        wt = T.wt.values[msk]
        for r in RULES:
            rows.append(dict(set=nm, group=g, rule=r, **metrics(E[r][msk], wt)))
RES = pd.DataFrame(rows)
say(RES[RES.group.isin(["all", "L2", "L3", "L4", "L2x", "L4x"])].round(4).to_string())

# choice shares
for nm, T in (("dev", D), ("ext", X)):
    for col in ("ch_el", "ch_lg"):
        say(nm, col, T.groupby("level").apply(lambda t: t.groupby(col).wt.sum() / t.wt.sum(), include_groups=False).round(3).to_dict())


# paired difference in loss vs the best fixed rule (site-cluster bootstrap over cases)
def paired(T, ra, rb, tag):
    E = rule_errors(T); d = loss(E[ra]) - loss(E[rb])
    cs = T.groupby("case")[["src_site", "tgt_site"]].first()
    caseval = pd.Series(d * T.wt.values, index=T.index).groupby(T.case).sum() / T.groupby("case").wt.sum()
    cs = cs.loc[caseval.index]; vals = []
    for wb in EN.unit_bootstrap_weights(cs.src_site.values, cs.tgt_site.values, EN.stream(SEED, tag), NB):
        vals.append(np.sum(wb * caseval.values) / max(wb.sum(), 1e-9))
    return float(caseval.mean()), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


PR = []
for nm, T in (("dev LOSO", D), ("external", X)):
    for ra in ("R-EL", "R-LG", "context"):
        for rb in ("always NR", "always FR", "always SH", "shrink_cc") + (("context",) if ra != "context" else ()):
            m, lo, hi = paired(T, ra, rb, (nm, ra, rb)); PR.append(dict(set=nm, rule=ra, vs=rb, mean_loss_diff=m, lo=lo, hi=hi))
PR = pd.DataFrame(PR); say(PR.round(4).to_string())

# sensitivity of the conclusion to the loss weights (rules re-learned with each weight pair)
SEN = []
for eps, lam in ((0.03, 0.05), (0.10, 0.05), (0.05, 0.0), (0.05, 0.02), (0.05, 0.10)):
    EPS, LAM = eps, lam
    D["ch_el"], D["ch_lg"], _ = choose(D); el = fit_el(D); X["ch_el"], _, _ = apply(X, el, LG_ALL)
    for nm, T in (("dev LOSO", D), ("external", X)):
        E = rule_errors(T)
        for r in ("always NR", "always FR", "always SH", "shrink_cc", "context", "R-EL"):
            SEN.append(dict(eps=eps, lam=lam, set=nm, rule=r, loss=float(np.average(loss(E[r]), weights=T.wt)),
                            MAE=float(np.average(np.abs(E[r]), weights=T.wt))))
SEN = pd.DataFrame(SEN); say(SEN.pivot_table(index=["set", "eps", "lam"], columns="rule", values="loss").round(4).to_string())

with pd.ExcelWriter(os.path.join(W, "j03_n3.xlsx")) as xw:
    RES.to_excel(xw, sheet_name="rules", index=False); PR.to_excel(xw, sheet_name="paired", index=False)
    SEN.to_excel(xw, sheet_name="weights", index=False)
open(os.path.join(W, "j03_log.txt"), "w", encoding="utf-8").write("\n".join(LOG))
