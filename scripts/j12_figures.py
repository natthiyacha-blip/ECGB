"""JPV step 12: figures (IEEE single-column width 3.5 in; grayscale-safe: grey levels + markers + hatching, no colour needed)
and the failure-by-transferred-bias table used in Section III-A. Outputs: ../figures/Fig*.png/.tif/.pdf, ../work/j12_theta_bins.csv
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "work"); FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "lines.linewidth": 1.2, "legend.frameon": False, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 600})
K1, K2 = "0.15", "0.6"          # dark / light grey
DEVX = {"dev": "Development set", "ext": "External hold-out"}


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, f"{name}.tif"), bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def wmed(a, w):
    o = np.argsort(a); cw = np.cumsum(w[o]); return float(a[o][np.searchsorted(cw, 0.5 * cw[-1])])


# ------------------------------------------------------------------ Fig. 1 failure vs transferred bias
D = pd.read_parquet(os.path.join(W, "j02_dev_primary.parquet")); X = pd.read_parquet(os.path.join(W, "j02_ext_primary.parquet"))
BINS = [0, 0.01, 0.02, 0.05, 0.10, 10]; LAB = ["<1", "1–2", "2–5", "5–10", ">10"]
rows = []
for nm, T in (("dev", D), ("ext", X)):
    th = np.abs(np.log1p(T.f_never)); eps = np.abs(np.log1p(T.f_always))
    agree = float(np.average((eps > th) == (np.abs(T.f_always) > np.abs(T.f_never)), weights=T.wt))
    b = pd.cut(th, BINS, labels=LAB, include_lowest=True)
    for lab in LAB:
        m = (b == lab).values
        rows.append(dict(set=nm, theta_bin=lab, windows=int(m.sum()), weight_share=float(T.wt[m].sum() / T.wt.sum()),
                         fail=float(np.average(T.F[m], weights=T.wt[m])), med_eps=wmed(eps.values[m], T.wt.values[m]),
                         identity_agreement=agree))
TB = pd.DataFrame(rows); TB.to_csv(os.path.join(W, "j12_theta_bins.csv"), index=False)
LV = []
for nm, T in (("dev", D), ("ext", X)):
    for lev, t in T.groupby("level"):
        LV.append(dict(set=nm, level=lev, med_abs_theta=wmed(np.abs(np.log1p(t.f_never.values)), t.wt.values),
                       med_eps=wmed(np.abs(np.log1p(t.f_always.values)), t.wt.values), fail=float(np.average(t.F, weights=t.wt))))
pd.DataFrame(LV).to_csv(os.path.join(W, "j12_levels.csv"), index=False)

fig, ax = plt.subplots(2, 1, figsize=(3.5, 3.3), sharex=True)
x = np.arange(len(LAB)); wd = 0.38
for j, (nm, col, hat) in enumerate((("dev", K1, ""), ("ext", "white", "////"))):
    t = TB[TB.set == nm]
    ax[0].bar(x + (j - 0.5) * wd, 100 * t.fail, wd, color=col, edgecolor="black", hatch=hat, linewidth=0.5, label=DEVX[nm])
    ax[1].plot(x, 100 * t.med_eps, marker="o" if nm == "dev" else "s", color="black", ls="-" if nm == "dev" else "--",
               mfc=K1 if nm == "dev" else "white", ms=4, label=DEVX[nm])
ax[0].set_ylabel("FR failures (%)"); ax[0].set_ylim(0, 100); ax[0].legend(loc="upper right")
ax[0].text(-0.17, 1.0, "(a)", transform=ax[0].transAxes, fontweight="bold")
ax[1].set_ylabel(r"Median $|\varepsilon|$ (%)"); ax[1].set_ylim(0, 6)
ax[1].set_xticks(x); ax[1].set_xticklabels(LAB); ax[1].set_xlabel(r"Transferred bias $|\theta|$ in the evaluation year (%)")
ax[1].text(-0.17, 1.0, "(b)", transform=ax[1].transAxes, fontweight="bold")
fig.tight_layout(); save(fig, "Fig1")

# ------------------------------------------------------------------ Fig. 2 representativeness vs quantity
ST = pd.read_excel(os.path.join(W, "j02_n1_n2.xlsx"), sheet_name="N2_strata")
fig, ax = plt.subplots(1, 2, figsize=(3.5, 2.3), sharey=False)
sty = {"near": ("o", "-", K1), "mid": ("^", ":", K2), "far": ("s", "--", "white")}
for a, nm in zip(ax, ("dev", "ext")):
    for t3, (mk, ls, mf) in sty.items():
        t = ST[(ST.set == nm) & (ST.cs_tercile == t3)].sort_values("k")
        a.plot(t.k, 100 * t.med_err_fr, marker=mk, ls=ls, color="black", mfc=mf, ms=4, label=t3)
    a.set_xscale("log"); a.set_xticks([3, 7, 14, 30, 60]); a.set_xticklabels(["3", "7", "14", "30", "60"])
    a.minorticks_off(); a.set_xlabel("Window length k (days)"); a.set_title(DEVX[nm], fontsize=8)
    a.set_ylim(0, 7 if nm == "ext" else 4)
ax[0].set_ylabel(r"Median $|\varepsilon|$ (%)")
ax[1].legend(title="Seasonal position", loc="lower right", fontsize=7, title_fontsize=7)
fig.tight_layout(); save(fig, "Fig2")

# ------------------------------------------------------------------ Fig. 3 timescale shift of the unexplained error
SH = pd.read_excel(os.path.join(W, "j06_unexplained.xlsx"), sheet_name="shares")
SH = SH[SH.k != "all"].copy(); SH["k"] = SH.k.astype(int)
comp = [("snow", "Snow-like days", "0.1", ""), ("low", "Other low days", "0.45", ""), ("high", "High days", "white", "...."),
        ("slow", "Slow (multi-week)", "0.8", ""), ("fast", "Fast (day-to-day)", "white", "////")]
fig, ax = plt.subplots(1, 2, figsize=(3.5, 3.0), sharey=True)
for a, nm in zip(ax, ("dev", "ext")):
    t = SH[SH.set == nm].sort_values("k"); bottom = np.zeros(len(t)); xs = np.arange(len(t))
    for c, lab, col, hat in comp:
        v = np.clip(100 * t[c].values, 0, None)
        a.bar(xs, v, 0.7, bottom=bottom, color=col, edgecolor="black", hatch=hat, linewidth=0.4, label=lab); bottom += v
    a.set_xticks(xs); a.set_xticklabels(t.k.values); a.set_xlabel("Window length k (days)"); a.set_title(DEVX[nm], fontsize=8)
ax[0].set_ylabel("Share of unexplained mean square (%)"); ax[0].set_ylim(0, 105)
h, l = ax[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.17, 1, 1))
fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.5, columnspacing=0.8, handlelength=1.4, bbox_to_anchor=(0.5, 0.0))
save(fig, "Fig3")

# ------------------------------------------------------------------ Fig. 4 calibration timing
PL = pd.read_excel(os.path.join(W, "j05_timing.xlsx"), sheet_name="month_planning")
PO = pd.read_excel(os.path.join(W, "j05_timing.xlsx"), sheet_name="common_eval")  # all policies scored on the same evaluation year
fig, ax = plt.subplots(2, 1, figsize=(3.5, 3.3))
for nm, mk, ls, mf in (("dev", "o", "-", K1), ("ext", "s", "--", "white")):
    t = PL[(PL.set == nm) & (PL.k == 14)].sort_values("month")
    ax[0].plot(t.month, 100 * t["median"], marker=mk, ls=ls, color="black", mfc=mf, ms=4, label=DEVX[nm])
ax[0].set_xticks(range(1, 13)); ax[0].set_xticklabels(list("JFMAMJJASOND")); ax[0].set_xlabel("Month of the window centre (k = 14 days)")
ax[0].set_ylabel(r"Median $|e_{\mathrm{FR}}|$ (%)"); ax[0].set_ylim(0, 10); ax[0].legend(loc="upper center", ncol=2, fontsize=7, columnspacing=1.0)
ax[0].text(-0.17, 1.0, "(a)", transform=ax[0].transAxes, fontweight="bold")
pol = [("P0 fixed", "Fixed k", K2, ""), ("P1 timing", "Timing rule", K1, ""), ("P2 matched length", "Same days, any season", "white", "////")]
for j, (p, lab, col, hat) in enumerate(pol):
    vals = [PO[(PO.set == nm) & (PO.group == "cross-system") & (PO.policy == p)].loss.iloc[0] for nm in ("dev", "ext")]
    ax[1].bar(np.arange(2) + (j - 1) * 0.26, 100 * np.array(vals), 0.26, color=col, edgecolor="black", hatch=hat, linewidth=0.5, label=lab)
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels([DEVX["dev"], DEVX["ext"]]); ax[1].set_ylabel("Loss L (%)")
ax[1].legend(loc="upper left", fontsize=7); ax[1].set_ylim(0, 10)
ax[1].text(-0.17, 1.0, "(b)", transform=ax[1].transAxes, fontweight="bold")
fig.tight_layout(); save(fig, "Fig4")
print(TB.round(4).to_string()); print(pd.DataFrame(LV).round(4).to_string())
