"""rev3 check (evaluation 5.1/5.2): did removing future data from the stopping decision change the stopping days or
the results? Compares the rev2 run (work/j05_rev2_backup), the attribution run (rev3 split, rev2 valid-day cs:
*_csvalid) and the rev3 main run (rev3 split, all-calendar-day cs). Skips quietly if the rev2 backup is absent
(e.g. in the reproducibility package, where only the rev3 runs exist)."""
import os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); W = os.path.join(ROOT, "work")
B = os.path.join(W, "j05_rev2_backup")
if not os.path.isdir(B):
    print("no rev2 backup: comparison skipped"); raise SystemExit(0)
V = {"rev2": (B, ""), "rev3 split, valid-day cs": (W, "_csvalid"), "rev3 main": (W, "")}
K = ["case", "k", "start"]
rows, num = [], []
for nm in ("dev", "ext"):
    T = {v: pd.read_parquet(os.path.join(d, f"j05_policies_{nm}{s}.parquet")) for v, (d, s) in V.items()}
    base = T["rev2"]
    for v, t in T.items():
        m = base[K + ["days1", "f1", "f0"]].merge(t[K + ["days1", "f1", "f0"]], on=K, how="outer", suffixes=("_r2", ""), indicator=True)
        both = m[m._merge == "both"]
        rows.append(dict(set=nm, version=v, starts=len(t), only_rev2=int((m._merge == "left_only").sum()),
                         only_this=int((m._merge == "right_only").sum()), common=len(both),
                         same_stop_day=float((both.days1 == both.days1_r2).mean()) if len(both) else np.nan,
                         same_f1=float(np.isclose(both.f1, both.f1_r2).mean()) if len(both) else np.nan,
                         same_f0=float(np.isclose(both.f0, both.f0_r2).mean()) if len(both) else np.nan,
                         share_extended=float(t.extended.mean()), mean_days1=float(t.days1.mean())))
for v, (d, s) in V.items():
    x = pd.read_excel(os.path.join(d, f"j05_timing{s}.xlsx"), sheet_name=None)
    for sh in ("common_eval_paired", "equal_budget"):
        y = x[sh].copy(); y.insert(0, "version", v); y.insert(1, "sheet", sh); num.append(y)
R = pd.DataFrame(rows); N = pd.concat(num, ignore_index=True)
print(R.round(4).to_string()); print(N.round(4).to_string())
with pd.ExcelWriter(os.path.join(W, "j05c_rev3_compare.xlsx")) as xw:
    R.to_excel(xw, sheet_name="stopping_days", index=False); N.to_excel(xw, sheet_name="results", index=False)
