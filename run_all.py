"""Rerun the complete JPV analysis from the open data in this folder and compare the outputs with results/.

Usage:  python run_all.py            (full run, then comparison)
        python run_all.py --compare  (comparison only, after an earlier run)
Outputs are written to work/ and figures/. Open-only mode is forced; no restricted data exist in this package.
"""
import os, subprocess, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = dict(os.environ, ECGB_OPEN_ONLY="1", ECGB_STUDY=os.path.join(HERE, "study"), ECGB_CS_MODE="all")
STEPS = ["j01_features.py", "j02_n1_n2.py", "j03_n3.py", "j04_attribution.py", "j05_timing.py", "j06_unexplained.py",
         "j07_screening.py", "j08_era5_snow_rain.py", "j09_policies.py", "j10_decomposition_checks.py",
         "j14_revision_checks.py", "j15_systems.py", "j16_forward_coverage.py", "j12_figures.py"]


def run():
    os.makedirs(os.path.join(HERE, "work"), exist_ok=True)
    open(STAMP, "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    for s in STEPS:
        t0 = time.time(); print(f"--- {s}", flush=True)
        with open(os.path.join(HERE, "work", s.replace(".py", "_stdout.txt")), "w", encoding="utf-8") as fh:
            r = subprocess.run([sys.executable, os.path.join(HERE, "scripts", s)], cwd=os.path.join(HERE, "scripts"), env=ENV,
                               stdout=fh, stderr=subprocess.STDOUT)
        print(f"    exit {r.returncode}, {time.time() - t0:.0f} s", flush=True)
        if r.returncode:
            raise SystemExit(f"{s} failed; see work/{s.replace('.py', '_stdout.txt')}")


def same(a, b):
    if a.shape != b.shape or list(a.columns) != list(b.columns): return False, f"shape/columns {a.shape} vs {b.shape}"
    worst = 0.0
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            x, y = x.to_numpy(float), y.to_numpy(float)
            if not np.array_equal(np.isnan(x), np.isnan(y)): return False, f"NaN pattern in {c}"
            m = ~np.isnan(x)
            if m.any():
                d = np.abs(x[m] - y[m]) / np.maximum(1.0, np.abs(y[m])); worst = max(worst, float(d.max()))
        elif not (x.astype(str).values == y.astype(str).values).all():
            return False, f"values in {c}"
    return worst <= 1e-9, f"max relative difference {worst:.1e}"


FIGS = ["Fig1.png", "Fig2.png", "Fig3.png", "Fig4.png"]
STAMP = os.path.join(HERE, "work", "run_started.txt")


def compare():
    ok_all = True; R = os.path.join(HERE, "results")
    for f in sorted(os.listdir(R)):
        p = os.path.join(R, f)
        if os.path.isdir(p): continue
        q = os.path.join(HERE, "work", f)
        if not os.path.exists(q): print(f"MISSING  {f}"); ok_all = False; continue
        if f.endswith(".xlsx"):
            A, B = pd.read_excel(q, sheet_name=None), pd.read_excel(p, sheet_name=None)
            if set(A) != set(B): print(f"DIFF     {f}: sheets differ"); ok_all = False; continue
            res = {sh: same(A[sh], B[sh]) for sh in B}
        else:
            res = {"": same(pd.read_csv(q), pd.read_csv(p))}
        bad = {k: v[1] for k, v in res.items() if not v[0]}
        ok_all &= not bad
        print(("OK       " if not bad else "DIFF     ") + f + ("" if not bad else f"  {bad}"))
    # figures are not compared pixel by pixel; the check is that each one was rewritten by this run
    t0 = os.path.getmtime(STAMP) if os.path.exists(STAMP) else None
    for f in FIGS:
        q = os.path.join(HERE, "figures", f)
        new = os.path.exists(q) and t0 is not None and os.path.getmtime(q) >= t0
        ok_all &= new
        print(("REGEN    " if new else "NOT NEW  ") + f"figures/{f}")
    print("ALL REFERENCE TABLES REPRODUCED WITHIN TOLERANCE; ALL FOUR FIGURES REGENERATED" if ok_all else "SOME OUTPUTS DIFFER")
    return ok_all


if __name__ == "__main__":
    if "--compare" not in sys.argv:
        run()
    sys.exit(0 if compare() else 1)
