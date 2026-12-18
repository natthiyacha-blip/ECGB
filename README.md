# Reproducibility package: calibration error floors, timescale-dependent residuals and calibration timing in transferred PV performance models

This folder reruns every result, table and figure of the IEEE Journal of Photovoltaics article and its
Supplementary Material. The results are reproducible from the supplied processed open-data inputs: the ECGB study
engine, the PVDAQ hourly tables, ERA5 data and the processed case tables of the ECGB pipeline (daily measured and
predicted energy of each transfer case and its calibration windows) are included, so no restricted data and no
download are needed. Rebuilding those processed case tables from raw PVDAQ files is outside this package.

Version: v1.0-jpv-submission (2026-12-18), the state used for the submitted manuscript.

## Quick start

```
python -m venv .venv
.venv\Scripts\activate            (Linux/macOS: source .venv/bin/activate)
python -m pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs the 14 analysis steps in order (open-only mode is forced), writes the outputs to `work/` and the
figures to `figures/`, and then compares every reference table in `results/` with the new output cell by cell
(relative tolerance 1e-9) and checks that each of the four figures was rewritten by the run (figures are not compared
pixel by pixel). The final line is `ALL REFERENCE TABLES REPRODUCED WITHIN TOLERANCE; ALL FOUR FIGURES REGENERATED`.
Tested in a new virtual environment installed from `requirements.txt` on a Windows 11 laptop (Python 3.13.7): all
reference numerical tables were reproduced within the specified tolerance and all four figures were regenerated, in
about 10 minutes. No internet access is needed: step j08 downloads ERA5 snow and rain tables only for
units whose cached file in `work/era5_snow_rain/` is missing.

## Layout

| Folder / file | Content |
|---|---|
| `scripts/` | analysis steps j01–j16 of the article (j05c compares with an earlier internal run and is skipped here) |
| `study/scripts/` | ECGB study engine: `ecgb_core.py` (data loading, Faiman thermal + PVWatts-type electrical model, daily tables) and `ecgb_engine.py` (window evaluation, weights, site-cluster bootstrap) |
| `study/data/` | open processed inputs: PVDAQ hourly tables (development and external systems), unit metadata, ERA5 temperature and wind |
| `study/work/` | open development transfer cases (106), their daily measured and predicted energy and calibration windows, from the ECGB study pipeline |
| `work/era5_snow_rain/` | cached daily ERA5 snow and rain tables (Open-Meteo) |
| `results/` | reference outputs used in the article; `results/rev3_checks/` documents the revision check of the timing rule |
| `figures/` | Figs. 1–4 |
| `ENGINE_VERSION.txt` | SHA-256 of the bundled engine files |
| `SHA256SUMS.txt` | checksums of every file in the package as distributed |
| `DATA_LICENSES.md`, `LICENSE` | data licences; MIT licence for the code |

## Steps and where their results appear

| Step | Content | Article / Supplementary Material |
|---|---|---|
| j01 | features of every calibration window, external cases, clear-sky insolation | input of all later steps |
| j02 | failure condition, error floor, seasonal representativeness | Sections III-A–B, Figs. 1–2, Supp. Tables V–VIII |
| j03 | decision rules: context rule, learned rules (leave-one-site-out), loss weights | Table II, Section III-D, Supp. Table XVI |
| j04 | Shapley shares of the identified drivers | Section III-B, Supp. Table X |
| j06 | composition of the unexplained error by window length | Section III-C, Fig. 3 |
| j07 | window screening (supporting analysis) | — |
| j08 | ERA5 snow and rain tables | input of j09, j10 |
| j09 | snow and residual screens, robust estimators | Section III-D, Supp. Tables XVII–XVIII |
| j10 | sensitivity of the decomposition, per-site shares, ERA5 checks | Section III-C, Supp. Tables XII–XIV |
| j05 | timing rule, matched and equal-budget controls, start accounting, threshold and coverage checks | Section III-D, Fig. 4, Supp. Tables XIX–XXIV, XXVI |
| j14 | decomposition exactness, absolute contributions, leakage, external set without shared-site systems | Supp. Tables IV, IX, XI, XV |
| j15 | system table | Supp. Table III |
| j16 | forward-only and coverage sensitivity | Section III-E, Supp. Table XXV |
| j12 | figures | Figs. 1–4 |

## Timing rule: information used at each step

`scripts/j05_timing.py` separates `calibration_stats()` (data up to the end of the calibration window: valid days,
window energy ratio) from `evaluation_stats()` (the 365 days after a window). Stopping days of every policy are chosen
with calibration statistics only; evaluation statistics are computed afterwards, and starts without a valid evaluation
year for any policy are dropped for all policies jointly. The clear-sky seasonal position `cs` of the timing rule is
averaged over all calendar days of the window, so it depends only on the array geometry and the calendar; the
availability requirement (at least 60 % valid days) uses data up to the window end. Setting `ECGB_CS_MODE=valid`
reruns the rule with `cs` averaged over valid days only (attribution check, output `*_csvalid`).

## Not included

Restricted data of the Chiang Rai hospital systems (not used in this article), ERA5 files at those sites, and IEA
PVPS Task 13 laboratory data (not used in this article; no redistribution licence).

## Citation

Please cite the article (details to be added on publication) and the PVDAQ and ERA5 sources listed in
`DATA_LICENSES.md`.
