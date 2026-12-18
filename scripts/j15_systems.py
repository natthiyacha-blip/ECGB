"""JPV step 15: table of the 19 open PVDAQ systems (development and external) for the Supplementary Material.
Public PVDAQ metadata only; record span from the hourly unit-day table of j01."""
import os, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDY = os.environ.get("ECGB_STUDY", os.path.join(os.path.dirname(ROOT), "study"))
os.environ["ECGB_OPEN_ONLY"] = "1"
sys.path.insert(0, os.path.join(STUDY, "scripts"))
import ecgb_core as C

W = os.path.join(ROOT, "work")
D = pd.read_parquet(os.path.join(W, "j02_dev_primary.parquet")); X = pd.read_parquet(os.path.join(W, "j02_ext_primary.parquet"))
UD = pd.read_parquet(os.path.join(W, "j01_unit_days.parquet"))
site = {**dict(zip(D.src_unit.astype(str), D.src_site)), **dict(zip(D.tgt_unit.astype(str), D.tgt_site)),
        **dict(zip(X.tgt_unit.astype(str), X.tgt_site))}
dev = sorted(set(D.src_unit.astype(str)) | set(D.tgt_unit.astype(str)), key=int)
ext = sorted(set(X.tgt_unit.astype(str)) - set(dev), key=int)
rows = []
for nm, units, meta in (("development", dev, C.META), ("external", ext, C.META_EXT)):
    for u in units:
        m = meta[u]; days = UD.loc[u].index if u in UD.index.get_level_values(0) else pd.DatetimeIndex([])
        rows.append(dict(set=nm, system=u, site=site.get(u, "").replace("site_", ""), lat=m["lat"], lon=m["lon"], tilt=m["tilt"],
                         azimuth=m["azimuth"], kw=m["kw"], power="AC" if "ac" in str(m.get("power", "")).lower() else "DC", module=m.get("module_type", ""), climate=m.get("climate", ""),
                         first_day=str(days.min().date()) if len(days) else "", last_day=str(days.max().date()) if len(days) else ""))
T = pd.DataFrame(rows); print(T.to_string()); T.to_csv(os.path.join(W, "j15_systems.csv"), index=False)
