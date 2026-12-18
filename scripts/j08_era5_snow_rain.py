"""JPV step 8: download ERA5 snow and precipitation (Open-Meteo archive API, ERA5/ERA5-Land, CC BY 4.0) for the open
PVDAQ units only (public coordinates; no restricted site is ever queried), and build daily tables in local standard time:
snowfall (cm), precipitation and rain (mm), daily max snow depth (m), mean relative humidity (%).
"""
import os, sys, json, time, urllib.request
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.environ.get("ECGB_STUDY", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "study")), "scripts"))
os.environ["ECGB_OPEN_ONLY"] = "1"
import ecgb_core as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "work", "era5_snow_rain"); os.makedirs(OUT, exist_ok=True)
ME = json.load(open(os.path.join(C.DATA, "meta_ext.json")))
EXT = [2, 33, 36, 1229, 1230, 1231, 1277, 1419, 3]
UNITS = {str(u): C.META[str(u)] for u in C.PVDAQ_MAIN}
UNITS.update({str(u): ME[str(u)] for u in EXT})
VARS = "snowfall,precipitation,rain,snow_depth,relative_humidity_2m"

for u, m in UNITS.items():
    f = os.path.join(OUT, f"{u}.csv")
    if os.path.exists(f):
        continue
    h = pd.read_csv(C.hourly_path(int(u), ext=u in map(str, EXT)), index_col=0, parse_dates=True)
    d0 = (h.index.min() - pd.Timedelta(days=2)).date(); d1 = (h.index.max() + pd.Timedelta(days=2)).date()
    url = (f"https://archive-api.open-meteo.com/v1/archive?latitude={m['lat']:.4f}&longitude={m['lon']:.4f}"
           f"&start_date={d0}&end_date={d1}&hourly={VARS}&timezone=GMT")
    for attempt in range(4):
        try:
            js = json.loads(urllib.request.urlopen(url, timeout=120).read()); break
        except Exception as e:
            print(u, "retry", attempt, e); time.sleep(20 * (attempt + 1))
    else:
        raise SystemExit(f"download failed for unit {u}")
    H = pd.DataFrame(js["hourly"]); H["time"] = pd.to_datetime(H["time"])
    H["time"] = H["time"] + pd.Timedelta(hours=round(m["lon"] / 15.0))  # local standard time
    H["day"] = H.time.dt.normalize()
    Dd = H.groupby("day").agg(snowfall_cm=("snowfall", "sum"), precip_mm=("precipitation", "sum"), rain_mm=("rain", "sum"),
                              snow_depth_max_m=("snow_depth", "max"), rh_mean=("relative_humidity_2m", "mean"))
    Dd.to_csv(f); print(u, len(Dd), "days", d0, d1, flush=True); time.sleep(2)
print("done")
