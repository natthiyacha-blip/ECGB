# Data licences

All data in this package are derived from open sources. No restricted data are included.

| Location | Content | Source | Licence / terms |
|---|---|---|---|
| `study/data/pvdaq_hourly/` | hourly tables of the ten development PVDAQ systems (and further open PVDAQ units of the original study): plane-of-array irradiance, clear-sky POA, module and ambient temperature, wind, DC/AC power, QC flags | NREL Photovoltaic Data Acquisition (PVDAQ) public datasets on the Open Energy Data Initiative (OEDI), DOI 10.25984/1846021 | CC BY 4.0 |
| `study/data/pvdaq_ext/` | same format, the nine external hold-out PVDAQ systems | NREL PVDAQ (OEDI) | CC BY 4.0 |
| `study/data/meta_open_units.json`, `study/data/meta_ext.json` | unit metadata (public coordinates, orientation, nameplate, channels) | derived from PVDAQ metadata | CC BY 4.0 |
| `study/data/era5/` | hourly ERA5 2-m temperature and 10-m wind at each open unit | ERA5 reanalysis (Copernicus Climate Change Service), retrieved through the Open-Meteo historical weather API | Open-Meteo data: CC BY 4.0. Contains modified Copernicus Climate Change Service information; neither the European Commission nor ECMWF is responsible for any use of this information |
| `work/era5_snow_rain/` | daily ERA5 snowfall, snow depth, precipitation, rain and relative humidity (cache of `scripts/j08_era5_snow_rain.py`) | as above | as above |
| `study/work/cases.csv`, `study/work/daily_case_tables.csv.gz`, `study/work/r2_windows_core.parquet` | transfer cases and daily measured/predicted energy of the 106 open development cases, and their calibration windows, produced by the ECGB study pipeline from the PVDAQ and ERA5 data above | derived | CC BY 4.0 (as the source data) |
| `results/`, `figures/` | aggregate results and figures of the article | this work | CC BY 4.0 |

The code (`scripts/`, `study/scripts/`, `run_all.py`) is under the MIT licence in `LICENSE`.

Not included: data of the Chiang Rai hospital systems used in the earlier study (restricted, never used in the JPV
article), ERA5 files at those sites, and IEA PVPS Task 13 laboratory data (no redistribution licence; not used in the
JPV article).
