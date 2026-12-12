# Open-data in-season wheat yield forecasting for northern Kazakhstan

Code and processed data for the conference paper

> A. I. Yeleussinov and Jin Haochen, *An Open-Data Machine Learning System for In-Season Wheat Yield Forecasting in Northern Kazakhstan*.

The system builds oblast-level predictors from ERA5-Land, MODIS and SMAP in Google Earth Engine, and issues detrended spring wheat yield forecasts at the end of each month from April to August for Akmola, Kostanay and North Kazakhstan. The forecasts come from the mean of ridge regression, random forest and gradient boosting, and are evaluated by leaving out one year at a time (2001–2025). The repository also contains the snow ablation, the 1995–2025 ERA5-only analysis, the SMAP check and the comparison with USDA World Agricultural Production forecasts.

## Contents

| Path | What it is |
|---|---|
| `gee/kz_wheat_features_v2.js` | Google Earth Engine script that computes the oblast × year predictor tables |
| `data/kz_wheat_yield_oblast.csv` | Official oblast wheat yields, t/ha, 1990–2025 (`oblast, year, yield_t_ha, flag`) |
| `data/kz_wheat_yield_district.csv` | District wheat yields, t/ha (53 districts; not used in the paper) |
| `data/build_yield_table.py` | Rebuilds both yield tables from the original statistical tables in `data/raw/` |
| `data/gee_export/kz_oblast_features_v2_2001_2025.csv` | Main predictor table: 3 oblasts × 2001–2025, 42 predictors |
| `data/gee_export/kz_oblast_features_v2_era5only_1990_2025.csv` | ERA5-Land-only predictors, 1990–2025 (long-record analysis) |
| `data/gee_export/kz_oblast_smap_2015_2025.csv` | SMAP Level-4 April and May soil moisture, 2015–2025 |
| `data/gee_export/kz_oblast_crop_area_copernicus.csv` | Cropland area per oblast (weights for the three-oblast aggregate) |
| `data/usda_kz_wheat_forecasts.csv` | Kazakhstan wheat area, yield and production parsed from 104 USDA WAP circulars (April–August, 2002–2025) |
| `data/build_usda_forecasts.py` | Parser for the WAP PDFs (the PDFs themselves are not included, see below) |
| `model/kz_snow_model.py` | Forecasting models, leave-one-year-out evaluation, bootstrap intervals, ablations |
| `model/usda_benchmark.py` | Comparison with USDA forecasts, with paired year-bootstrap intervals |
| `model/smap_check.py` | Snow vs. ERA5-Land and SMAP soil moisture correlations |
| `figures/make_figures.py` | Paper figures (reads `results/`, does not refit models) |
| `results/` | All result tables used in the paper |

Code comments are partly in Chinese.

## Reproducing the results

Python 3.10+:

```bash
pip install -r requirements.txt

# 1. main analysis, 2001–2025 (about 12 minutes on one CPU core)
python model/kz_snow_model.py --features data/gee_export/kz_oblast_features_v2_2001_2025.csv \
    --yields data/kz_wheat_yield_oblast.csv --out results

# 2. ERA5-only long record, 1995–2025
python model/kz_snow_model.py --features data/gee_export/kz_oblast_features_v2_era5only_1990_2025.csv \
    --yields data/kz_wheat_yield_oblast.csv --out results/long_record_1995 \
    --era5-only --start-year 1995 --cutoffs Apr,May,Jun,Jul --no-extras

# 3. USDA comparison and SMAP check
python model/usda_benchmark.py
python model/smap_check.py

# 4. figures
python figures/make_figures.py
```

Key outputs: `results/skill_loyo.csv` (skill by issue date, feature set and model; `Mean` is the primary three-model mean), `results/gain_loyo.csv` (paired gains, e.g. adding snow), `results/usda_benchmark.csv`, `results/smap_check.csv`, `results/long_record_1995/`.

To recompute the predictors, paste `gee/kz_wheat_features_v2.js` into the [Earth Engine Code Editor](https://code.earthengine.google.com), run it and start the export tasks. Set `ERA5_ONLY = true` and `START_YEAR = 1990` for the long-record table.

## Methods in brief

- **Issue dates:** end of April (pre-season), May, June, July and August. Each forecast uses only data up to the end of that month.
- **NDVI:** MOD13Q1 16-day composites are assigned to the month in which they end, so no composite extends past the issue date. SummaryQA > 1 (snow, cloud) is masked.
- **Snowmelt day:** the first day after 1 February that starts 7 consecutive days with SWE below 5 mm.
- **Target:** the yield anomaly from a per-oblast linear trend, fitted on training years only.
- **Models:** ridge regression (penalty chosen by inner cross-validation that also leaves out whole years), random forest, and gradient boosting, all with fixed settings. The primary forecast is their mean, fixed in advance.
- **Skill:** MSESS = 1 − MSE(model) / MSE(trend-only forecast), with 95% year-bootstrap intervals (2000 draws). Feature sets are compared with a paired bootstrap.

## Data sources and notes

- **Yields:** Bureau of National Statistics of the Republic of Kazakhstan, regional dynamic tables (https://stat.gov.kz). The original tables are in `data/raw/`; values were converted from centners per hectare to t/ha.
- **Predictors:**
  - ERA5-Land daily aggregates (Copernicus Climate Change Service)
  - MODIS MOD13Q1 and MOD10A2 v061 (NASA LP DAAC / NSIDC)
  - SMAP L4 SPL4SMGP v008 (NASA NSIDC)
  - Copernicus Global Land Cover 100 m (2019)
  - FAO GAUL 2015 boundaries

  All were accessed through Google Earth Engine.
- **USDA World Agricultural Production circulars:** https://esmis.nal.usda.gov/publication/world-agricultural-production. The 104 PDFs (≈370 MB) are not included. To re-parse them, save each one as `data/raw/usda_wap/<folder>/production.pdf` and run `python data/build_usda_forecasts.py`. The circular month is read from the page code "WAP m-yy" inside each PDF.

These datasets remain under their providers' terms. The code is released under the MIT License.
