# Nevada NEX-GDDP-CMIP6 80-m Wind-Speed Validation, Bias Correction, and Future Suitability Pipeline

Reproducible Python package and command-line workflow for evaluating CMIP6 near-surface wind simulations against synoptic weather stations in Nevada, extrapolating winds to **80 m turbine hub height**, applying **monthly Weibull quantile mapping**, and projecting **statewide future 80 m wind speeds and wind-farm suitability** under `SSP2-4.5` and `SSP5-8.5` (`2020–2039` and `2050–2069`).

This is the public code repository for the research paper *From Suitability to Sustainability: Geospatial Analysis, Climate Sensitivity, Techno-Economic Analysis, and Life Cycle Assessment of Wind Energy Development in Nevada, United States* by Nazaripour et al.

---

## Scientific Overview

1. **Observational Quality Control (`s02`)**: Processes subdaily 10 m wind records from 10 Nevada stations in **HadISD v3.4.3.2025f** (`1980–2014`), retaining daily means only when $\ge 8$ valid subdaily observations exist.
2. **CMIP6 Model Evaluation (`s03`–`s04`)**: Extracts daily `sfcWind` from **NASA NEX-GDDP-CMIP6** ($0.25^\circ \times 0.25^\circ$) for `CanESM5`, `GFDL-ESM4`, and `BCC-CSM2-MR`, constructs their equal-weight 3-model **Multi-Model Ensemble Mean (MME)**, and evaluates raw daily and 12-month climatological skill.
3. **80 m Wind-Shear Extrapolation (`s01`, `s05`)**: Computes spatially varying power-law wind-shear exponents $\alpha = \ln(V_{100}/V_{10})/\ln(10)$ from **ERA5** (`1980–2014`) aligned to the native NEX grid and scales paired station and model winds to 80 m via $V_{80} = V_{10}(80/10)^\alpha$.
4. **Weibull Quantile Mapping & Out-of-Sample Holdout Validation (`s06`–`s08`)**: Fits 2-parameter Weibull distributions per station and calendar month ($k = (\mu/\sigma)^{1.086}$, $c = \mu/\Gamma(1+1/k)$) on `1980–1999`, validates out-of-sample on `2000–2014` across the 8 complete non-mountain-valley stations (excluding `Battle Mountain` due to sparse `2000–2014` records and `Ely Airport` due to complex valley terrain decoupling), and renders the publication Taylor diagram.
5. **Statewide Future Projections, Publication Maps & Suitability (`s09`–`s12`)**: Computes dimensionless CMIP6 MME change ratios ($V_{\text{future}} / V_{\text{hist, 1950–2014}}$) strictly over the 3-model **common valid pixel mask**, bilinearly interpolates them onto Nevada's high-resolution 80 m baseline wind grid, renders the 2×2 publication maps, updates future wind-farm suitability (`wind weight = 51`, `< 5.0 m/s` restriction), and evaluates 20 proposed wind-farm locations.

---

## Repository Structure

```text
nevada-cmip6-wind-projections/
├── config/
│   └── config.example.yaml          # Editable paths, GEE project ID, study parameters
├── src/nevada_wind_cmip6/           # Modular, unit-tested core library
│   ├── config.py                    # YAML + environment variable configuration loader
│   ├── constants.py                 # 10 HadISD stations, 20 proposed sites, grid specs
│   ├── manifest.py                  # Idempotent methods manifest & run logging
│   ├── shear.py                     # Power-law wind shear & relative-bias invariance
│   ├── stats.py                     # Daily, climatological, quantile & Taylor metrics
│   ├── weibull_qm.py                # Weibull MoM fitting & quantile mapping
│   ├── spatial.py                   # NEX grid snapping, CommonMask MME, delta projection, suitability
│   └── plotting.py                  # Publication figures & 2x2 Nevada wind maps
├── scripts/                         # Numbered CLI pipeline stages
│   ├── run_pipeline.py              # Master orchestrator
│   ├── s01_gee_era5_shear.py        # ERA5 10m/100m GEE export & NEX-aligned alpha/V80
│   ├── s02_hadisd_download_qc.py    # HadISD download & >=8 obs/day QC database
│   ├── s03_gee_extract_nex_stations.py # GEE daily sfcWind extraction at 10 stations
│   ├── s04_pair_and_validate_10m.py # HadISD-NEX pairing & raw 10m validation
│   ├── s05_extrapolate_80m.py       # 10m -> 80m station/model extrapolation
│   ├── s06_weibull_qm_historical.py # Full 1980-2014 Weibull QM & quantile validation
│   ├── s07_independent_holdout_validation.py # 1980-1999 cal / 2000-2014 holdout validation
│   ├── s08_taylor_diagram.py        # Paper-style Taylor diagram & 8-station skill tables
│   ├── s09_gee_statewide_ratios.py  # GEE GCM ratios + CommonMask MME raster assembly
│   ├── s10_project_future_80m_wind.py # Bilinear delta-change 80m wind projections
│   ├── s11_plot_wind_maps.py        # Final 2x2 publication 80m wind-speed figure
│   └── s12_future_suitability_and_sites.py # Future suitability maps & 20-site extraction
└── tests/
    └── test_verification.py         # Offline mathematical & end-to-end synthetic verification tests
```

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[gee,dev]"
```

*(If running only post-GEE local validation, raster projection, and plotting stages, `pip install -r requirements.txt` without `earthengine-api`/`geemap` is sufficient.)*

---

## Configuration & Data Layout

1. Copy the template configuration:
   ```bash
   cp config/config.example.yaml config/config.yaml
   ```
2. Set `paths.project_dir`, `paths.suitability_dir`, and (for Earth Engine stages `s01`, `s03`, `s09 --export-gee`) `earth_engine.project_id` (or export `NEVADA_WIND_PROJECT_DIR` and `GEE_PROJECT_ID`).
3. Expected input artifacts under `project_dir` / `suitability_dir` (when skipping live GEE/Met Office downloads):
   - `02_Tables_CSV/HadISD_Station_Data/Daily_Wind/*_HadISD_Daily_Wind_1980_2014.csv` (or pass `--download` to `s02_hadisd_download_qc.py` to fetch directly from the UK Met Office)
   - `02_Tables_CSV/NEX_Station_Raw_Exports/Step_3_4C_*_1980_2014.csv` & `Step_3_4F_A_*_1980_2014.csv`
   - `03_Rasters/Step_3_3B_ERA5_Alpha_Exact_NEX_Extent_1980_2014_Nevada.tif`
   - `03_Rasters/Step_3_5A_{Model}_{scenario}_{period}_Wind_Ratio.tif` (12 individual GCM ratio GeoTIFFs)
   - Baseline GIS suitability rasters: `Nevada_Current_WindSpeed_Aligned_to_SuitabilityGrid.tif`, `Wind speed.tif` (optional full-state unmasked wind layer), `Nevada_Current_80m_WindSpeed_Class_FINAL.tif`, `extract suitability vlue .tif`, and US Census `tl_2025_us_state.shp`.

---

## Running the Pipeline & Verification Tests

Run the offline verification suite (executes without external data or Earth Engine credentials):

```bash
python3 -m unittest discover -s tests -v
```

Run all local pipeline stages end-to-end:

```bash
python3 scripts/run_pipeline.py --config config/config.yaml --stage all-local
```

Or run any individual stage:

```bash
python3 scripts/s02_hadisd_download_qc.py --config config/config.yaml --download
python3 scripts/s07_independent_holdout_validation.py --config config/config.yaml
python3 scripts/s08_taylor_diagram.py --config config/config.yaml
python3 scripts/s11_plot_wind_maps.py --config config/config.yaml
```

---

## License

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
