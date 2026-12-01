# From Suitability to Sustainability: Wind Energy Development in Nevada

Public code repository for the research paper:

> **Nazaripour et al.**, *From Suitability to Sustainability: Geospatial Analysis, Climate Sensitivity, Techno-Economic Analysis, and Life Cycle Assessment of Wind Energy Development in Nevada, United States*.

---

## Repository Modules

```text
From-Suitability-to-Sustainability-.../
├── cmip6_wind_projections/          # Module 1: CMIP6 80-m wind validation, Weibull QM & future suitability
│   ├── config/config.example.yaml
│   ├── src/nevada_wind_cmip6/
│   ├── scripts/                     # Stages s01..s12 + unified run_pipeline.py
│   ├── tests/test_verification.py
│   └── README.md
├── shap_sensitivity/                # Module 2: Random Forest + TreeSHAP global & local sensitivity analysis
│   ├── data/WIND_FARM_SHAP_INPUT_DATA.xlsx
│   ├── notebooks/WIND_FARM_SHAP_SENSITIVITY_ANALYSIS.ipynb
│   ├── src/wind_shap_sensitivity/
│   ├── scripts/run_shap_sensitivity.py
│   ├── tests/test_shap_verification.py
│   └── README.md
├── CITATION.cff
├── LICENSE
└── README.md
```

### 1. [`shap_sensitivity/`](shap_sensitivity/README.md) — Machine-Learning & TreeSHAP Criterion Sensitivity
Trains an overfitting-controlled `RandomForestRegressor` surrogate on the `7,526` Nevada GIS suitability records (`WIND_FARM_SHAP_INPUT_DATA.xlsx` included) and computes exact `TreeExplainer` global and local SHAP attributions, producing `WIND_FARM_SHAP_RESULTS.xlsx` and 300-DPI summary, bar, and dependence figures out of the box:

```bash
cd shap_sensitivity
pip install -e .
python3 scripts/run_shap_sensitivity.py
python3 -m unittest discover -s tests -v
```

### 2. [`cmip6_wind_projections/`](cmip6_wind_projections/README.md) — CMIP6 80-m Wind Validation, Bias Correction & Future Suitability
Evaluates daily `NASA/GDDP-CMIP6` (`CanESM5`, `GFDL-ESM4`, `BCC-CSM2-MR`, and their 3-model MME) against 10 Nevada **HadISD** synoptic stations (`1980–2014`), extrapolates winds to **80 m hub height** using **ERA5** wind-shear exponents, applies **monthly Weibull quantile mapping** (`1980–1999` calibration / `2000–2014` holdout validation + Taylor diagram), and projects statewide 80 m wind speeds, suitability maps, and 20 candidate wind-farm sites under `SSP2-4.5` and `SSP5-8.5` (`2020–2039` and `2050–2069`):

```bash
cd cmip6_wind_projections
pip install -e ".[gee,dev]"
cp config/config.example.yaml config/config.yaml
python3 -m unittest discover -s tests -v
python3 scripts/run_pipeline.py --config config/config.yaml --stage all-local
```

---

## License & Citation

Released under the [MIT License](LICENSE). Citation metadata is provided in [`CITATION.cff`](CITATION.cff).
