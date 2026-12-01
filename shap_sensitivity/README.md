# Wind-Farm Suitability — Random Forest & TreeSHAP Sensitivity Analysis

Reproducible Python module and notebook for **global and local SHAP sensitivity analysis** of Nevada wind-farm suitability criteria, accompanying *From Suitability to Sustainability: Geospatial Analysis, Climate Sensitivity, Techno-Economic Analysis, and Life Cycle Assessment of Wind Energy Development in Nevada, United States* by Nazaripour et al.

---

## Overview

1. **Input Dataset (`data/WIND_FARM_SHAP_INPUT_DATA.xlsx`)**: `7,526` candidate grid records across 6 normalized GIS criteria (`Elevation`, `Slope`, `Wind_Speed`, `Main_Road`, `Transmission`, `Residential_Distance`) and composite `Suitability` (`SHA-256: 5441dc8cd255f08c4c08106a2b52f8125e6e5afe91486ef84511990c1af57619`).
2. **Surrogate Model**: Overfitting-controlled `RandomForestRegressor` (`n_estimators=500`, `max_depth=10`, `min_samples_split=5`, `min_samples_leaf=3`, `max_features="sqrt"`, `bootstrap=True`, `oob_score=True`, `random_state=42`) evaluated on an 80/20 train/test split (`random_state=42`) and 5-fold cross-validation.
3. **TreeSHAP Attribution**: Computes exact `shap.TreeExplainer` values on the held-out test set (`n = 1,506`), verifying machine-precision additivity (`Base_Value + sum(SHAP_i) == Predicted_Suitability`), global criterion rankings (`Mean |SHAP|`), and per-criterion dependence plots.
4. **Automated Excel & Figure Export**: Generates `outputs/WIND_FARM_SHAP_RESULTS.xlsx` (6 data worksheets + 2 embedded figure worksheets) and high-resolution 300-DPI PNG plots under `outputs/SHAP_Figures/`.

---

## Directory Layout

```text
shap_sensitivity/
├── data/
│   └── WIND_FARM_SHAP_INPUT_DATA.xlsx             # Bundled GIS suitability input dataset (7,526 x 7)
├── notebooks/
│   └── WIND_FARM_SHAP_SENSITIVITY_ANALYSIS.ipynb  # Clean, portable interactive notebook
├── scripts/
│   └── run_shap_sensitivity.py                    # Command-line runner
├── src/wind_shap_sensitivity/
│   ├── __init__.py
│   └── pipeline.py                                # Core RF + TreeSHAP + plotting + Excel export library
├── tests/
│   └── test_shap_verification.py                  # Automated checksum, metric & SHAP parity verification
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

```bash
cd shap_sensitivity
pip install -e .

# Run the complete analysis (writes outputs/WIND_FARM_SHAP_RESULTS.xlsx & outputs/SHAP_Figures/*.png)
python3 scripts/run_shap_sensitivity.py

# Run automated verification tests
python3 -m unittest discover -s tests -v
```
