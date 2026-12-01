"""Stage 05 (Step 3.4I-A): Extrapolate paired 10-m station & NEX winds to 80-m hub height."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nevada_wind_cmip6.config import PipelineConfig, load_config
from nevada_wind_cmip6.constants import ALL_DATASETS, get_stations_dataframe
from nevada_wind_cmip6.manifest import update_methods_manifest, write_step_log
from nevada_wind_cmip6.shear import extrapolate_wind_power_law, verify_relative_bias_invariance


def sample_station_alpha(
    cfg: PipelineConfig,
    stations: pd.DataFrame,
    precomputed_alpha_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Extract ERA5-derived power-law `alpha` at each station from GeoTIFF (or pre-extracted CSV)."""
    if precomputed_alpha_df is not None:
        alpha_df = precomputed_alpha_df.copy()
    else:
        existing_csv = cfg.table_dir / "Step_3_4I_A_ERA5_Alpha_At_10_Nevada_Stations.csv"
        alpha_tif_name = "Step_3_3B_ERA5_Alpha_Exact_NEX_Extent_1980_2014_Nevada.tif"
        try:
            alpha_tif = cfg.resolve_input_file(alpha_tif_name)
            import rasterio

            rows = []
            with rasterio.open(alpha_tif) as src:
                for _, st in stations.iterrows():
                    val = float(list(src.sample([(float(st["longitude"]), float(st["latitude"]))], indexes=1))[0][0])
                    rows.append(
                        {
                            "station_id": str(st["station_id"]),
                            "station_name": str(st["station_name"]),
                            "latitude": float(st["latitude"]),
                            "longitude": float(st["longitude"]),
                            "elevation_m": float(st["elevation_m"]),
                            "alpha": val,
                        }
                    )
            alpha_df = pd.DataFrame(rows)
        except FileNotFoundError:
            if existing_csv.is_file():
                alpha_df = pd.read_csv(existing_csv)
            else:
                raise

    ratio = cfg.target_height_m / cfg.reference_height_m
    alpha_df["height_scaling_factor_10m_to_80m"] = np.power(ratio, alpha_df["alpha"].to_numpy(dtype=np.float64))
    if not np.isfinite(alpha_df["alpha"]).all():
        raise ValueError("Non-finite station alpha values encountered.")
    return alpha_df


def prepare_80m_station_database(
    cfg: PipelineConfig,
    precomputed_alpha_df: pd.DataFrame | None = None,
) -> dict[str, Path]:
    """Create `Step_3_4I_A_HadISD_NEX_Three_Models_MME_80m_Daily_1980_2014.csv` and QC tables."""
    cfg.ensure_dirs()
    meta_csv = cfg.table_dir / "Step_3_4B_Nevada_HadISD_10_Station_Metadata.csv"
    stations = pd.read_csv(meta_csv) if meta_csv.is_file() else get_stations_dataframe()

    station_alpha = sample_station_alpha(cfg, stations, precomputed_alpha_df=precomputed_alpha_df)
    alpha_out = cfg.table_dir / "Step_3_4I_A_ERA5_Alpha_At_10_Nevada_Stations.csv"
    station_alpha.to_csv(alpha_out, index=False)

    mme_10m_file = cfg.resolve_input_file("Step_3_4G_Three_Model_MME_Daily_HadISD_Paired_1980_2014.csv")
    daily_10m = pd.read_csv(mme_10m_file)
    daily_10m["station_id"] = daily_10m["station_id"].astype(str).str.strip()

    merged = daily_10m.merge(
        station_alpha[["station_id", "alpha", "height_scaling_factor_10m_to_80m"]],
        on="station_id",
        how="left",
        validate="many_to_one",
    )
    if merged["alpha"].isna().any():
        raise ValueError("Station alpha merge produced missing values.")

    wide = pd.DataFrame(
        {
            "station_id": merged["station_id"],
            "station_name": merged["station_name"],
            "date": pd.to_datetime(merged["date"]).dt.strftime("%Y-%m-%d"),
            "HadISD_10m_m_s": merged["wind_speed_qc_daily_mean_m_s"].to_numpy(dtype=np.float64),
            "HadISD_80m_m_s": extrapolate_wind_power_law(
                merged["wind_speed_qc_daily_mean_m_s"],
                merged["alpha"],
                z_ref_m=cfg.reference_height_m,
                z_target_m=cfg.target_height_m,
            ),
            "alpha": merged["alpha"].to_numpy(dtype=np.float64),
            "height_scaling_factor_10m_to_80m": merged["height_scaling_factor_10m_to_80m"].to_numpy(dtype=np.float64),
        }
    )

    for model in cfg.models:
        v10 = merged[model].to_numpy(dtype=np.float64)
        wide[f"NEX_10m_m_s_{model}"] = v10
        wide[f"NEX_80m_m_s_{model}"] = extrapolate_wind_power_law(
            v10, merged["alpha"], z_ref_m=cfg.reference_height_m, z_target_m=cfg.target_height_m
        )

    wide["NEX_10m_m_s_MME"] = wide[[f"NEX_10m_m_s_{m}" for m in cfg.models]].mean(axis=1)
    wide["NEX_80m_m_s_MME"] = wide[[f"NEX_80m_m_s_{m}" for m in cfg.models]].mean(axis=1)
    dt = pd.to_datetime(wide["date"])
    wide["month"] = dt.dt.month
    wide["year"] = dt.dt.year

    bias_check = verify_relative_bias_invariance(wide, models=list(ALL_DATASETS))
    monthly_samples = (
        wide.groupby(["station_id", "station_name", "month"], as_index=False)
        .agg(valid_days=("HadISD_80m_m_s", "count"))
    )

    db_path = cfg.table_dir / "Step_3_4I_A_HadISD_NEX_Three_Models_MME_80m_Daily_1980_2014.csv"
    bias_path = cfg.table_dir / "Step_3_4I_A_10m_vs_80m_Relative_Bias_Verification.csv"
    sample_path = cfg.table_dir / "Step_3_4I_A_80m_Monthly_Sample_Size_QC.csv"

    wide.to_csv(db_path, index=False)
    bias_check.to_csv(bias_path, index=False)
    monthly_samples.to_csv(sample_path, index=False)

    write_step_log(
        cfg.log_dir,
        "Step_3_4I_A_80m_Station_Database.txt",
        "STEP 3.4I-A - 80-m STATION DATABASE PREPARATION",
        {"STATION ALPHA": station_alpha, "RELATIVE BIAS INVARIANCE": bias_check.head(12)},
    )
    update_methods_manifest(
        cfg.log_dir,
        "3.4I-A",
        {
            "Purpose": "Extrapolate paired HadISD and NEX winds from 10 m to 80 m using ERA5 alpha",
            "Data_source": "HadISD + NEX-GDDP-CMIP6 + ERA5 alpha",
            "Period": "1980-2014",
            "Primary_output": db_path.name,
        },
    )
    return {"alpha": alpha_out, "database_80m": db_path, "bias_verification": bias_path}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file.")
    args = parser.parse_args()
    prepare_80m_station_database(load_config(args.config))


if __name__ == "__main__":
    main()
