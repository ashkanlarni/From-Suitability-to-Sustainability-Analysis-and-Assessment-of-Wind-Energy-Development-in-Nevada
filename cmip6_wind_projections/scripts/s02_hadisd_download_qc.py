"""Stage 02 (Steps 3.4A + 3.4B): Download Nevada HadISD stations & finalize >=8 obs/day QC database."""

from __future__ import annotations

import argparse
import gzip
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nevada_wind_cmip6.config import PipelineConfig, load_config
from nevada_wind_cmip6.constants import get_stations_dataframe, month_to_season
from nevada_wind_cmip6.manifest import update_methods_manifest, write_step_log


def download_hadisd_netcdf(station_id: str, raw_dir: Path, version: str = "3.4.3.2025f") -> Path:
    """Download and decompress a single HadISD station NetCDF archive if not already cached."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    v_slug = "v" + version.replace(".", "")
    gz_name = f"hadisd.{version}_19310101-20250829_{station_id}.nc.gz"
    url = f"https://www.metoffice.gov.uk/hadobs/hadisd/{v_slug}/data/{gz_name}"
    gz_path = raw_dir / gz_name
    nc_path = raw_dir / gz_name[:-3]

    if not nc_path.is_file():
        if not gz_path.is_file():
            resp = requests.get(url, stream=True, timeout=180)
            resp.raise_for_status()
            with gz_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
        with gzip.open(gz_path, "rb") as f_in, nc_path.open("wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    return nc_path


def extract_daily_station_from_netcdf(
    nc_path: Path,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Aggregate subdaily HadISD `windspeeds` (m/s) into daily mean and valid observation counts."""
    import xarray as xr

    expected_dates = pd.date_range(start_date, end_date, freq="D")
    with xr.open_dataset(nc_path, decode_times=True) as ds:
        if "windspeeds" not in ds.variables:
            raise KeyError(f"'windspeeds' variable missing in {nc_path}")
        ws = ds["windspeeds"].sel(time=slice(start_date, f"{end_date} 23:59:59"))
        series = pd.to_numeric(ws.to_series(), errors="coerce")

    series = series.where(np.isfinite(series) & (series >= 0.0))
    daily = pd.DataFrame(
        {
            "wind_speed_mean_m_s": series.resample("D").mean(),
            "valid_observations": series.resample("D").count(),
        }
    ).reindex(expected_dates)
    daily.index.name = "date"
    daily["valid_observations"] = daily["valid_observations"].fillna(0).astype(int)
    return daily.reset_index()


def finalize_hadisd_database(cfg: PipelineConfig, download_missing: bool = False) -> dict[str, Path]:
    """Build all Step 3.4B QC tables from per-station daily CSVs (or raw NetCDF archives)."""
    cfg.ensure_dirs()
    stations = get_stations_dataframe()
    expected_dates = pd.date_range(cfg.eval_start_date, cfg.eval_end_date, freq="D")
    expected_days = len(expected_dates)
    min_obs = cfg.min_subdaily_obs_per_day

    metadata_path = cfg.table_dir / "Step_3_4B_Nevada_HadISD_10_Station_Metadata.csv"
    stations.to_csv(metadata_path, index=False)

    daily_frames: list[pd.DataFrame] = []
    station_summary_rows: list[dict[str, object]] = []

    for _, st in stations.iterrows():
        sid = str(st["station_id"])
        sname = str(st["station_name"])
        daily_csv = cfg.hadisd_daily_dir / f"{sid}_HadISD_Daily_Wind_1980_2014.csv"

        if not daily_csv.is_file():
            if not download_missing:
                raise FileNotFoundError(
                    f"Station daily CSV not found: {daily_csv} (pass --download to fetch from Met Office)."
                )
            nc_path = download_hadisd_netcdf(sid, cfg.hadisd_raw_dir, version=cfg.hadisd_version)
            st_daily = extract_daily_station_from_netcdf(nc_path, cfg.eval_start_date, cfg.eval_end_date)
            st_daily.to_csv(daily_csv, index=False)
        else:
            st_daily = pd.read_csv(daily_csv)

        st_daily["date"] = pd.to_datetime(st_daily["date"])
        st_daily = st_daily.set_index("date").reindex(expected_dates).reset_index().rename(columns={"index": "date"})
        st_daily["valid_observations"] = pd.to_numeric(st_daily["valid_observations"], errors="coerce").fillna(0).astype(int)
        st_daily["wind_speed_mean_m_s"] = pd.to_numeric(st_daily["wind_speed_mean_m_s"], errors="coerce")

        st_daily["station_id"] = sid
        st_daily["station_name"] = sname
        st_daily["latitude"] = float(st["latitude"])
        st_daily["longitude"] = float(st["longitude"])
        st_daily["elevation_m"] = float(st["elevation_m"])
        st_daily["year"] = st_daily["date"].dt.year
        st_daily["month"] = st_daily["date"].dt.month
        st_daily["season"] = st_daily["month"].map(month_to_season)

        qc_pass = (
            (st_daily["valid_observations"] >= min_obs)
            & st_daily["wind_speed_mean_m_s"].notna()
            & (st_daily["wind_speed_mean_m_s"] >= 0.0)
        )
        st_daily["qc_pass_primary_8obs"] = qc_pass
        st_daily["wind_speed_qc_daily_mean_m_s"] = np.where(qc_pass, st_daily["wind_speed_mean_m_s"], np.nan)
        daily_frames.append(st_daily)

        qc_vals = st_daily.loc[qc_pass, "wind_speed_qc_daily_mean_m_s"]
        station_summary_rows.append(
            {
                "station_id": sid,
                "station_name": sname,
                "latitude": float(st["latitude"]),
                "longitude": float(st["longitude"]),
                "elevation_m": float(st["elevation_m"]),
                "expected_days": expected_days,
                "qc_valid_days": int(qc_pass.sum()),
                "qc_completeness_percent": float(qc_pass.mean() * 100.0),
                "qc_mean_wind_m_s": float(qc_vals.mean()),
                "qc_std_wind_m_s": float(qc_vals.std(ddof=1)),
                "qc_median_wind_m_s": float(qc_vals.median()),
                "qc_p05_wind_m_s": float(qc_vals.quantile(0.05)),
                "qc_p95_wind_m_s": float(qc_vals.quantile(0.95)),
                "qc_max_wind_m_s": float(qc_vals.max()),
            }
        )

    master_daily = pd.concat(daily_frames, ignore_index=True)
    station_summary = pd.DataFrame(station_summary_rows)

    monthly_summary = (
        master_daily[master_daily["qc_pass_primary_8obs"]]
        .groupby(["station_id", "station_name", "month"], as_index=False)
        .agg(
            qc_valid_days=("wind_speed_qc_daily_mean_m_s", "count"),
            monthly_mean_wind_m_s=("wind_speed_qc_daily_mean_m_s", "mean"),
            monthly_std_wind_m_s=("wind_speed_qc_daily_mean_m_s", "std"),
        )
    )
    min_monthly = (
        monthly_summary.groupby(["station_id", "station_name"], as_index=False)
        .agg(
            months_present=("month", "nunique"),
            min_monthly_valid_days=("qc_valid_days", "min"),
            max_monthly_valid_days=("qc_valid_days", "max"),
        )
    )
    yearly_summary = (
        master_daily.groupby(["station_id", "station_name", "year"], as_index=False)
        .agg(
            expected_days=("date", "count"),
            qc_valid_days=("qc_pass_primary_8obs", "sum"),
        )
    )
    yearly_summary["qc_completeness_percent"] = (
        yearly_summary["qc_valid_days"] / yearly_summary["expected_days"] * 100.0
    )

    outputs = {
        "station_metadata": metadata_path,
        "master_daily": cfg.table_dir / "Step_3_4B_HadISD_All10_Daily_QC_1980_2014.csv",
        "station_summary": cfg.table_dir / "Step_3_4B_HadISD_All10_Station_QC_Summary.csv",
        "monthly_summary": cfg.table_dir / "Step_3_4B_HadISD_All10_Monthly_Summary.csv",
        "yearly_summary": cfg.table_dir / "Step_3_4B_HadISD_All10_Yearly_Completeness.csv",
        "min_monthly_samples": cfg.table_dir / "Step_3_4B_HadISD_Minimum_Monthly_Sample_Size.csv",
    }
    master_daily.to_csv(outputs["master_daily"], index=False)
    station_summary.to_csv(outputs["station_summary"], index=False)
    monthly_summary.to_csv(outputs["monthly_summary"], index=False)
    yearly_summary.to_csv(outputs["yearly_summary"], index=False)
    min_monthly.to_csv(outputs["min_monthly_samples"], index=False)

    write_step_log(
        cfg.log_dir,
        "Step_3_4B_HadISD_10_Station_Final_QC_Database.txt",
        "STEP 3.4B - FINAL HadISD OBSERVATIONAL DATABASE",
        {
            "PERIOD": f"{cfg.eval_start_date} through {cfg.eval_end_date} ({expected_days} days)",
            "QC RULE": f">= {min_obs} valid subdaily observations per day",
            "STATION SUMMARY": station_summary,
            "MINIMUM MONTHLY SAMPLE SIZE": min_monthly,
        },
    )
    update_methods_manifest(
        cfg.log_dir,
        "3.4B",
        {
            "Purpose": "Finalize quality-controlled daily HadISD observations for 10 Nevada stations",
            "Data_source": f"HadISD v{cfg.hadisd_version}",
            "Variable": "windspeeds (10 m, m/s)",
            "Period": "1980-2014",
            "Station_count": len(stations),
            "Primary_output": outputs["master_daily"].name,
        },
    )
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file.")
    parser.add_argument("--download", action="store_true", help="Download missing HadISD NetCDF files.")
    args = parser.parse_args()
    finalize_hadisd_database(load_config(args.config), download_missing=args.download)


if __name__ == "__main__":
    main()
