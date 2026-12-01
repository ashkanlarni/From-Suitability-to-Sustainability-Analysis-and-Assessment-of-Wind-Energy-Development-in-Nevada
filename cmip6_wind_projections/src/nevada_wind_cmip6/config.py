"""Configuration management replacing hardcoded Google Colab / Drive paths."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .constants import BATTLE_MOUNTAIN_ID, ELY_STATION_ID, INDIVIDUAL_MODELS


@dataclass
class PipelineConfig:
    """Centralized configuration for all pipeline stages."""

    project_dir: Path = field(default_factory=lambda: Path("./data/nevada_cmip6_project"))
    suitability_dir: Path = field(default_factory=lambda: Path("./data/baseline_suitability"))

    current_suitability_wind_tif: str = "Nevada_Current_WindSpeed_Aligned_to_SuitabilityGrid.tif"
    current_full_wind_tif: str = "Wind speed.tif"
    current_wind_class_tif: str = "Nevada_Current_80m_WindSpeed_Class_FINAL.tif"
    current_suitability_value_tif: str = "extract suitability vlue .tif"
    nevada_boundary_shp: str = "tl_2025_us_state.shp"

    gee_project_id: str = "your-gee-project-id"
    nex_collection: str = "NASA/GDDP-CMIP6"
    era5_collection: str = "ECMWF/ERA5/HOURLY"

    eval_start_date: str = "1980-01-01"
    eval_end_date: str = "2014-12-31"
    calibration_start_year: int = 1980
    calibration_end_year: int = 1999
    validation_start_year: int = 2000
    validation_end_year: int = 2014

    nex_hist_start_date: str = "1950-01-01"
    nex_hist_end_date: str = "2014-12-31"
    future_periods: dict[str, tuple[str, str]] = field(
        default_factory=lambda: {
            "2020_2039": ("2020-01-01", "2039-12-31"),
            "2050_2069": ("2050-01-01", "2069-12-31"),
        }
    )
    scenarios: list[str] = field(default_factory=lambda: ["ssp245", "ssp585"])
    models: list[str] = field(default_factory=lambda: list(INDIVIDUAL_MODELS))

    hadisd_version: str = "3.4.3.2025f"
    min_subdaily_obs_per_day: int = 8
    reference_height_m: float = 10.0
    target_height_m: float = 80.0

    holdout_excluded_station_ids: list[str] = field(
        default_factory=lambda: [BATTLE_MOUNTAIN_ID, ELY_STATION_ID]
    )
    weibull_mapping_mode: str = "cdf_clip"
    weibull_cdf_eps: float = 1.0e-10

    wind_suitability_weight: float = 51.0
    wind_restriction_threshold_m_s: float = 5.0

    @property
    def log_dir(self) -> Path:
        return self.project_dir / "01_Logs"

    @property
    def table_dir(self) -> Path:
        return self.project_dir / "02_Tables_CSV"

    @property
    def raster_dir(self) -> Path:
        return self.project_dir / "03_Rasters"

    @property
    def figure_dir(self) -> Path:
        return self.project_dir / "04_Figures"

    @property
    def hadisd_dir(self) -> Path:
        return self.table_dir / "HadISD_Station_Data"

    @property
    def hadisd_raw_dir(self) -> Path:
        return self.hadisd_dir / "Raw_NetCDF"

    @property
    def hadisd_daily_dir(self) -> Path:
        return self.hadisd_dir / "Daily_Wind"

    @property
    def nex_raw_export_dir(self) -> Path:
        return self.table_dir / "NEX_Station_Raw_Exports"

    @property
    def future_suitability_wind_dir(self) -> Path:
        return self.raster_dir / "FINAL_MME_FUTURE_80m_WIND"

    @property
    def future_full_wind_dir(self) -> Path:
        return self.raster_dir / "FULL_NEVADA_FUTURE_80m_WIND"

    def ensure_dirs(self) -> None:
        """Create standard project output directories if they do not exist."""
        for directory in (
            self.log_dir,
            self.table_dir,
            self.raster_dir,
            self.figure_dir,
            self.hadisd_raw_dir,
            self.hadisd_daily_dir,
            self.nex_raw_export_dir,
            self.future_suitability_wind_dir,
            self.future_full_wind_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def resolve_input_file(self, filename: str) -> Path:
        """Search configured directories deterministically for an input file."""
        direct_candidates = [
            self.project_dir / filename,
            self.suitability_dir / filename,
            self.table_dir / filename,
            self.raster_dir / filename,
            self.nex_raw_export_dir / filename,
        ]
        for candidate in direct_candidates:
            if candidate.is_file():
                return candidate

        for root in (self.project_dir, self.suitability_dir):
            if root.is_dir():
                matches = sorted(root.rglob(filename))
                if matches:
                    return matches[0]

        raise FileNotFoundError(
            f"Required input file '{filename}' not found under "
            f"'{self.project_dir}' or '{self.suitability_dir}'."
        )


def load_config(config_path: str | Path | None = None) -> PipelineConfig:
    """Load configuration from YAML (if provided) plus environment variable overrides."""
    raw: dict[str, Any] = {}
    if config_path is not None:
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

    paths_cfg = raw.get("paths", {})
    ee_cfg = raw.get("earth_engine", {})
    study_cfg = raw.get("study", {})

    project_dir = Path(
        os.environ.get("NEVADA_WIND_PROJECT_DIR", paths_cfg.get("project_dir", "./data/nevada_cmip6_project"))
    )
    suitability_dir = Path(
        os.environ.get(
            "NEVADA_WIND_SUITABILITY_DIR",
            paths_cfg.get("suitability_dir", str(project_dir)),
        )
    )
    gee_project_id = os.environ.get(
        "GEE_PROJECT_ID", ee_cfg.get("project_id", "your-gee-project-id")
    )

    future_periods_raw = study_cfg.get(
        "future_periods",
        {
            "2020_2039": ["2020-01-01", "2039-12-31"],
            "2050_2069": ["2050-01-01", "2069-12-31"],
        },
    )
    future_periods = {
        str(k): (str(v[0]), str(v[1])) for k, v in future_periods_raw.items()
    }

    return PipelineConfig(
        project_dir=project_dir,
        suitability_dir=suitability_dir,
        current_suitability_wind_tif=paths_cfg.get(
            "current_suitability_wind_tif",
            "Nevada_Current_WindSpeed_Aligned_to_SuitabilityGrid.tif",
        ),
        current_full_wind_tif=paths_cfg.get("current_full_wind_tif", "Wind speed.tif"),
        current_wind_class_tif=paths_cfg.get(
            "current_wind_class_tif", "Nevada_Current_80m_WindSpeed_Class_FINAL.tif"
        ),
        current_suitability_value_tif=paths_cfg.get(
            "current_suitability_value_tif", "extract suitability vlue .tif"
        ),
        nevada_boundary_shp=paths_cfg.get("nevada_boundary_shp", "tl_2025_us_state.shp"),
        gee_project_id=gee_project_id,
        nex_collection=ee_cfg.get("nex_collection", "NASA/GDDP-CMIP6"),
        era5_collection=ee_cfg.get("era5_collection", "ECMWF/ERA5/HOURLY"),
        eval_start_date=study_cfg.get("eval_start_date", "1980-01-01"),
        eval_end_date=study_cfg.get("eval_end_date", "2014-12-31"),
        calibration_start_year=int(study_cfg.get("calibration_start_year", 1980)),
        calibration_end_year=int(study_cfg.get("calibration_end_year", 1999)),
        validation_start_year=int(study_cfg.get("validation_start_year", 2000)),
        validation_end_year=int(study_cfg.get("validation_end_year", 2014)),
        nex_hist_start_date=study_cfg.get("nex_hist_start_date", "1950-01-01"),
        nex_hist_end_date=study_cfg.get("nex_hist_end_date", "2014-12-31"),
        future_periods=future_periods,
        scenarios=list(study_cfg.get("scenarios", ["ssp245", "ssp585"])),
        models=list(study_cfg.get("models", INDIVIDUAL_MODELS)),
        hadisd_version=study_cfg.get("hadisd_version", "3.4.3.2025f"),
        min_subdaily_obs_per_day=int(study_cfg.get("min_subdaily_obs_per_day", 8)),
        reference_height_m=float(study_cfg.get("reference_height_m", 10.0)),
        target_height_m=float(study_cfg.get("target_height_m", 80.0)),
        holdout_excluded_station_ids=list(
            study_cfg.get("holdout_excluded_station_ids", [BATTLE_MOUNTAIN_ID, ELY_STATION_ID])
        ),
        weibull_mapping_mode=str(study_cfg.get("weibull_mapping_mode", "cdf_clip")),
        weibull_cdf_eps=float(study_cfg.get("weibull_cdf_eps", 1.0e-10)),
        wind_suitability_weight=float(study_cfg.get("wind_suitability_weight", 51.0)),
        wind_restriction_threshold_m_s=float(study_cfg.get("wind_restriction_threshold_m_s", 5.0)),
    )
