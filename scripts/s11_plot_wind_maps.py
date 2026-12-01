"""Stage 11 (Step 3.5B-C-R3): Publication 2x2 projected 80-m wind-speed maps for Nevada."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nevada_wind_cmip6.config import PipelineConfig, load_config
from nevada_wind_cmip6.constants import FUTURE_PANELS
from nevada_wind_cmip6.manifest import update_methods_manifest
from nevada_wind_cmip6.plotting import plot_four_future_windspeed_maps


def resolve_future_map_rasters(cfg: PipelineConfig) -> dict[str, Path]:
    """Locate preferred full-Nevada future rasters, falling back to Step 3.5B-B MME rasters."""
    resolved: dict[str, Path] = {}
    for panel_key, scenario, period_key, _ in FUTURE_PANELS:
        pref_name = f"Nevada_FULL_80m_Wind_{panel_key}.tif"
        fall_name = f"Step_3_5B_B_Nevada_Future_80m_WindSpeed_{scenario}_{period_key}_MME.tif"
        try:
            resolved[panel_key] = cfg.resolve_input_file(pref_name)
        except FileNotFoundError:
            resolved[panel_key] = cfg.resolve_input_file(fall_name)
    return resolved


def resolve_nevada_boundary(cfg: PipelineConfig) -> Path:
    """Locate configured Nevada or US Census state boundary shapefile."""
    try:
        return cfg.resolve_input_file(cfg.nevada_boundary_shp)
    except FileNotFoundError:
        for root in (cfg.project_dir, cfg.suitability_dir):
            if root.is_dir():
                matches = sorted(root.rglob("*Nevada*Boundary*.shp"))
                if matches:
                    return matches[0]
        raise FileNotFoundError(
            f"Nevada boundary shapefile ('{cfg.nevada_boundary_shp}' or '*Nevada*Boundary*.shp') not found."
        )


def create_publication_wind_maps(cfg: PipelineConfig) -> tuple[Path, Path]:
    """Render and save `Nevada_CMIP6_Four_Future_80m_WindSpeed_Maps_FINAL_CLEAR.{png,pdf}`."""
    cfg.ensure_dirs()
    out_dir = cfg.figure_dir / "FINAL_CMIP6_WIND_SPEED_MAPS"
    out_png = out_dir / "Nevada_CMIP6_Four_Future_80m_WindSpeed_Maps_FINAL_CLEAR.png"

    rasters = resolve_future_map_rasters(cfg)
    boundary_shp = resolve_nevada_boundary(cfg)
    png_path, pdf_path = plot_four_future_windspeed_maps(rasters, boundary_shp, out_png)

    update_methods_manifest(
        cfg.log_dir,
        "3.5B-C-R3",
        {
            "Purpose": "Create final 4-panel publication figure of projected 80-m wind speed in Nevada",
            "Scenarios": "SSP2-4.5 & SSP5-8.5 (2020-2039, 2050-2069)",
            "Primary_output": png_path.name,
        },
    )
    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file.")
    args = parser.parse_args()
    create_publication_wind_maps(load_config(args.config))


if __name__ == "__main__":
    main()
