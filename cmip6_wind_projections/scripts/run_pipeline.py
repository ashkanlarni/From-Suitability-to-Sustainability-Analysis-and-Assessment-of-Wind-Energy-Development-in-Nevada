"""Unified CLI orchestrator for the Nevada NEX-GDDP-CMIP6 80-m Wind Pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from nevada_wind_cmip6.config import load_config

import s01_gee_era5_shear
import s02_hadisd_download_qc
import s03_gee_extract_nex_stations
import s04_pair_and_validate_10m
import s05_extrapolate_80m
import s06_weibull_qm_historical
import s07_independent_holdout_validation
import s08_taylor_diagram
import s09_gee_statewide_ratios
import s10_project_future_80m_wind
import s11_plot_wind_maps
import s12_future_suitability_and_sites


LOCAL_STAGES = (
    "s02",
    "s04",
    "s05",
    "s06",
    "s07",
    "s08",
    "s09",
    "s10",
    "s11",
    "s12",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML configuration file (see `config/config.example.yaml`).",
    )
    parser.add_argument(
        "--stage",
        choices=("all-local", "s01", "s02", "s03", "s04", "s05", "s06", "s07", "s08", "s09", "s10", "s11", "s12"),
        default="all-local",
        help="Stage to run (`all-local` runs every post-GEE processing, validation, projection, and figure stage).",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)

    dispatch = {
        "s01": lambda: s01_gee_era5_shear.align_era5_and_compute_alpha_local(cfg),
        "s02": lambda: s02_hadisd_download_qc.finalize_hadisd_database(cfg, download_missing=False),
        "s03": lambda: s03_gee_extract_nex_stations.run_gee_station_extractions(cfg),
        "s04": lambda: s04_pair_and_validate_10m.pair_and_validate_10m(cfg),
        "s05": lambda: s05_extrapolate_80m.prepare_80m_station_database(cfg),
        "s06": lambda: s06_weibull_qm_historical.run_historical_weibull_qm(cfg),
        "s07": lambda: s07_independent_holdout_validation.run_independent_holdout_validation(cfg),
        "s08": lambda: s08_taylor_diagram.run_taylor_diagram_analysis(cfg),
        "s09": lambda: s09_gee_statewide_ratios.assemble_common_mask_mme_rasters(cfg),
        "s10": lambda: s10_project_future_80m_wind.project_future_80m_wind(cfg),
        "s11": lambda: s11_plot_wind_maps.create_publication_wind_maps(cfg),
        "s12": lambda: s12_future_suitability_and_sites.run_suitability_and_site_workflow(cfg),
    }

    stages_to_run = LOCAL_STAGES if args.stage == "all-local" else (args.stage,)
    for st in stages_to_run:
        print(f"[nevada-wind-cmip6] Running {st} ...")
        dispatch[st]()
    print("[nevada-wind-cmip6] Completed successfully.")


if __name__ == "__main__":
    main()
