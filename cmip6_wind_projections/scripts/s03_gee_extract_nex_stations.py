"""Stage 03 (Steps 3.4C + 3.4F-A): Unified Earth Engine station extraction for NEX-GDDP-CMIP6.

Extracts daily historical `sfcWind` (1980-2014) at the native 0.25-deg NEX grid cell containing each
of the 10 Nevada HadISD stations for `CanESM5`, `GFDL-ESM4`, and `BCC-CSM2-MR`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nevada_wind_cmip6.config import PipelineConfig, load_config
from nevada_wind_cmip6.constants import NEX_CRS, NEX_GEE_TRANSFORM, get_stations_dataframe
from nevada_wind_cmip6.manifest import update_methods_manifest


EXPORT_FILENAMES = {
    "CanESM5": "Step_3_4C_CanESM5_Daily_sfcWind_10_Nevada_Stations_1980_2014",
    "GFDL-ESM4": "Step_3_4C_GFDL_ESM4_Daily_sfcWind_10_Nevada_Stations_1980_2014",
    "BCC-CSM2-MR": "Step_3_4F_A_BCC_CSM2_MR_Daily_sfcWind_10_Nevada_Stations_1980_2014",
}


def run_gee_station_extractions(cfg: PipelineConfig) -> Path:
    """Launch Earth Engine table export tasks for all configured GCMs."""
    import ee

    ee.Initialize(project=cfg.gee_project_id)
    cfg.ensure_dirs()

    meta_file = cfg.table_dir / "Step_3_4B_Nevada_HadISD_10_Station_Metadata.csv"
    stations = pd.read_csv(meta_file) if meta_file.is_file() else get_stations_dataframe()

    end_exclusive = f"{int(cfg.eval_end_date[:4]) + 1}-01-01"
    export_cols = [
        "station_id",
        "station_name",
        "station_latitude",
        "station_longitude",
        "station_elevation_m",
        "nex_pixel_latitude",
        "nex_pixel_longitude",
        "date",
        "model",
        "scenario",
        "dataset",
        "variable",
        "units",
        "reference_height_description",
        "nex_sfcWind_m_s",
        "nex_image_id",
    ]

    task_records: list[dict[str, object]] = []
    for model_name in cfg.models:
        collection = (
            ee.ImageCollection(cfg.nex_collection)
            .filter(ee.Filter.eq("model", model_name))
            .filter(ee.Filter.eq("scenario", "historical"))
            .filterDate(cfg.eval_start_date, end_exclusive)
            .select("sfcWind")
        )

        station_fc_list = []
        for _, st in stations.iterrows():
            pt = ee.Geometry.Point([float(st["longitude"]), float(st["latitude"])])
            region_rows = collection.getRegion(
                geometry=pt, crs=NEX_CRS, crsTransform=NEX_GEE_TRANSFORM
            )
            header = ee.List(region_rows.get(0))
            data_rows = region_rows.slice(1)

            sid = str(st["station_id"])
            sname = str(st["station_name"])
            slat = float(st["latitude"])
            slon = float(st["longitude"])
            selev = float(st["elevation_m"])

            def row_to_feature(row, _sid=sid, _sname=sname, _slat=slat, _slon=slon, _selev=selev, _m=model_name):
                vals = ee.Dictionary.fromLists(header, ee.List(row))
                date_str = ee.Date(vals.get("time")).format("YYYY-MM-dd")
                return ee.Feature(
                    None,
                    {
                        "station_id": _sid,
                        "station_name": _sname,
                        "station_latitude": _slat,
                        "station_longitude": _slon,
                        "station_elevation_m": _selev,
                        "nex_pixel_latitude": vals.get("latitude"),
                        "nex_pixel_longitude": vals.get("longitude"),
                        "date": date_str,
                        "model": _m,
                        "scenario": "historical",
                        "dataset": cfg.nex_collection,
                        "variable": "sfcWind",
                        "units": "m/s",
                        "reference_height_description": "near-surface_sfcWind",
                        "nex_sfcWind_m_s": vals.get("sfcWind"),
                        "nex_image_id": vals.get("id"),
                    },
                )

            station_fc_list.append(ee.FeatureCollection(data_rows.map(row_to_feature)))

        merged_fc = ee.FeatureCollection(station_fc_list).flatten()
        prefix = EXPORT_FILENAMES.get(
            model_name,
            f"Step_3_4C_{model_name.replace('-', '_')}_Daily_sfcWind_10_Nevada_Stations_1980_2014",
        )
        task = ee.batch.Export.table.toDrive(
            collection=merged_fc,
            description=prefix,
            folder="02_Tables_CSV",
            fileNamePrefix=prefix,
            fileFormat="CSV",
            selectors=export_cols,
        )
        task.start()
        task_records.append({"model": model_name, "export_prefix": prefix, "task_id": task.id})

    tasks_csv = cfg.table_dir / "Step_3_4C_NEX_Station_Extraction_Tasks.csv"
    pd.DataFrame(task_records).to_csv(tasks_csv, index=False)

    update_methods_manifest(
        cfg.log_dir,
        "3.4C",
        {
            "Purpose": "Extract daily historical NEX-GDDP-CMIP6 sfcWind at 10 Nevada HadISD stations",
            "Data_source": cfg.nex_collection,
            "Models": "; ".join(cfg.models),
            "Period": "1980-2014",
            "Primary_output": tasks_csv.name,
        },
    )
    return tasks_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file.")
    args = parser.parse_args()
    run_gee_station_extractions(load_config(args.config))


if __name__ == "__main__":
    main()
