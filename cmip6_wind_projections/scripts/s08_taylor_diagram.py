"""Stage 08 (Notebook Cell 145): Paper-style Taylor diagram & 8-station model skill tables.

Computes independent-validation (2000-2014) Taylor statistics separately at each of the 8 retained
stations (`ddof=0` for exact cosine-law geometry), saves the 8-station equal-weighted model summary,
and plots the 3 geographically representative stations (McCarran, Tonopah, Winnemucca).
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
from nevada_wind_cmip6.constants import ELY_STATION_ID, TAYLOR_REPRESENTATIVE_STATIONS
from nevada_wind_cmip6.manifest import update_methods_manifest
from nevada_wind_cmip6.plotting import plot_paper_style_taylor_diagram
from nevada_wind_cmip6.stats import compute_taylor_station_statistics


def run_taylor_diagram_analysis(cfg: PipelineConfig) -> dict[str, Path]:
    """Generate final Taylor diagram figures and publication CSV/Excel tables."""
    cfg.ensure_dirs()
    out_dir = cfg.table_dir / "Taylor_Diagram_Paper_Method_Ely_Removed"
    out_dir.mkdir(parents=True, exist_ok=True)

    clim_8 = cfg.table_dir / "Weibull_QM_Rerun_8_Stations_Ely_Removed" / "05_Independent_Validation_Monthly_Climatology.csv"
    clim_9 = cfg.table_dir / "Step_3_4I_D_B_Independent_Validation_Monthly_Climatology.csv"

    if clim_9.is_file():
        df_orig = pd.read_csv(clim_9)
    elif clim_8.is_file():
        df_orig = pd.read_csv(clim_8)
    else:
        df_orig = pd.read_csv(cfg.resolve_input_file("Step_3_4I_D_B_Independent_Validation_Monthly_Climatology.csv"))

    ely_mask = (
        df_orig["station_id"].astype(str).str.strip().eq(ELY_STATION_ID)
        | df_orig["station_name"].astype(str).str.contains(r"ely|yelland", case=False, na=False)
    )
    ely_rows = df_orig.loc[ely_mask].copy()
    df = df_orig.loc[~ely_mask].copy()

    filtered_csv = out_dir / "Monthly_Climatology_2000_2014_Ely_Removed.csv"
    excluded_csv = out_dir / "Excluded_Ely_Records.csv"
    df.to_csv(filtered_csv, index=False)
    ely_rows.to_csv(excluded_csv, index=False)

    results, summary_table = compute_taylor_station_statistics(df)
    summary_rounded = summary_table.copy()
    num_cols = summary_rounded.select_dtypes(include="number").columns
    summary_rounded[num_cols] = summary_rounded[num_cols].round(3)

    pub_table = results[
        [
            "station_name",
            "model",
            "Number_of_monthly_pairs",
            "Correlation",
            "Normalized_SD_ratio",
            "CRMSE_m_s",
            "Normalized_CRMSE",
            "RMSE_m_s",
            "Mean_bias_m_s",
            "Mean_bias_percent",
            "Meets_all_three_criteria",
        ]
    ].copy()

    all_stats_csv = out_dir / "Taylor_Statistics_All_8_Stations_Ely_Removed.csv"
    pub_csv = out_dir / "Taylor_Statistics_Publication_Table.csv"
    summary_csv = out_dir / "Taylor_Model_Summary_Ely_Removed.csv"
    excl_summary_csv = out_dir / "Station_Exclusion_Summary.csv"
    xlsx_path = out_dir / "Taylor_Statistics_Ely_Removed.xlsx"

    results.to_csv(all_stats_csv, index=False)
    pub_table.to_csv(pub_csv, index=False)
    summary_rounded.to_csv(summary_csv, index=False)

    pd.DataFrame(
        {
            "Excluded_station": ["Ely Airport / Yelland Field"],
            "Station_ID": [ELY_STATION_ID],
            "Rows_removed": [len(ely_rows)],
            "Stations_retained": [int(df["station_name"].nunique())],
        }
    ).to_csv(excl_summary_csv, index=False)

    plotted_df = results[results["station_name"].isin(TAYLOR_REPRESENTATIVE_STATIONS)].copy()
    with pd.ExcelWriter(xlsx_path) as writer:
        results.to_excel(writer, sheet_name="All 8 Stations", index=False)
        summary_rounded.to_excel(writer, sheet_name="Model Summary", index=False)
        plotted_df.to_excel(writer, sheet_name="Plotted Stations", index=False)
        ely_rows.to_excel(writer, sheet_name="Excluded Ely Records", index=False)

    fig_paths = plot_paper_style_taylor_diagram(
        results,
        output_stem=out_dir / "Taylor_Diagram_Wind_Speed_Paper_Style",
    )

    update_methods_manifest(
        cfg.log_dir,
        "3.4I-E",
        {
            "Purpose": "Paper-style Taylor diagram (3 representative stations plotted; 8 stations equally weighted in summary)",
            "Period": "2000-2014",
            "Primary_output": fig_paths[0].name,
        },
    )
    return {
        "taylor_png": fig_paths[0],
        "summary_csv": summary_csv,
        "all_8_csv": all_stats_csv,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="Path to YAML config file.")
    args = parser.parse_args()
    run_taylor_diagram_analysis(load_config(args.config))


if __name__ == "__main__":
    main()
