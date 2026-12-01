"""Publication-quality figures: climatology, QM error bars, Taylor diagram, and 4-panel wind maps."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .constants import (
    FUTURE_PANELS,
    TAYLOR_REPRESENTATIVE_STATIONS,
    TAYLOR_STATION_COLORS,
)


def plot_monthly_climatology_comparison(
    statewide_monthly: pd.DataFrame,
    output_png: Path,
    obs_col: str,
    series_cols: dict[str, str],
    title: str,
    ylabel: str = "Wind Speed (m/s)",
) -> Path:
    """Plot 12-month Nevada observed vs modeled climatology curves."""
    output_png.parent.mkdir(parents=True, exist_ok=True)
    df = statewide_monthly.sort_values("month")
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(df["month"], df[obs_col], color="black", linewidth=2.2, marker="o", label="HadISD Observed")
    for label, col in series_cols.items():
        ax.plot(df["month"], df[col], linewidth=1.7, marker="o", label=label)

    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Calendar Month", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_png


def plot_before_after_station_bars(
    station_metrics: pd.DataFrame,
    raw_col: str,
    corrected_col: str,
    ylabel: str,
    title: str,
    output_png: Path,
    model_filter: str = "MME",
) -> Path:
    """Plot side-by-side station bar chart comparing raw vs Weibull-QM corrected metrics."""
    output_png.parent.mkdir(parents=True, exist_ok=True)
    sub = station_metrics[station_metrics["model"] == model_filter].sort_values("station_id")
    x = np.arange(len(sub))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    ax.bar(x - width / 2, sub[raw_col], width, label=f"Raw {model_filter}")
    ax.bar(x + width / 2, sub[corrected_col], width, label=f"Weibull-QM {model_filter}")
    ax.axhline(0.0, color="black", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(sub["station_name"], rotation=35, ha="right", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_png


def plot_paper_style_taylor_diagram(
    taylor_results: pd.DataFrame,
    output_stem: Path,
    representative_stations: Sequence[str] = TAYLOR_REPRESENTATIVE_STATIONS,
    station_colors: dict[str, str] = TAYLOR_STATION_COLORS,
) -> list[Path]:
    """Create the first-quadrant polar Taylor diagram following Ogunrinde et al. (PNG, PDF, SVG)."""
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    plot_df = taylor_results[taylor_results["station_name"].isin(representative_stations)].copy()
    if plot_df.empty:
        raise ValueError("No representative stations present in `taylor_results`.")

    model_markers = {
        "BCC-CSM2-MR": "o",
        "CanESM5": "s",
        "GFDL-ESM4": "^",
        "MME": "*",
    }

    rmax = max(1.35, float(np.ceil(plot_df["Normalized_SD_ratio"].max() * 10.0) / 10.0 + 0.1))
    fig = plt.figure(figsize=(8.8, 7.6))
    ax = fig.add_subplot(111, polar=True)
    ax.set_thetamin(0.0)
    ax.set_thetamax(90.0)
    ax.set_ylim(0.0, rmax)

    corr_ticks = [0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0]
    theta_ticks = np.degrees(np.arccos(corr_ticks))
    ax.set_thetagrids(theta_ticks, labels=[f"{c:g}" for c in corr_ticks], fontsize=9.5)
    ax.text(
        np.radians(45.0),
        rmax * 1.11,
        "Correlation Coefficient",
        rotation=-45,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
    )

    # Reference arc (Normalized SD = 1.0) and observed reference point
    theta_fine = np.linspace(0.0, np.pi / 2.0, 300)
    ax.plot(theta_fine, np.ones_like(theta_fine), "k--", linewidth=1.1, alpha=0.8)
    ax.plot([0.0], [1.0], marker="D", color="black", markersize=8, zorder=6, clip_on=False)

    # Centered RMSE contours around (theta=0, r=1)
    rs, ts = np.meshgrid(np.linspace(0.0, rmax, 200), np.linspace(0.0, np.pi / 2.0, 200))
    crmse_grid = np.sqrt(1.0 + rs**2 - 2.0 * rs * np.cos(ts))
    cs = ax.contour(
        ts,
        rs,
        crmse_grid,
        levels=[0.25, 0.5, 0.75, 1.0],
        colors="0.55",
        linestyles=":",
        linewidths=0.9,
    )
    ax.clabel(cs, inline=True, fontsize=8, fmt="CRMSE=%.2f")

    for _, row in plot_df.iterrows():
        corr = float(np.clip(row["Correlation"], 0.0, 1.0))
        theta = float(np.arccos(corr))
        radius = float(row["Normalized_SD_ratio"])
        model = str(row["model"])
        station = str(row["station_name"])
        color = station_colors.get(station, "#333333")
        marker = model_markers.get(model, "o")
        size = 125 if model == "MME" else 75
        ax.scatter(
            [theta],
            [radius],
            s=size,
            marker=marker,
            facecolor=color,
            edgecolor="black" if model == "MME" else color,
            linewidth=0.8,
            zorder=5,
        )

    ax.set_xlabel("Normalized Standard Deviation", fontsize=11, labelpad=18)
    ax.set_title(
        "Taylor Diagram — Independent Validation (2000–2014, 80 m Weibull QM)",
        fontsize=12.5,
        fontweight="bold",
        pad=24,
    )

    station_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=station_colors[s],
            markeredgecolor=station_colors[s],
            markersize=7,
            label=s.replace(" International Airport", "").replace(" Municipal Airport", "").replace(" Airport", ""),
        )
        for s in representative_stations
        if s in station_colors
    ]
    model_handles = [
        Line2D(
            [0],
            [0],
            marker=m,
            linestyle="None",
            markerfacecolor="0.35",
            markeredgecolor="black",
            markersize=8 if mod == "MME" else 6.5,
            label=mod,
        )
        for mod, m in model_markers.items()
    ]

    leg1 = ax.legend(handles=station_handles, title="Stations", loc="upper right", bbox_to_anchor=(1.24, 1.02))
    ax.add_artist(leg1)
    ax.legend(handles=model_handles, title="CMIP6 Simulations", loc="upper right", bbox_to_anchor=(1.24, 0.72))

    saved: list[Path] = []
    for ext in (".png", ".pdf", ".svg"):
        out_path = output_stem.with_suffix(ext)
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
        saved.append(out_path)
    plt.close(fig)
    return saved


def plot_four_future_windspeed_maps(
    raster_paths: dict[str, Path],
    boundary_shp: Path,
    output_png: Path,
) -> tuple[Path, Path]:
    """Create the final 2x2 publication figure of projected 80-m wind speed in Nevada (Step 3.5B-C-R3)."""
    import geopandas as gpd
    import rasterio
    from rasterio.mask import mask

    output_png.parent.mkdir(parents=True, exist_ok=True)
    output_pdf = output_png.with_suffix(".pdf")

    states = gpd.read_file(boundary_shp)
    nevada = states
    for field in ("NAME", "STATE_NAME", "STUSPS", "STATE"):
        if field in states.columns:
            sel = states[states[field].astype(str).str.strip().str.lower().isin(("nevada", "nv"))]
            if not sel.empty:
                nevada = sel.copy()
                break

    datasets = []
    valid_arrays = []
    for key, _, _, _ in FUTURE_PANELS:
        rpath = raster_paths[key]
        with rasterio.open(rpath) as src:
            bound_proj = nevada.to_crs(src.crs)
            clipped, transform = mask(src, bound_proj.geometry, crop=True, filled=False)
            band = clipped[0].astype("float64")
            data = band.filled(np.nan) if np.ma.isMaskedArray(band) else band
            if src.nodata is not None:
                data[data == src.nodata] = np.nan
            data[~np.isfinite(data)] = np.nan
            west, south, east, north = rasterio.transform.array_bounds(data.shape[0], data.shape[1], transform)
            datasets.append((data, [west, east, south, north], bound_proj))
            valid_arrays.append(data[np.isfinite(data)])

    if any(v.size == 0 for v in valid_arrays):
        raise ValueError("At least one future raster contains zero valid pixels inside Nevada.")

    all_values = np.concatenate(valid_arrays)
    vmin = float(np.nanpercentile(all_values, 1))
    vmax = float(np.nanpercentile(all_values, 99))

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 11.5))
    fig.suptitle("Projected 80 m Wind Speed in Nevada", fontsize=20, fontweight="bold", y=0.965)

    image_artist = None
    for idx, (ax, panel, ds) in enumerate(zip(axes.flat, FUTURE_PANELS, datasets)):
        _, _, _, title = panel
        data, extent, bound_proj = ds
        image_artist = ax.imshow(
            data,
            extent=extent,
            origin="upper",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )
        bound_proj.boundary.plot(ax=ax, color="black", linewidth=1.1, zorder=3)
        ax.set_title(title, fontsize=14, fontweight="bold", pad=9)
        ax.set_aspect("equal")
        ax.grid(color="0.85", linestyle="--", linewidth=0.5, alpha=0.6)

        row, col = divmod(idx, 2)
        if row == 1:
            ax.set_xlabel("Longitude", fontsize=11)
        else:
            ax.tick_params(labelbottom=False)
        if col == 0:
            ax.set_ylabel("Latitude", fontsize=11)
        else:
            ax.tick_params(labelleft=False)

    fig.subplots_adjust(left=0.08, right=0.97, top=0.91, bottom=0.13, wspace=0.08, hspace=0.14)
    cbar_ax = fig.add_axes([0.18, 0.065, 0.64, 0.025])
    cbar = fig.colorbar(image_artist, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("Mean wind speed at 80 m (m/s)", fontsize=12, labelpad=7)

    fig.savefig(output_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(output_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output_png, output_pdf
