"""Fixed domain constants, station inventories, site coordinates, and grid definitions."""

from __future__ import annotations

from typing import Final

import pandas as pd

# ============================================================================
# 1. NEVADA HADISD SYNOPTIC WEATHER STATIONS (v3.4.3.2025f)
# ============================================================================

HADISD_STATIONS: Final[list[dict[str, object]]] = [
    {
        "station_id": "723860-23169",
        "station_name": "McCarran International Airport",
        "latitude": 36.072,
        "longitude": -115.163,
        "elevation_m": 662.8,
    },
    {
        "station_id": "723870-03160",
        "station_name": "Desert Rock Airport",
        "latitude": 36.621,
        "longitude": -116.028,
        "elevation_m": 984.5,
    },
    {
        "station_id": "724855-23153",
        "station_name": "Tonopah Airport",
        "latitude": 38.050,
        "longitude": -117.091,
        "elevation_m": 1645.7,
    },
    {
        "station_id": "724860-23154",
        "station_name": "Ely Airport / Yelland Field",
        "latitude": 39.295,
        "longitude": -114.847,
        "elevation_m": 1904.9,
    },
    {
        "station_id": "724880-23185",
        "station_name": "Reno/Tahoe International Airport",
        "latitude": 39.508,
        "longitude": -119.768,
        "elevation_m": 1342.5,
    },
    {
        "station_id": "724885-93102",
        "station_name": "Fallon NAS",
        "latitude": 39.417,
        "longitude": -118.717,
        "elevation_m": 1199.1,
    },
    {
        "station_id": "725805-24172",
        "station_name": "Derby Field Airport",
        "latitude": 40.068,
        "longitude": -118.570,
        "elevation_m": 1189.5,
    },
    {
        "station_id": "725825-24121",
        "station_name": "Elko Regional Airport",
        "latitude": 40.824,
        "longitude": -115.786,
        "elevation_m": 1540.5,
    },
    {
        "station_id": "725830-24128",
        "station_name": "Winnemucca Municipal Airport",
        "latitude": 40.902,
        "longitude": -117.808,
        "elevation_m": 1310.6,
    },
    {
        "station_id": "725835-24119",
        "station_name": "Battle Mountain Airport",
        "latitude": 40.612,
        "longitude": -116.892,
        "elevation_m": 1373.1,
    },
]

BATTLE_MOUNTAIN_ID: Final[str] = "725835-24119"
ELY_STATION_ID: Final[str] = "724860-23154"
DESERT_ROCK_ID: Final[str] = "723870-03160"

# Three geographically representative stations displayed on the Taylor diagram
TAYLOR_REPRESENTATIVE_STATIONS: Final[list[str]] = [
    "McCarran International Airport",  # Southern Nevada
    "Tonopah Airport",                 # Central Nevada
    "Winnemucca Municipal Airport",    # Northern Nevada
]

TAYLOR_STATION_COLORS: Final[dict[str, str]] = {
    "McCarran International Airport": "#3066BE",
    "Tonopah Airport": "#E63946",
    "Winnemucca Municipal Airport": "#2A9D3F",
}

# ============================================================================
# 2. TWENTY PROPOSED NEVADA WIND-FARM STUDY LOCATIONS (Location_ID, Lon, Lat)
# ============================================================================

PROPOSED_WIND_FARM_LOCATIONS: Final[list[tuple[int, float, float]]] = [
    (1, -114.83, 35.50),
    (2, -114.98, 35.54),
    (3, -114.76, 36.01),
    (4, -115.86, 39.47),
    (5, -114.58, 35.23),
    (6, -115.04, 35.54),
    (7, -116.00, 36.51),
    (8, -114.80, 36.28),
    (9, -115.84, 39.50),
    (10, -119.86, 41.84),
    (11, -114.71, 41.25),
    (12, -115.69, 41.12),
    (13, -117.60, 40.95),
    (14, -119.96, 39.82),
    (15, -114.78, 35.38),
    (16, -116.14, 37.28),
    (17, -119.79, 41.90),
    (18, -119.18, 39.70),
    (19, -117.72, 41.31),
    (20, -114.86, 36.68),
]

# ============================================================================
# 3. NATIVE NEX-GDDP-CMIP6 GRID & MODEL SPECIFICATIONS
# ============================================================================

NEX_CRS: Final[str] = "EPSG:4326"
NEX_RES_DEG: Final[float] = 0.25
NEX_ORIGIN_X: Final[float] = -180.0
NEX_ORIGIN_Y: Final[float] = 90.0
NEX_GEE_TRANSFORM: Final[list[float]] = [0.25, 0.0, -180.0, 0.0, -0.25, 90.0]

INDIVIDUAL_MODELS: Final[list[str]] = ["CanESM5", "GFDL-ESM4", "BCC-CSM2-MR"]
ALL_DATASETS: Final[list[str]] = ["CanESM5", "GFDL-ESM4", "BCC-CSM2-MR", "MME"]

EVAL_QUANTILES: Final[list[float]] = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]

FUTURE_PANELS: Final[list[tuple[str, str, str, str]]] = [
    ("SSP245_2020_2039", "ssp245", "2020_2039", "SSP2-4.5, 2020-2039"),
    ("SSP585_2020_2039", "ssp585", "2020_2039", "SSP5-8.5, 2020-2039"),
    ("SSP245_2050_2069", "ssp245", "2050_2069", "SSP2-4.5, 2050-2069"),
    ("SSP585_2050_2069", "ssp585", "2050_2069", "SSP5-8.5, 2050-2069"),
]


def get_stations_dataframe() -> pd.DataFrame:
    """Return a clean copy of the 10-station HadISD metadata table."""
    return pd.DataFrame(HADISD_STATIONS)


def get_proposed_locations_dataframe() -> pd.DataFrame:
    """Return the 20 proposed Nevada wind-farm locations as a DataFrame."""
    return pd.DataFrame(
        PROPOSED_WIND_FARM_LOCATIONS,
        columns=["Location_ID", "Longitude", "Latitude"],
    )


def month_to_season(month: int) -> str:
    """Map integer calendar month (1-12) to meteorological season."""
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"
