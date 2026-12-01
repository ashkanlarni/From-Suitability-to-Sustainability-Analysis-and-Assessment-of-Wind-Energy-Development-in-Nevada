"""End-to-end mathematical, numerical-parity, and pipeline-schema verification suite.

Runs completely offline using standard `unittest` (`python3 -m unittest discover -s tests`).
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gamma

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from nevada_wind_cmip6.config import PipelineConfig
from nevada_wind_cmip6.constants import (
    ALL_DATASETS,
    BATTLE_MOUNTAIN_ID,
    ELY_STATION_ID,
    HADISD_STATIONS,
    PROPOSED_WIND_FARM_LOCATIONS,
)
from nevada_wind_cmip6.shear import (
    compute_wind_shear_alpha,
    extrapolate_wind_power_law,
)
from nevada_wind_cmip6.spatial import (
    apply_multiplicative_delta_ratio,
    classify_wind_speed_80m,
    compute_common_mask_mme_ratio,
    compute_future_suitability_arrays,
    crop_era5_to_nex_extent,
    extract_grid_cell_or_3x3,
    snap_bounds_to_nex_grid,
)
from nevada_wind_cmip6.stats import compute_taylor_station_statistics
from nevada_wind_cmip6.weibull_qm import fit_weibull_mom, transform_weibull_qm

import s02_hadisd_download_qc
import s04_pair_and_validate_10m
import s05_extrapolate_80m
import s06_weibull_qm_historical
import s07_independent_holdout_validation
import s08_taylor_diagram


class TestMathematicalCorrectnessAndParity(unittest.TestCase):
    """Verify exact equivalence with original formulas plus bug fixes."""

    def test_station_and_location_counts(self) -> None:
        self.assertEqual(len(HADISD_STATIONS), 10)
        self.assertEqual(len(PROPOSED_WIND_FARM_LOCATIONS), 20)

    def test_wind_shear_power_law_and_bounds(self) -> None:
        v10 = np.array([3.5, 5.0, 0.0], dtype=np.float64)
        v100 = np.array([5.2, 7.0, 4.0], dtype=np.float64)
        alpha = compute_wind_shear_alpha(v10, v100, 10.0, 100.0)
        self.assertTrue(np.isnan(alpha[2]))

        v80 = extrapolate_wind_power_law(v10[:2], alpha[:2], 10.0, 80.0)
        self.assertTrue(np.all((v80 > v10[:2]) & (v80 < v100[:2])))

        # Verify exact recovery at z_target = 100 m
        v100_rec = extrapolate_wind_power_law(v10[:2], alpha[:2], 10.0, 100.0)
        np.testing.assert_allclose(v100_rec, v100[:2], rtol=1e-13)

    def test_weibull_mom_and_qm_parity_plus_tail_fix(self) -> None:
        rng = np.random.default_rng(42)
        obs = rng.weibull(2.1, size=600) * 6.2
        mod = rng.weibull(1.8, size=600) * 4.7

        o_fit = fit_weibull_mom(obs)
        m_fit = fit_weibull_mom(mod)

        # Direct comparison against original inline formula from Step_3_4I_B
        expected_k = (np.mean(obs) / np.std(obs, ddof=1)) ** 1.086
        expected_c = np.mean(obs) / gamma(1.0 + 1.0 / expected_k)
        self.assertAlmostEqual(float(o_fit["weibull_k"]), float(expected_k), places=14)
        self.assertAlmostEqual(float(o_fit["weibull_c_m_s"]), float(expected_c), places=14)

        # Bit-for-bit parity with original Step_3_4I_B (`cdf_eps=1e-12, clip_lower_bound=False`)
        raw_cdf = np.clip(1.0 - np.exp(-((mod / m_fit["weibull_c_m_s"]) ** m_fit["weibull_k"])), 0.0, 1.0 - 1e-12)
        orig_corr = o_fit["weibull_c_m_s"] * ((-np.log(1.0 - raw_cdf)) ** (1.0 / o_fit["weibull_k"]))
        our_corr = transform_weibull_qm(
            mod,
            m_fit["weibull_k"],
            m_fit["weibull_c_m_s"],
            o_fit["weibull_k"],
            o_fit["weibull_c_m_s"],
            mode="cdf_clip",
            cdf_eps=1e-12,
            clip_lower_bound=False,
        )
        np.testing.assert_allclose(our_corr, orig_corr, rtol=0, atol=1e-15)

        # On normal wind speeds, `cdf_clip` and `exact` agree to ~1e-12; on extreme gusts (35 m/s),
        # `exact` avoids the artificial `1 - 1e-12` ceiling saturation.
        normal_exact = transform_weibull_qm(
            mod,
            m_fit["weibull_k"],
            m_fit["weibull_c_m_s"],
            o_fit["weibull_k"],
            o_fit["weibull_c_m_s"],
            mode="exact",
        )
        np.testing.assert_allclose(our_corr, normal_exact, rtol=1e-9, atol=1e-9)

        extreme_gust = np.array([38.0])
        clipped_val = transform_weibull_qm(extreme_gust, 2.2, 5.0, 2.0, 6.0, mode="cdf_clip", cdf_eps=1e-10)
        exact_val = transform_weibull_qm(extreme_gust, 2.2, 5.0, 2.0, 6.0, mode="exact")
        self.assertGreater(float(exact_val[0]), float(clipped_val[0]) + 5.0)

    def test_taylor_cosine_law_exactness(self) -> None:
        months = np.arange(1, 13)
        df = pd.DataFrame(
            {
                "station_id": ["723860-23169"] * 12,
                "station_name": ["McCarran International Airport"] * 12,
                "model": ["MME"] * 12,
                "month": months,
                "observed_validation_mean_m_s": 5.0 + 1.2 * np.sin(months * np.pi / 6.0),
                "corrected_validation_mean_m_s": 5.1 + 1.1 * np.sin(months * np.pi / 6.0 + 0.15),
            }
        )
        results, _ = compute_taylor_station_statistics(df)
        row = results.iloc[0]
        lhs = row["Normalized_CRMSE"] ** 2
        rhs = 1.0 + row["Normalized_SD_ratio"] ** 2 - 2.0 * row["Normalized_SD_ratio"] * row["Correlation"]
        self.assertAlmostEqual(lhs, rhs, places=13)

    def test_common_mask_mme_fixes_step35a_zero_edge_bug(self) -> None:
        # Simulate 3 GCM ratio rasters where outer ring has 0.0 / NaN artifacts in one model
        m1 = np.ones((4, 4), dtype=np.float64) * 0.98
        m2 = np.ones((4, 4), dtype=np.float64) * 1.01
        m3 = np.ones((4, 4), dtype=np.float64) * 0.99
        m1[0, :] = 0.0       # Buggy zero-filled edge as in original Step 3.5A GEE MME export
        m2[:, -1] = np.nan   # Missing column in model 2

        mme, mask, stats = compute_common_mask_mme_ratio({"CanESM5": m1, "BCC-CSM2-MR": m2, "GFDL-ESM4": m3})
        self.assertEqual(stats["common_valid_pixels"], 9)
        self.assertAlmostEqual(float(stats["MME_ratio_mean"]), (0.98 + 1.01 + 0.99) / 3.0, places=6)
        self.assertTrue(np.all(np.isnan(mme[~mask])))

    def test_nex_grid_snap_and_crop_safety(self) -> None:
        l, b, r, t, w, h = snap_bounds_to_nex_grid(-120.05, 35.02, -114.01, 42.00)
        self.assertEqual((l, b, r, t, w, h), (-120.25, 35.0, -114.0, 42.0, 25, 28))

        arr = np.ones((5, 5), dtype=np.float32)
        arr[:, -1] = np.nan
        arr[-1, :] = np.nan
        cropped = crop_era5_to_nex_extent(arr, 4, 4)
        self.assertEqual(cropped.shape, (4, 4))

        arr_bad = arr.copy()
        arr_bad[0, -1] = 0.18
        with self.assertRaises(ValueError):
            crop_era5_to_nex_extent(arr_bad, 4, 4)

    def test_suitability_invariance_and_restriction_and_3x3(self) -> None:
        cur_wind = np.array([[6.2, 5.8], [5.2, 7.4]], dtype=np.float32)
        cur_cls = classify_wind_speed_80m(cur_wind).astype(np.float32)
        non_wind = np.array([[180.0, 210.0], [260.0, 190.0]], dtype=np.float32)
        cur_suit = non_wind + cur_cls * 51.0

        # Identical wind -> identical suitability value
        fut_val_same, _ = compute_future_suitability_arrays(cur_suit, cur_cls, cur_wind)
        np.testing.assert_allclose(fut_val_same, cur_suit, rtol=1e-6)

        # Wind dropping below 5.0 m/s -> restricted (class 0, value NaN)
        fut_wind_drop = np.array([[4.8, 5.8], [5.2, 7.4]], dtype=np.float32)
        fut_val_drop, fut_idx_drop = compute_future_suitability_arrays(cur_suit, cur_cls, fut_wind_drop)
        self.assertTrue(np.isnan(fut_val_drop[0, 0]))
        self.assertEqual(int(fut_idx_drop[0, 0]), 0)

        # 3x3 fallback test when center pixel is masked
        grid = np.array([[6.0, 6.0, 6.0], [6.0, np.nan, 6.0], [6.0, 6.0, 6.0]], dtype=np.float64)
        valid = np.isfinite(grid)
        res_cont = extract_grid_cell_or_3x3(grid, valid, 1, 1, allow_3x3_fallback=True)
        self.assertEqual(res_cont["method"], "3x3_neighbor_mean")
        self.assertAlmostEqual(float(res_cont["value"]), 6.0)

        res_cat = extract_grid_cell_or_3x3(grid, valid, 1, 1, allow_3x3_fallback=False)
        self.assertEqual(res_cat["method"], "nodata")
        self.assertTrue(np.isnan(float(res_cat["value"])))

        # Delta projection test
        fut_arr, delta_stats = apply_multiplicative_delta_ratio(
            cur_wind, np.ones_like(cur_wind, dtype=bool), np.full_like(cur_wind, 0.97)
        )
        self.assertAlmostEqual(float(delta_stats["mean_relative_change_percent"]), -3.0, places=4)
        self.assertEqual(fut_arr.shape, cur_wind.shape)


class TestEndToEndStationValidationPipeline(unittest.TestCase):
    """Run Stages s02 -> s04 -> s05 -> s06 -> s07 -> s08 end-to-end on synthetic 10-station data."""

    def test_end_to_end_stages_s02_through_s08(self) -> None:
        rng = np.random.default_rng(2026)
        with tempfile.TemporaryDirectory() as tmp:
            project_dir = Path(tmp) / "nevada_project"
            cfg = PipelineConfig(
                project_dir=project_dir,
                suitability_dir=project_dir,
                eval_start_date="1998-01-01",
                eval_end_date="2001-12-31",
                calibration_start_year=1998,
                calibration_end_year=1999,
                validation_start_year=2000,
                validation_end_year=2001,
            )
            cfg.ensure_dirs()

            dates = pd.date_range(cfg.eval_start_date, cfg.eval_end_date, freq="D")
            doy = dates.dayofyear.to_numpy()
            seasonal = 4.2 + 1.1 * np.sin(2.0 * np.pi * doy / 365.25)

            nex_rows_by_model: dict[str, list[pd.DataFrame]] = {m: [] for m in cfg.models}

            for idx, st in enumerate(HADISD_STATIONS):
                sid = str(st["station_id"])
                sname = str(st["station_name"])
                obs_wind = np.maximum(0.4, seasonal + 0.3 * idx + rng.normal(0.0, 0.7, size=len(dates)))
                obs_cnt = np.full(len(dates), 24, dtype=int)

                # Mimic Battle Mountain sparse 2000-2001 coverage (only January valid -> <12 months)
                if sid == BATTLE_MOUNTAIN_ID:
                    sparse_mask = (dates.year >= 2000) & (dates.month > 1)
                    obs_cnt[sparse_mask] = 2

                pd.DataFrame(
                    {
                        "date": dates.strftime("%Y-%m-%d"),
                        "wind_speed_mean_m_s": obs_wind,
                        "valid_observations": obs_cnt,
                    }
                ).to_csv(cfg.hadisd_daily_dir / f"{sid}_HadISD_Daily_Wind_1980_2014.csv", index=False)

                for m_idx, model in enumerate(cfg.models):
                    # Mimic biased raw NEX wind
                    if sid == ELY_STATION_ID:
                        mod_wind = np.maximum(0.4, 4.5 - 0.5 * np.sin(2.0 * np.pi * doy / 365.25) + rng.normal(0.0, 0.8, size=len(dates)))
                    else:
                        mod_wind = np.maximum(0.4, 0.85 * obs_wind + 0.4 * (m_idx + 1) + rng.normal(0.0, 0.35, size=len(dates)))

                    nex_rows_by_model[model].append(
                        pd.DataFrame(
                            {
                                "station_id": sid,
                                "station_name": sname,
                                "date": dates.strftime("%Y-%m-%d"),
                                "model": model,
                                "scenario": "historical",
                                "nex_pixel_latitude": float(st["latitude"]),
                                "nex_pixel_longitude": float(st["longitude"]),
                                "nex_sfcWind_m_s": mod_wind,
                                "nex_image_id": "synthetic",
                            }
                        )
                    )

            for model, fname in s04_pair_and_validate_10m.RAW_MODEL_CSVS.items():
                pd.concat(nex_rows_by_model[model], ignore_index=True).to_csv(
                    cfg.nex_raw_export_dir / fname, index=False
                )

            # Stage s02
            out_s02 = s02_hadisd_download_qc.finalize_hadisd_database(cfg, download_missing=False)
            self.assertTrue(out_s02["master_daily"].is_file())

            # Stage s04
            out_s04 = s04_pair_and_validate_10m.pair_and_validate_10m(cfg)
            self.assertTrue(out_s04["mme_daily_10m"].is_file())

            # Stage s05 (using synthetic ERA5 alpha table)
            alpha_df = pd.DataFrame(
                [
                    {
                        "station_id": s["station_id"],
                        "station_name": s["station_name"],
                        "latitude": s["latitude"],
                        "longitude": s["longitude"],
                        "elevation_m": s["elevation_m"],
                        "alpha": 0.145,
                    }
                    for s in HADISD_STATIONS
                ]
            )
            out_s05 = s05_extrapolate_80m.prepare_80m_station_database(cfg, precomputed_alpha_df=alpha_df)
            self.assertTrue(out_s05["database_80m"].is_file())

            # Stage s06
            out_s06 = s06_weibull_qm_historical.run_historical_weibull_qm(cfg)
            clim_sum = pd.read_csv(out_s06["clim_summary"])
            self.assertEqual(set(clim_sum["model"]), set(ALL_DATASETS))
            # Verify Weibull QM strongly reduced absolute bias across stations
            self.assertTrue((clim_sum["absolute_MBE_reduction_percent"] > 50.0).all())

            # Stage s07 (both 9-station legacy and 8-station Ely-removed final outputs)
            out_s07 = s07_independent_holdout_validation.run_independent_holdout_validation(cfg)
            self.assertTrue(out_s07["results_8_xlsx"].is_file())
            val_8 = pd.read_csv(out_s07["val_monthly_8"])
            self.assertEqual(val_8["station_id"].nunique(), 8)
            self.assertFalse(val_8["station_id"].isin([BATTLE_MOUNTAIN_ID, ELY_STATION_ID]).any())

            # Stage s08 (Taylor diagram + 8-station summary)
            out_s08 = s08_taylor_diagram.run_taylor_diagram_analysis(cfg)
            self.assertTrue(out_s08["taylor_png"].is_file())
            taylor_sum = pd.read_csv(out_s08["summary_csv"])
            self.assertTrue((taylor_sum["Number_of_stations"] == 8).all())

            # Manifest integrity check
            manifest = pd.read_csv(cfg.log_dir / "MASTER_Nevada_Wind_CMIP6_Methods_Manifest.csv")
            self.assertGreaterEqual(len(manifest), 5)


if __name__ == "__main__":
    unittest.main()
