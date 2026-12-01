"""Core Random Forest surrogate training, SHAP attribution, plotting, and Excel export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as OpenpyxlImage
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

NODATA_SENTINELS: Final[list[object]] = [
    -9999,
    -999,
    9999,
    99999,
    "NoData",
    "NODATA",
    "nodata",
]

RF_DEFAULT_PARAMS: Final[dict[str, object]] = {
    "n_estimators": 500,
    "max_depth": 10,
    "min_samples_split": 5,
    "min_samples_leaf": 3,
    "max_features": "sqrt",
    "bootstrap": True,
    "oob_score": True,
    "random_state": 42,
    "n_jobs": -1,
}


@dataclass(frozen=True)
class ShapAnalysisArtifacts:
    """Container holding all fitted objects and output DataFrames for SHAP sensitivity analysis."""

    cleaned_data: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    rf_model: RandomForestRegressor
    model_metrics: pd.DataFrame
    prediction_results: pd.DataFrame
    global_shap_importance: pd.DataFrame
    local_shap_table: pd.DataFrame
    shap_values_df: pd.DataFrame
    shap_values: np.ndarray
    base_value: float


def load_and_clean_suitability_data(
    excel_path: str | Path,
    target_column: str = "Suitability",
    drop_duplicates: bool = False,
) -> pd.DataFrame:
    """Load GIS suitability table, strip sentinel NoData markers, and drop incomplete rows."""
    path = Path(excel_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input workbook not found: {path}")

    df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.replace(NODATA_SENTINELS, np.nan).dropna().copy()

    if drop_duplicates:
        df = df.drop_duplicates().copy()

    if target_column not in df.columns:
        raise ValueError(
            f"Target column {target_column!r} missing from workbook columns: {list(df.columns)}"
        )

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if df.empty:
        raise ValueError("Cleaned dataset is empty after removing missing/NoData rows.")
    return df


def run_rf_shap_analysis(
    excel_path: str | Path,
    target_column: str = "Suitability",
    test_size: float = 0.20,
    random_state: int = 42,
    cv_folds: int = 5,
    drop_duplicates: bool = False,
    rf_params: dict[str, object] | None = None,
) -> ShapAnalysisArtifacts:
    """Train the Random Forest surrogate and compute global & local TreeSHAP attributions."""
    df = load_and_clean_suitability_data(
        excel_path=excel_path,
        target_column=target_column,
        drop_duplicates=drop_duplicates,
    )

    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    params = dict(RF_DEFAULT_PARAMS)
    params["random_state"] = random_state
    if rf_params:
        params.update(rf_params)

    rf_model = RandomForestRegressor(**params)
    rf_model.fit(X_train, y_train)

    y_train_pred = rf_model.predict(X_train)
    y_test_pred = rf_model.predict(X_test)

    train_r2 = float(r2_score(y_train, y_train_pred))
    test_r2 = float(r2_score(y_test, y_test_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
    mae = float(mean_absolute_error(y_test, y_test_pred))
    oob_r2 = float(rf_model.oob_score_)

    # Contiguous 5-fold CV (`cv=5`, matching original Colab run) + shuffled 5-fold CV reference
    cv_scores = cross_val_score(
        rf_model,
        X,
        y,
        cv=cv_folds,
        scoring="r2",
        n_jobs=params.get("n_jobs", -1),
    )
    shuffled_kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    cv_shuffled = cross_val_score(
        rf_model,
        X,
        y,
        cv=shuffled_kf,
        scoring="r2",
        n_jobs=params.get("n_jobs", -1),
    )

    explainer = shap.TreeExplainer(rf_model)
    shap_values = np.asarray(explainer.shap_values(X_test), dtype=np.float64)
    base_value = float(np.asarray(explainer.expected_value).ravel()[0])

    # Verify exact TreeSHAP additivity: E[f(X)] + sum_j phi_j == f(x)
    reconstructed = base_value + shap_values.sum(axis=1)
    max_additivity_err = float(np.max(np.abs(reconstructed - y_test_pred)))
    if max_additivity_err > 1.0e-9:
        raise RuntimeError(
            f"TreeSHAP additivity check failed: max |base + sum(SHAP) - pred| = {max_additivity_err:.3e}"
        )

    shap_values_df = pd.DataFrame(
        shap_values,
        columns=X_test.columns,
        index=X_test.index,
    )

    global_shap_importance = (
        pd.DataFrame(
            {
                "Criterion": list(X_test.columns),
                "Mean_Absolute_SHAP_Value": np.abs(shap_values).mean(axis=0),
            }
        )
        .sort_values(by="Mean_Absolute_SHAP_Value", ascending=False)
        .reset_index(drop=True)
    )
    global_shap_importance["Rank"] = np.arange(1, len(global_shap_importance) + 1, dtype=int)

    residuals = y_test.to_numpy(dtype=np.float64) - y_test_pred

    local_shap_table = X_test.copy()
    local_shap_table["Observed_Suitability"] = y_test.to_numpy(dtype=np.float64)
    local_shap_table["Predicted_Suitability"] = y_test_pred
    local_shap_table["Residual"] = residuals
    for col in X_test.columns:
        local_shap_table[f"SHAP_{col}"] = shap_values_df[col].to_numpy(dtype=np.float64)
    local_shap_table["Base_Value"] = np.full(len(local_shap_table), base_value, dtype=np.float64)

    prediction_results = pd.DataFrame(
        {
            "Observed_Suitability": y_test.to_numpy(dtype=np.float64),
            "Predicted_Suitability": y_test_pred,
            "Residual": residuals,
        }
    )

    model_metrics = pd.DataFrame(
        {
            "Metric": [
                "Training R2",
                "Testing R2",
                "RMSE",
                "MAE",
                "Out-of-bag R2",
                "Mean CV R2",
                "CV R2 Standard Deviation",
                "Shuffled 5-Fold CV R2 Mean",
                "Shuffled 5-Fold CV R2 Std",
            ],
            "Value": [
                train_r2,
                test_r2,
                rmse,
                mae,
                oob_r2,
                float(cv_scores.mean()),
                float(cv_scores.std()),
                float(cv_shuffled.mean()),
                float(cv_shuffled.std()),
            ],
        }
    )

    return ShapAnalysisArtifacts(
        cleaned_data=df,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        rf_model=rf_model,
        model_metrics=model_metrics,
        prediction_results=prediction_results,
        global_shap_importance=global_shap_importance,
        local_shap_table=local_shap_table,
        shap_values_df=shap_values_df,
        shap_values=shap_values,
        base_value=base_value,
    )


def save_shap_figures(
    artifacts: ShapAnalysisArtifacts,
    figure_dir: str | Path,
    dpi: int = 300,
) -> dict[str, object]:
    """Render global beeswarm, global bar, and per-criterion SHAP dependence PNGs cleanly."""
    out_dir = Path(figure_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.close("all")

    summary_plot_path = out_dir / "SHAP_Global_Summary_Plot.png"
    plt.figure(figsize=(8.5, 5.5))
    shap.summary_plot(
        artifacts.shap_values,
        artifacts.X_test,
        show=False,
    )
    plt.title("SHAP Summary Plot - Global Sensitivity")
    plt.tight_layout()
    plt.savefig(summary_plot_path, dpi=dpi, bbox_inches="tight")
    plt.close("all")

    bar_plot_path = out_dir / "SHAP_Global_Bar_Plot.png"
    plt.figure(figsize=(8.5, 5.5))
    shap.summary_plot(
        artifacts.shap_values,
        artifacts.X_test,
        plot_type="bar",
        show=False,
    )
    plt.title("Mean Absolute SHAP Values - Global Sensitivity")
    plt.tight_layout()
    plt.savefig(bar_plot_path, dpi=dpi, bbox_inches="tight")
    plt.close("all")

    dependence_plot_paths: list[tuple[str, Path]] = []
    for feature in artifacts.X_test.columns:
        dep_path = out_dir / f"SHAP_Dependence_{feature}.png"
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        shap.dependence_plot(
            feature,
            artifacts.shap_values,
            artifacts.X_test,
            ax=ax,
            show=False,
        )
        ax.set_title(f"SHAP Dependence Plot - {feature}")
        fig.tight_layout()
        fig.savefig(dep_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        dependence_plot_paths.append((str(feature), dep_path))

    plt.close("all")
    return {
        "summary_plot": summary_plot_path,
        "bar_plot": bar_plot_path,
        "dependence_plots": dependence_plot_paths,
    }


def export_results_workbook(
    artifacts: ShapAnalysisArtifacts,
    output_excel_path: str | Path,
    summary_plot_path: str | Path | None = None,
    bar_plot_path: str | Path | None = None,
    dependence_plot_paths: Sequence[tuple[str, str | Path]] | None = None,
) -> Path:
    """Write all 6 SHAP result sheets and optionally embed global & dependence PNGs."""
    excel_path = Path(output_excel_path)
    excel_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        artifacts.cleaned_data.to_excel(writer, sheet_name="Cleaned_Data", index=False)
        artifacts.model_metrics.to_excel(writer, sheet_name="Model_Metrics", index=False)
        artifacts.prediction_results.to_excel(writer, sheet_name="Predictions", index=False)
        artifacts.global_shap_importance.to_excel(writer, sheet_name="Global_SHAP_Ranking", index=False)
        artifacts.local_shap_table.to_excel(writer, sheet_name="Local_SHAP_Values", index=False)
        artifacts.shap_values_df.to_excel(writer, sheet_name="SHAP_Only_Values", index=False)

    if summary_plot_path or bar_plot_path or dependence_plot_paths:
        wb = load_workbook(excel_path)

        if summary_plot_path or bar_plot_path:
            ws_global = (
                wb["SHAP_Global_Figures"]
                if "SHAP_Global_Figures" in wb.sheetnames
                else wb.create_sheet("SHAP_Global_Figures")
            )
            if summary_plot_path:
                ws_global["A1"] = "SHAP Summary Plot - Global Sensitivity"
                img1 = OpenpyxlImage(str(summary_plot_path))
                img1.width = 800
                img1.height = 600
                ws_global.add_image(img1, "A3")
            if bar_plot_path:
                ws_global["A35"] = "SHAP Bar Plot - Mean Absolute SHAP Values"
                img2 = OpenpyxlImage(str(bar_plot_path))
                img2.width = 800
                img2.height = 600
                ws_global.add_image(img2, "A37")

        if dependence_plot_paths:
            ws_dep = (
                wb["SHAP_Dependence_Plots"]
                if "SHAP_Dependence_Plots" in wb.sheetnames
                else wb.create_sheet("SHAP_Dependence_Plots")
            )
            row_position = 1
            for feature, path in dependence_plot_paths:
                ws_dep[f"A{row_position}"] = f"SHAP Dependence Plot - {feature}"
                img = OpenpyxlImage(str(path))
                img.width = 750
                img.height = 550
                ws_dep.add_image(img, f"A{row_position + 2}")
                row_position += 32

        wb.save(excel_path)

    return excel_path


def run_full_shap_pipeline(
    input_excel: str | Path,
    output_dir: str | Path,
    generate_plots: bool = True,
) -> dict[str, object]:
    """Execute end-to-end RF + SHAP analysis, figure rendering, and Excel export."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    figure_dir = out_root / "SHAP_Figures"
    excel_out = out_root / "WIND_FARM_SHAP_RESULTS.xlsx"

    artifacts = run_rf_shap_analysis(input_excel)
    fig_info: dict[str, object] = {}
    if generate_plots:
        fig_info = save_shap_figures(artifacts, figure_dir)
        export_results_workbook(
            artifacts=artifacts,
            output_excel_path=excel_out,
            summary_plot_path=fig_info["summary_plot"],  # type: ignore[arg-type]
            bar_plot_path=fig_info["bar_plot"],  # type: ignore[arg-type]
            dependence_plot_paths=fig_info["dependence_plots"],  # type: ignore[arg-type]
        )
    else:
        export_results_workbook(artifacts=artifacts, output_excel_path=excel_out)

    return {
        "artifacts": artifacts,
        "excel_path": excel_out,
        "figure_dir": figure_dir,
        **fig_info,
    }
