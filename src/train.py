"""Chronological training, time-series cross-validation, and model persistence."""  # Summarizes training responsibilities.

import math  # Calculates a reproducible chronological sampling stride.
from pathlib import Path  # Resolves model and result output locations.

import joblib  # Persists fitted preprocessing-and-model pipelines.
import numpy as np  # Detects failed or non-finite CV fold scores.
import pandas as pd  # Stores training rows and comparison results.
from sklearn.model_selection import (  # Creates chronological CV folds and scores them.
    TimeSeriesSplit,
    cross_val_score,
)

from src.data_loader import load_dataset  # Loads either supported dataset format.
from src.eda import create_eda_plots  # Creates data exploration figures.
from src.evaluate import (  # Supplies model metrics and evaluation plots.
    regression_metrics,  # Computes MAE, MSE, RMSE, and R-squared.
    save_actual_vs_predicted,  # Saves the best model's test-set comparison chart.
    save_comparison_plot,  # Saves the model RMSE comparison chart.
)
from src.exceptions import ModelTrainingError  # Reports actionable data or fit problems.
from src.feature_engineering import FEATURE_COLUMNS, engineer_features  # Shares the model input schema and feature logic.
from src.logger import PROJECT_ROOT, get_logger  # Provides output paths and project logging.
from src.models import build_models, model_artifact_name  # Builds required estimators and artifact filenames.
from src.preprocessing import clean_dataset  # Cleans invalid source rows before feature creation.

LOGGER = get_logger(__name__)  # Labels training log messages with this module.
# Generated deliverables stay outside src/ for easy inspection.
RESULTS_DIRECTORY = PROJECT_ROOT / "results"  # Stores comparison output and fitted models.
PLOTS_DIRECTORY = RESULTS_DIRECTORY / "plots"  # Stores EDA and evaluation images.
MODELS_DIRECTORY = RESULTS_DIRECTORY / "models"  # Stores serialized fitted pipelines.


def _chronological_sample(frame: pd.DataFrame, max_rows: int) -> pd.DataFrame:  # Accepts ordered data and cap; returns an ordered sample.
    """Keep evenly spaced rows in their original chronological order."""
    if max_rows < 20:  # Requires enough observations for the configured time-series folds.
        raise ModelTrainingError("max_rows must be at least 20 for time-series CV.")  # Explains the minimum sample size.
    if len(frame) <= max_rows:  # Skips sampling when all rows fit under the limit.
        return frame.copy()  # Returns a copy so downstream code does not modify the source frame.

    stride = math.ceil(len(frame) / max_rows)  # Computes a deterministic step to reduce row count.
    sampled = frame.iloc[::stride].copy()  # Selects evenly spaced rows without shuffling chronology.
    LOGGER.info(  # Records how much data sampling reduced.
        "Chronologically sampled %s of %s rows (stride=%s)",  # Defines the sampling log format.
        len(sampled),  # Supplies the number of selected rows.
        len(frame),  # Supplies the number of available rows before sampling.
        stride,  # Supplies the row step used for sampling.
    )
    return sampled  # Returns the chronological sample for model fitting.


def train_models(
    file_path: str | Path | None = None,  # Optional user-provided data location.
    max_rows: int = 10000,  # Maximum number of ordered samples for affordable training.
) -> pd.DataFrame:  # Returns the sorted metrics table for all trained algorithms.
    """Train and evaluate all ten algorithms, then save reusable artifacts."""
    raw_data = load_dataset(file_path)  # Reads the chosen UCI text file or CSV source.
    cleaned_data = clean_dataset(raw_data)  # Removes invalid values and establishes chronology.
    eda_data = engineer_features(cleaned_data)  # Generates model-ready time features and target.
    sampled_data = _chronological_sample(eda_data, max_rows)  # Caps training size without randomizing time.

    if len(sampled_data) < 20:  # Confirms enough rows remain for holdout and cross-validation.
        raise ModelTrainingError(  # Stops training with a clear project-level exception.
            "At least 20 valid chronological observations are required."  # States the minimum valid count.
        )

    split_index = int(len(sampled_data) * 0.8)  # Places the split at 80% of ordered observations.
    training_data = sampled_data.iloc[:split_index]  # Uses the earliest rows for fitting and CV.
    testing_data = sampled_data.iloc[split_index:]  # Reserves the latest rows for final evaluation.
    x_train = training_data.loc[:, list(FEATURE_COLUMNS)]  # Selects predictors in the shared training order.
    x_test = testing_data.loc[:, list(FEATURE_COLUMNS)]  # Applies the same predictor order to held-out rows.
    y_train = training_data["global_active_power"]  # Extracts labels only from the training period.
    y_test = testing_data["global_active_power"]  # Extracts final evaluation labels from the later period.

    MODELS_DIRECTORY.mkdir(parents=True, exist_ok=True)  # Creates a location for serialized model pipelines.
    PLOTS_DIRECTORY.mkdir(parents=True, exist_ok=True)  # Creates a location for generated charts.
    create_eda_plots(cleaned_data, PLOTS_DIRECTORY)  # Saves dataset-level exploration plots.

    time_split = TimeSeriesSplit(n_splits=3)  # Builds three folds that preserve temporal ordering.
    models = build_models()  # Creates all ten unfitted required pipelines.
    rows: list[dict[str, float | str]] = []  # Collects comparable metrics for the output table.
    fitted_models = {}  # Keeps fitted estimators for the best-model prediction plot.

    for model_name, model in models.items():  # Fits and evaluates each required algorithm in turn.
        LOGGER.info("Training %s", model_name)  # Announces which estimator is running.
        try:  # Converts known estimator and file failures into a project error.
            cv_scores = cross_val_score(  # Scores on training-only chronological folds.
                model,  # Evaluates this pipeline so each fold independently fits preprocessing.
                x_train,  # Supplies only predictor rows from the training period.
                y_train,  # Supplies matching labels from the training period.
                cv=time_split,  # Uses ordered expanding training folds.
                scoring="neg_root_mean_squared_error",  # Uses RMSE as the model-selection metric.
                n_jobs=1,  # Avoids nested parallel work across model libraries.
            )
            if not np.isfinite(cv_scores).all():  # Rejects undefined fold results before model selection.
                raise ValueError("Time-series cross-validation returned invalid scores.")  # Reports the invalid CV output.
            model.fit(x_train, y_train)  # Fits the full pipeline using training-period rows only.
            predictions = model.predict(x_test)  # Predicts the later held-out observations.
            metrics = regression_metrics(y_test, predictions)  # Calculates final test metrics without tuning on them.
            joblib.dump(model, MODELS_DIRECTORY / model_artifact_name(model_name))  # Persists preprocessing together with estimator.
        except (OSError, RuntimeError, ValueError) as error:  # Handles known training, scoring, and save failures.
            LOGGER.exception("Training or evaluation failed for %s", model_name)  # Logs full details for debugging.
            raise ModelTrainingError(  # Raises a clear project-level failure for CLI and UI callers.
                f"Training or evaluation failed for {model_name}."  # Identifies which algorithm failed.
            ) from error  # Retains the original exception as the cause.

        rows.append(  # Adds this algorithm's final and cross-validation results.
            {  # Stores one row's metric names and values.
                "Model": model_name,  # Identifies the estimator in comparison output.
                **metrics,  # Adds MAE, MSE, RMSE, and R-squared values.
                "CV RMSE Mean": float(-cv_scores.mean()),  # Converts negative scorer values to positive RMSE.
                "CV RMSE Std": float(cv_scores.std()),  # Stores variation between CV fold scores.
            }
        )
        fitted_models[model_name] = model  # Keeps the fitted pipeline for best-model plotting.
        LOGGER.info(  # Records the test and CV errors for this estimator.
            "%s test RMSE=%.5f; time-series CV RMSE=%.5f",  # Defines the per-model log format.
            model_name,  # Supplies the estimator label.
            metrics["RMSE"],  # Supplies held-out test error.
            -cv_scores.mean(),  # Supplies mean CV error in positive RMSE units.
        )

    comparison = pd.DataFrame(rows).sort_values(  # Creates and ranks the model results table.
        by=["CV RMSE Mean", "CV RMSE Std"], ascending=[True, True]  # Prefers low average error, then stable folds.
    )
    comparison_path = RESULTS_DIRECTORY / "model_comparison.csv"  # Defines the required comparison output location.
    comparison.to_csv(comparison_path, index=False)  # Writes metric values without an extra row-number column.
    save_comparison_plot(comparison, PLOTS_DIRECTORY / "model_comparison.png")  # Saves a visual RMSE model comparison.

    best_model_name = str(comparison.iloc[0]["Model"])  # Reads the top model chosen by CV, not test results.
    best_predictions = fitted_models[best_model_name].predict(x_test)  # Generates that model's held-out estimates.
    save_actual_vs_predicted(  # Creates the final actual-versus-predicted chart.
        y_test,  # Supplies observed target values for the test period.
        best_predictions,  # Supplies predictions for exactly the same rows.
        PLOTS_DIRECTORY / "actual_vs_predicted.png",  # Chooses the chart destination.
    )
    LOGGER.info(  # Records the selected model and its training-only selection metric.
        "Best model by mean time-series CV RMSE: %s (%.5f)",  # Defines the final model-selection log message.
        best_model_name,  # Supplies the top-ranked algorithm name.
        comparison.iloc[0]["CV RMSE Mean"],  # Supplies its mean chronological CV RMSE.
    )
    return comparison  # Returns all metrics for CLI printing or UI display.
