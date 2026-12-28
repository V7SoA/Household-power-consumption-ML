"""Regression metrics and visual outputs for held-out predictions."""  # Documents this module's evaluation role.

from pathlib import Path  # Creates portable output paths for plots.

import matplotlib.pyplot as plt  # Saves comparison and prediction charts.
import numpy as np  # Computes RMSE and limits chart length.
import pandas as pd  # Types comparison tables and actual values.
import seaborn as sns  # Formats the model comparison bar chart.
from sklearn.metrics import (  # Standard regression evaluation metrics.
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.logger import get_logger  # Shares logging with the rest of the project.

LOGGER = get_logger(__name__)  # Labels evaluation log messages by module.


def regression_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:  # Accepts observed and predicted values; returns named metric numbers.
    """Calculate MAE, MSE, RMSE, and R-squared on the same held-out rows."""
    mse = float(mean_squared_error(actual, predicted))  # Calculates mean squared error in target units squared.
    return {  # Returns standard, comparable regression metrics.
        "MAE": float(mean_absolute_error(actual, predicted)),  # Measures average absolute error in kW.
        "MSE": mse,  # Stores mean squared error for reuse in RMSE.
        "RMSE": float(np.sqrt(mse)),  # Converts squared error back to the target's kW scale.
        "R2 Score": float(r2_score(actual, predicted)),  # Measures variance explained relative to a mean baseline.
    }


def save_comparison_plot(
    results: pd.DataFrame, output_path: str | Path  # Supplies model metrics and the desired image path.
) -> Path:  # Returns the completed plot path.
    """Save a lower-is-better RMSE bar chart for the trained models."""
    destination = Path(output_path)  # Normalizes the path argument for pathlib operations.
    destination.parent.mkdir(parents=True, exist_ok=True)  # Creates the result folder if necessary.
    figure, axis = plt.subplots(figsize=(11, 6))  # Creates the comparison chart's figure and axes.
    sns.barplot(data=results, x="RMSE", y="Model", hue="Model", legend=False, ax=axis)  # Compares test errors by algorithm.
    axis.set_title("Model Comparison by Test RMSE")  # Tells viewers which metric the bars show.
    axis.set_xlabel("Root mean squared error (kW)")  # Identifies the error scale and unit.
    axis.set_ylabel("Regression algorithm")  # Identifies model names on the vertical axis.
    figure.tight_layout()  # Avoids clipping title and labels.
    figure.savefig(destination, dpi=150)  # Writes the rendered chart to disk.
    plt.close(figure)  # Frees the chart's resources after saving.
    LOGGER.info("Saved model comparison plot to %s", destination)  # Records the resulting file location.
    return destination  # Gives the caller the saved image path.


def save_actual_vs_predicted(
    actual: pd.Series, predicted: np.ndarray, output_path: str | Path  # Supplies test labels, predictions, and image location.
) -> Path:  # Returns the completed plot path.
    """Save a chronological line plot for up to 500 held-out observations."""
    destination = Path(output_path)  # Normalizes the requested image destination.
    destination.parent.mkdir(parents=True, exist_ok=True)  # Ensures its parent directory exists.
    count = min(500, len(actual))  # Limits chart detail while keeping the observations chronological.
    figure, axis = plt.subplots(figsize=(12, 5))  # Creates a readable actual/prediction chart.
    axis.plot(actual.iloc[:count].to_numpy(), label="Actual", linewidth=1.5)  # Plots observed test targets.
    axis.plot(predicted[:count], label="Predicted", linewidth=1.5)  # Plots model estimates for the same test rows.
    axis.set(  # Applies descriptive chart labels.
        title="Actual vs Predicted Global Active Power",  # Names the comparison being displayed.
        xlabel="Chronological test observation",  # Shows that x positions follow test chronology.
        ylabel="Active power (kW)",  # Names the target and its unit.
    )
    axis.legend()  # Distinguishes observed values from predictions.
    axis.grid(True, alpha=0.3)  # Helps compare the two series visually.
    figure.tight_layout()  # Prevents chart text from being clipped.
    figure.savefig(destination, dpi=150)  # Saves the final visual comparison.
    plt.close(figure)  # Releases Matplotlib resources.
    LOGGER.info("Saved actual-versus-predicted plot to %s", destination)  # Records the image location.
    return destination  # Makes the saved path available to callers.
