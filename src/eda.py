"""Exploratory summaries and saved dataset visualizations."""  # Documents this module's chart-generation role.

from pathlib import Path  # Creates cross-platform plot output paths.

import matplotlib.pyplot as plt  # Creates and saves EDA figures.
import pandas as pd  # Selects numeric columns and groups hourly values.
import seaborn as sns  # Draws distributions and correlation heatmaps.

from src.data_loader import TARGET_COLUMN  # Reuses the normalized target name.
from src.logger import get_logger  # Reports where EDA plots are saved.

LOGGER = get_logger(__name__)  # Labels log messages with this module.


def create_eda_plots(
    frame: pd.DataFrame, output_directory: str | Path  # Supplies cleaned rows and destination folder.
) -> dict[str, Path]:  # Returns readable plot labels mapped to saved file paths.
    """Save target-distribution, correlation, and hourly-average plots."""
    output_path = Path(output_directory)  # Accepts either a path string or Path object.
    output_path.mkdir(parents=True, exist_ok=True)  # Creates the destination and missing parent folders.
    saved_paths: dict[str, Path] = {}  # Stores plot labels and their resulting paths.

    distribution_path = output_path / "target_distribution.png"  # Chooses the target histogram's output path.
    figure, axis = plt.subplots(figsize=(9, 5))  # Creates a figure and axes for the histogram.
    sns.histplot(frame[TARGET_COLUMN].dropna(), bins=50, kde=True, ax=axis)  # Plots target values and a density curve.
    axis.set(title="Global Active Power Distribution", xlabel="Active power (kW)")  # Labels the plotted power distribution.
    figure.tight_layout()  # Prevents labels and plot content from overlapping.
    figure.savefig(distribution_path, dpi=150)  # Saves a readable resolution image.
    plt.close(figure)  # Releases plotting resources after writing the file.
    saved_paths["Target distribution"] = distribution_path  # Makes this plot available to the app.

    numeric_columns = [  # Selects only numeric columns suitable for correlation calculations.
        column  # Keeps the current numeric column name.
        for column in frame.select_dtypes(include="number").columns  # Iterates numeric fields from the cleaned frame.
        if column != "timestamp"  # Excludes timestamp if pandas has represented it numerically.
    ]
    correlation_path = output_path / "correlation_heatmap.png"  # Chooses the correlation plot's output path.
    figure, axis = plt.subplots(figsize=(10, 7))  # Creates a wide figure to fit column labels.
    correlation = frame[numeric_columns].corr()  # Calculates pairwise correlations between numeric readings.
    sns.heatmap(correlation, cmap="coolwarm", center=0, ax=axis)  # Colors negative and positive correlations distinctly.
    axis.set_title("Numeric Feature Correlations")  # Describes what the heatmap displays.
    figure.tight_layout()  # Fits the heatmap and labels inside the image.
    figure.savefig(correlation_path, dpi=150)  # Saves the heatmap for reports and UI display.
    plt.close(figure)  # Releases the heatmap's plotting resources.
    saved_paths["Correlation heatmap"] = correlation_path  # Adds this plot to the returned lookup.

    parsed_time = pd.to_timedelta(frame["time"].astype("string"), errors="coerce")  # Parses clock text for hourly grouping.
    hour_of_day = parsed_time.dt.components.hours  # Extracts each row's hour between 0 and 23.
    hourly = frame.assign(hour=hour_of_day).groupby("hour")[TARGET_COLUMN].mean()  # Computes mean target power per hour.
    hourly_path = output_path / "hourly_average.png"  # Chooses the hourly plot's output path.
    figure, axis = plt.subplots(figsize=(9, 5))  # Creates the hourly line chart canvas.
    hourly.plot(marker="o", ax=axis)  # Draws mean active power at each hour.
    axis.set(  # Applies descriptive chart labels.
        title="Average Consumption by Hour",  # Identifies the hourly summary.
        xlabel="Hour of day",  # Names the horizontal time axis.
        ylabel="Average active power (kW)",  # Names the vertical consumption axis.
    )
    axis.grid(True, alpha=0.3)  # Adds a subtle grid for easier visual comparison.
    figure.tight_layout()  # Fits labels and chart content without clipping.
    figure.savefig(hourly_path, dpi=150)  # Saves the hourly chart for later display.
    plt.close(figure)  # Releases plotting resources after saving.
    saved_paths["Hourly average"] = hourly_path  # Adds this chart to the returned lookup.

    LOGGER.info("Saved %s EDA plots to %s", len(saved_paths), output_path)  # Records the number and destination of plots.
    return saved_paths  # Gives the caller the saved image paths.
