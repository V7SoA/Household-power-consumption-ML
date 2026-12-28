"""Streamlit interface for dataset exploration and saved model predictions."""  # Describes the interactive web app.

from datetime import time  # Supplies the default for Streamlit's time input.

import joblib  # Loads the selected fitted pipeline for prediction.
import pandas as pd  # Reads the saved comparison table.
import streamlit as st  # Renders the interactive web interface.

from src.data_loader import load_dataset  # Reuses the same source loader as command-line training.
from src.eda import create_eda_plots  # Creates plots if this is the first app launch.
from src.exceptions import HouseholdPowerError  # Lets the UI display known project failures.
from src.feature_engineering import features_from_time  # Builds prediction inputs in the training feature order.
from src.logger import get_logger  # Writes errors and progress to the shared project log.
from src.models import MODEL_NAMES, model_artifact_name  # Defines model choices and saved model filenames.
from src.preprocessing import clean_dataset  # Reuses training's data-cleaning behavior.
from src.train import PLOTS_DIRECTORY, RESULTS_DIRECTORY, train_models  # Shares saved paths and the training workflow.

# Shared paths let the UI read the training outputs.
LOGGER = get_logger(__name__)  # Labels log messages with the UI module name.
COMPARISON_PATH = RESULTS_DIRECTORY / "model_comparison.csv"  # Points to the metrics table displayed in the app.
MODELS_DIRECTORY = RESULTS_DIRECTORY / "models"  # Points to serialized fitted pipelines.


@st.cache_data  # Caches the loaded frames so UI reruns do not reread and clean the large file.
def load_app_data() -> tuple[pd.DataFrame, pd.DataFrame]:  # Takes no arguments and returns raw and cleaned frames.
    """Cache source and cleaned data during Streamlit reruns."""
    raw_data = load_dataset()  # Reads the chosen dataset using the shared loader.
    return raw_data, clean_dataset(raw_data)  # Returns both source and cleaned data for the overview.


def main() -> None:  # Builds all interface sections and handles user interactions.
    """Render dataset, EDA, comparison, and prediction controls."""
    st.set_page_config(page_title="Household Power Predictor", layout="wide")  # Configures the browser tab and page width.
    st.title("Household Power Consumption Prediction")  # Displays the project heading.
    st.write(  # Describes the task and leakage-safe predictor choice.
        "Compare ten regression algorithms and estimate active power from "  # Introduces model comparison and time features.
        "time-of-day features. Meter readings from the same interval are not "  # Explains why current meter readings are excluded.
        "used as predictors."  # Clarifies the input limitation.
    )

    try:  # Loads data while handling expected project input errors.
        raw_data, cleaned_data = load_app_data()  # Gets cached raw data and its cleaned version.
    except HouseholdPowerError as error:  # Catches known loader or preprocessing failures.
        LOGGER.exception("The app could not load or clean the dataset")  # Saves diagnostic detail to the log.
        st.error(str(error))  # Shows the actionable project error to the user.
        st.stop()  # Stops rendering controls that require valid data.

    st.subheader("Dataset overview")  # Starts the dataset summary section.
    first, second, third = st.columns(3)  # Creates three side-by-side summary cards.
    first.metric("Raw rows", f"{len(raw_data):,}")  # Shows the source row count with thousands separators.
    second.metric("Usable rows", f"{len(cleaned_data):,}")  # Shows the row count after data cleaning.
    third.metric("Target", "Global_active_power (kW)")  # Identifies target column and unit.
    if "date" in raw_data.columns:  # Distinguishes original date-bearing UCI data.
        st.caption("The source includes dates; observations are sorted by date and time.")  # Explains the date-based order.
    else:  # Handles the provided file that has only time-of-day.
        st.caption(  # Explains how chronology is retained for data without dates.
            "The supplied CSV has no calendar date. Source row order is preserved "  # Describes the CSV limitation.
            "for chronological splitting and cross-validation."  # Describes the training order choice.
        )
    st.dataframe(cleaned_data.head(10), width="stretch")  # Displays a small cleaned-data preview.
    st.write("Target summary")  # Labels the descriptive statistics section.
    st.dataframe(  # Displays target summary statistics in a one-column table.
        cleaned_data["global_active_power"].describe().to_frame(), width="stretch"  # Shows count, mean, spread, and range.
    )

    st.subheader("Exploratory data analysis")  # Starts the EDA visualization section.
    plot_paths = {  # Maps readable captions to generated EDA image locations.
        "Target distribution": PLOTS_DIRECTORY / "target_distribution.png",  # Points to the power histogram.
        "Correlation heatmap": PLOTS_DIRECTORY / "correlation_heatmap.png",  # Points to the numeric correlation chart.
        "Hourly average": PLOTS_DIRECTORY / "hourly_average.png",  # Points to mean power by hour.
    }
    if not all(path.is_file() for path in plot_paths.values()):  # Checks whether every expected EDA image exists.
        plot_paths = create_eda_plots(cleaned_data, PLOTS_DIRECTORY)  # Generates missing figures from cleaned data.
    plot_columns = st.columns(len(plot_paths))  # Allocates one UI column for each plot.
    for column, (label, path) in zip(plot_columns, plot_paths.items()):  # Pairs each UI column with a caption and file.
        column.image(str(path), caption=label, width="stretch")  # Displays the saved plot within the column.

    st.subheader("Model comparison and evaluation")  # Starts the saved model-results section.
    comparison_path = COMPARISON_PATH  # Uses the shared comparison CSV path.
    if comparison_path.is_file():  # Displays model metrics only after a training run has saved them.
        comparison = pd.read_csv(comparison_path)  # Reads MAE, MSE, RMSE, R-squared, and CV scores.
        st.dataframe(comparison, width="stretch", hide_index=True)  # Shows all ten models without row numbers.
        best_row = comparison.iloc[0]  # Gets the first model ranked by training-only cross-validation RMSE.
        st.success(  # Highlights the selected model and its selection score.
            f"Best model by mean time-series CV RMSE: {best_row['Model']} "  # Names the model chosen by CV.
            f"(CV RMSE {best_row['CV RMSE Mean']:.4f} kW)"  # Shows its mean validation error in kW.
        )
        comparison_plot = PLOTS_DIRECTORY / "model_comparison.png"  # Points to the saved test RMSE chart.
        actual_plot = PLOTS_DIRECTORY / "actual_vs_predicted.png"  # Points to the best model's test predictions.
        plot_column, actual_column = st.columns(2)  # Places the two evaluation charts side by side.
        if comparison_plot.is_file():  # Avoids rendering an image before its chart has been generated.
            plot_column.image(  # Adds the model-comparison chart to the first column.
                str(comparison_plot), caption="Test RMSE comparison", width="stretch"  # Shows test error comparison.
            )
        if actual_plot.is_file():  # Checks whether final prediction visualization exists.
            actual_column.image(  # Adds the observed-versus-estimated chart to the second column.
                str(actual_plot),  # Supplies the image file to display.
                caption="Best model: actual vs predicted",  # Explains what the chart compares.
                width="stretch",  # Expands the image to the available column width.
            )
    else:  # Handles a new project with no saved comparison yet.
        st.info("Train the models to create the comparison and evaluation plots.")  # Tells the user how to generate results.

    if st.button("Train all 10 models"):  # Starts training only after an explicit user click.
        with st.spinner("Training models with chronological validation..."):  # Shows progress while models run.
            try:  # Handles known training failures in the app.
                train_models()  # Runs the same pipeline used by main.py with default row cap.
            except HouseholdPowerError as error:  # Catches data, dependency, and training errors.
                LOGGER.exception("Model training failed")  # Writes details for debugging.
                st.error(str(error))  # Shows the user-facing failure.
            else:  # Runs after successful model training and result saving.
                st.success("Training and evaluation completed.")  # Confirms all outputs were created.
                st.rerun()  # Reloads the page to display the newly saved results.

    st.subheader("Make a prediction")  # Starts the interactive prediction form.
    available_models = [  # Filters to models whose saved pipelines exist.
        name  # Keeps the user-friendly model label.
        for name in MODEL_NAMES  # Checks labels in the required-model list.
        if (MODELS_DIRECTORY / model_artifact_name(name)).is_file()  # Requires a saved joblib pipeline for selection.
    ]
    if not available_models:  # Prevents prediction attempts before training.
        st.info("Run `python main.py` or use the training button before predicting.")  # Gives the user next steps.
        return  # Stops rendering a form that has no selectable model.

    selected_model = st.selectbox("Regression model", available_models)  # Lets the user choose a fitted algorithm.
    selected_time = st.time_input("Time of day", value=time(12, 0))  # Collects the user's prediction time.
    if st.button("Predict active power"):  # Runs inference only when requested.
        try:  # Loads a model and validates the UI input.
            model_path = MODELS_DIRECTORY / model_artifact_name(selected_model)  # Resolves the selected model artifact.
            model = joblib.load(model_path)  # Restores both preprocessing and estimator from disk.
            prediction = float(model.predict(features_from_time(selected_time))[0])  # Engineers matching inputs and predicts one kW value.
        except HouseholdPowerError as error:  # Handles known invalid-time or project-specific failures.
            LOGGER.exception("Could not prepare prediction input")  # Captures the error detail in the project log.
            st.error(str(error))  # Shows an understandable input or model message.
        else:  # Displays a prediction when loading and inference succeed.
            st.metric("Predicted Global_active_power", f"{prediction:.3f} kW")  # Presents the estimate to three decimals.


if __name__ == "__main__":  # Runs the app entry point when Streamlit loads this file.
    main()  # Renders the dashboard and prediction controls.
