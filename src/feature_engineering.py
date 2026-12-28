"""Leakage-aware time features shared by training and interactive prediction."""  # Explains the feature module's shared purpose.

import numpy as np  # Calculates the cyclic sine and cosine features.
import pandas as pd  # Builds ordered feature and target DataFrames.

from src.data_loader import TARGET_COLUMN  # Uses the canonical normalized target column.
from src.exceptions import PreprocessingError  # Reports invalid times and missing required columns.

# This order is shared with model pipelines and the Streamlit prediction form.
FEATURE_COLUMNS = ("minute_of_day", "daily_sin", "daily_cos")


def _time_features(minutes: float) -> dict[str, float]:  # Accepts minutes after midnight and returns numeric feature values.
    """Create numeric features for one minute-of-day value."""
    angle = 2.0 * np.pi * minutes / 1440.0  # Maps the day's 1,440 minutes onto a full circle.
    return {  # Returns a dictionary whose keys match the model feature names.
        "minute_of_day": minutes,  # Keeps the direct numeric time-of-day value.
        "daily_sin": float(np.sin(angle)),  # Represents cyclic time so midnight is near the end of the day.
        "daily_cos": float(np.cos(angle)),  # Completes the circular representation with a second coordinate.
    }


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:  # Accepts cleaned rows and returns features alongside the label.
    """Return engineered features and the target, excluding meter-derived inputs."""
    if "timestamp" not in frame.columns or TARGET_COLUMN not in frame.columns:  # Verifies preprocessing ran first.
        raise PreprocessingError(  # Stops instead of silently constructing incorrect features.
            "Feature engineering requires cleaned 'timestamp' and target columns."  # Identifies the expected input shape.
        )

    time_values = pd.to_timedelta(frame["time"].astype("string"), errors="coerce")  # Parses clock text into durations.
    minutes = time_values.dt.total_seconds() / 60.0  # Converts each time value into minutes after midnight.
    engineered = pd.DataFrame(index=frame.index)  # Starts an output frame aligned to the source row indices.
    engineered["minute_of_day"] = minutes.astype(float)  # Stores time as a continuous numeric predictor.
    angle = 2.0 * np.pi * engineered["minute_of_day"] / 1440.0  # Converts minutes into an angle for cyclic encoding.
    engineered["daily_sin"] = np.sin(angle)  # Adds the sine coordinate for time-of-day cycles.
    engineered["daily_cos"] = np.cos(angle)  # Adds the cosine coordinate for time-of-day cycles.
    engineered[TARGET_COLUMN] = frame[TARGET_COLUMN].astype(float)  # Copies the target without using it as a predictor.
    return engineered.dropna(subset=[*FEATURE_COLUMNS, TARGET_COLUMN]).reset_index(  # Removes rows with unusable features or target.
        drop=True  # Creates clean sequential indices for splitting.
    )


def features_from_time(value: object) -> pd.DataFrame:  # Accepts a UI time and returns one model-ready feature row.
    """Build the same ordered feature row used during model training."""
    parsed_time = pd.to_timedelta(str(value), errors="coerce")  # Converts strings or datetime.time values to a duration.
    if pd.isna(parsed_time):  # Detects values that pandas could not parse.
        raise PreprocessingError(f"Invalid time value: {value!r}")  # Reports the bad input clearly.

    minutes = parsed_time.total_seconds() / 60.0  # Uses the same time units as training features.
    if not 0 <= minutes < 1440:  # Rejects durations outside a single 24-hour day.
        raise PreprocessingError("Time must be within one day (00:00 through 23:59).")  # Explains the valid input range.

    return pd.DataFrame([_time_features(minutes)], columns=FEATURE_COLUMNS)  # Ensures prediction feature order matches training.
