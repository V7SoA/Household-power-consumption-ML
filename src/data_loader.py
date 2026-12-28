"""Dataset reading and basic input validation."""  # Explains this module's data-loading responsibility.

from pathlib import Path  # Resolves default and user-supplied dataset paths.

import pandas as pd  # Reads the delimited source into a DataFrame.

from src.exceptions import DataLoadError  # Supplies a clear error for invalid or missing datasets.
from src.logger import PROJECT_ROOT, get_logger  # Shares project paths and logging setup.

# Shared input locations; the original UCI file takes precedence.
LOGGER = get_logger(__name__)  # Names log records after this module.
DEFAULT_TEXT_PATH = PROJECT_ROOT / "data" / "household_power_consumption.txt"  # Original UCI dataset location.
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "household_power_consumption.csv"  # Existing workspace CSV location.
TARGET_COLUMN = "global_active_power"  # Normalized name of the value models must predict.


def _default_data_path() -> Path:  # Takes no arguments and returns the chosen dataset path.
    """Prefer the original UCI text file, then use the supplied CSV."""
    if DEFAULT_TEXT_PATH.is_file():  # Checks whether the original UCI file is present.
        return DEFAULT_TEXT_PATH  # Prefers the requested text dataset when available.
    return DEFAULT_CSV_PATH  # Falls back to the CSV already supplied in the workspace.


def load_dataset(file_path: str | Path | None = None) -> pd.DataFrame:  # Accepts an optional path; returns a pandas table.
    """Read a comma- or semicolon-delimited dataset and normalize its headers."""
    # Path lets the caller pass either a string or an existing Path object.
    source_path = Path(file_path) if file_path is not None else _default_data_path()  # Converts input to Path or chooses default.

    if not source_path.is_file():  # Stops early when the requested file is absent.
        raise DataLoadError(f"Dataset file does not exist: {source_path}")  # Reports the exact missing location.

    try:  # Attempts delimiter detection and missing-marker parsing.
        frame = pd.read_csv(  # Reads the source into a pandas DataFrame.
            source_path,  # Uses the verified source file.
            sep=None,  # Lets pandas detect comma or semicolon separators.
            engine="python",  # Enables automatic delimiter detection.
            na_values=["?", ""],  # Converts UCI question marks and empty cells to missing values.
        )
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:  # Handles known file and parsing errors.
        LOGGER.exception("Could not read dataset at %s", source_path)  # Records the underlying cause and traceback.
        raise DataLoadError(f"Could not read dataset at {source_path}") from error  # Raises a project-level error with cause.

    frame.columns = (  # Normalizes headers for consistent use in later modules.
        frame.columns.astype(str)  # Ensures every header is text.
        .str.strip()  # Removes whitespace around names.
        .str.lower()  # Uses lowercase names everywhere in Python code.
        .str.replace(" ", "_", regex=False)  # Replaces spaces with underscores without regex rules.
    )

    if TARGET_COLUMN not in frame.columns:  # Requires the regression label before continuing.
        raise DataLoadError(  # Reports both the expected and observed headers.
            f"Dataset must contain a '{TARGET_COLUMN}' column; "  # Names the missing required column.
            f"found: {frame.columns.tolist()}"  # Lists the headers actually read.
        )
    if "time" not in frame.columns:  # Time-of-day is needed for leakage-safe features.
        raise DataLoadError("Dataset must contain a 'Time' or 'time' column.")  # Explains the required input.

    LOGGER.info("Loaded %s rows and %s columns from %s", *frame.shape, source_path)  # Records dataset size and origin.
    return frame  # Makes the validated DataFrame available to preprocessing.
