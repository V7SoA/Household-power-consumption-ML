"""Cleaning routines that keep target handling separate from model pipelines."""  # Describes this module's data-cleaning role.

import pandas as pd  # Parses timestamps and converts source values to numbers.

from src.data_loader import TARGET_COLUMN  # Reuses the loader's normalized target name.
from src.exceptions import PreprocessingError  # Provides clear errors for malformed data.
from src.logger import get_logger  # Makes cleaning outcomes visible in logs.

LOGGER = get_logger(__name__)  # Labels log records with this module's name.


def clean_dataset(frame: pd.DataFrame) -> pd.DataFrame:  # Accepts raw rows and returns cleaned rows.
    """Parse timestamps and numeric columns, then sort valid targets in time."""
    if TARGET_COLUMN not in frame.columns or "time" not in frame.columns:  # Checks required fields before parsing.
        raise PreprocessingError(  # Stops with a clear message if source columns are missing.
            f"Input must contain '{TARGET_COLUMN}' and 'time' columns."  # Names the needed fields.
        )

    cleaned = frame.copy()  # Avoids modifying the caller's raw DataFrame.
    parsed_time = pd.to_timedelta(cleaned["time"].astype("string"), errors="coerce")  # Parses HH:MM:SS; invalid values become missing.

    if "date" in cleaned.columns:  # Uses actual calendar dates when the input includes them.
        parsed_date = pd.to_datetime(  # Converts source date text into pandas timestamps.
            cleaned["date"], dayfirst=True, errors="coerce"  # Reads UCI DD/MM/YYYY dates and marks invalid ones missing.
        ).dt.normalize()  # Removes any time component before adding the time column.
        cleaned["timestamp"] = parsed_date + parsed_time  # Combines calendar date and time for chronological sorting.
        has_source_dates = True  # Records that dates came from the source rather than a synthetic sequence.
    else:  # Handles the provided CSV that has time but no date.
        # File order is chronological when the supplied dataset omits its date.
        anchor = pd.Timestamp("2000-01-01")  # Provides a harmless base date for an ordered timestamp column.
        row_offsets = pd.to_timedelta(range(len(cleaned)), unit="min")  # Creates one sequential minute per source row.
        cleaned["timestamp"] = anchor + row_offsets  # Represents row order without relying on resettable clock time.
        has_source_dates = False  # Prevents sorting by time-of-day from scrambling source chronology.

    for column in cleaned.columns:  # Visits each source and generated data column.
        if column not in {"date", "time", "timestamp"}:  # Leaves textual time fields available for feature creation.
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")  # Converts bad numeric cells to missing values.

    rows_before = len(cleaned)  # Stores the number of input rows for the cleaning log.
    cleaned = cleaned.dropna(subset=["timestamp", TARGET_COLUMN])  # Removes rows missing essential time or label values.
    cleaned = cleaned.loc[cleaned[TARGET_COLUMN] >= 0]  # Rejects negative power readings that are invalid for this target.
    if has_source_dates:  # Sorts only when real date/time values exist.
        cleaned = cleaned.sort_values("timestamp", kind="stable")  # Preserves original order among duplicate timestamps.
    cleaned = cleaned.reset_index(drop=True)  # Re-numbers rows after filtering and optional sorting.
    removed_rows = rows_before - len(cleaned)  # Counts invalid rows removed from the dataset.

    if cleaned.empty:  # Avoids returning a dataset that cannot train a model.
        raise PreprocessingError(  # Reports the cause as a project-specific exception.
            "No valid rows remain after parsing timestamps and target values."  # Explains which values were unusable.
        )

    LOGGER.info(  # Records a concise cleaning summary.
        "Cleaned dataset: %s usable rows; removed %s invalid rows",  # Defines the log message format.
        len(cleaned),  # Supplies the number of rows kept.
        removed_rows,  # Supplies the number of rows removed.
    )
    return cleaned  # Returns the cleaned frame for feature generation and EDA.
