"""Project-specific exceptions for clear error reporting."""  # Documents this error collection.


class HouseholdPowerError(Exception):  # Shared parent type for known project failures.
    """Base exception for expected project errors."""  # Allows callers to catch project errors together.


class DataLoadError(HouseholdPowerError):  # Identifies input-file loading or validation problems.
    """Raised when the source dataset cannot be loaded or validated."""  # Gives invalid data a clear error type.


class PreprocessingError(HouseholdPowerError):  # Identifies data-cleaning and feature-input problems.
    """Raised when dataset cleaning or feature creation fails."""  # Separates preprocessing errors from model errors.


class ModelDependencyError(HouseholdPowerError):  # Identifies missing optional algorithm packages.
    """Raised when an algorithm's required dependency is unavailable."""  # Provides an actionable dependency error.


class ModelTrainingError(HouseholdPowerError):  # Identifies unsuitable training input or failed model fitting.
    """Raised when the dataset is not suitable for model training."""  # Lets the UI show training problems safely.
