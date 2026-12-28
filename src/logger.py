"""Shared logging configuration for scripts and the Streamlit app."""  # Describes how this module is used.

import logging  # Configures consistent console and file diagnostics.
from pathlib import Path  # Builds platform-safe paths for the project log.

# Shared paths keep every module's log output in the workspace.
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # Finds the repository root from this source file.
LOG_DIRECTORY = PROJECT_ROOT / "logs"  # Stores logs beside the project code.
LOG_FILE = LOG_DIRECTORY / "household_power.log"  # Defines the shared log file's full path.


def get_logger(name: str) -> logging.Logger:  # Accepts a module name and returns a configured logger.
    """Return a named logger that writes to the console and project log."""
    # Logger objects are reused; handlers are added only once per name.
    logger = logging.getLogger(name)  # Gets the reusable logger identified by name.
    logger.setLevel(logging.INFO)  # Records informational messages and more severe events.

    if not logger.handlers:  # Avoids duplicate outputs when modules request this logger again.
        LOG_DIRECTORY.mkdir(parents=True, exist_ok=True)  # Creates logs/ on the first logger request.
        formatter = logging.Formatter(  # Formats timestamps, severity, source, and message.
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"  # Defines the log-line layout.
        )

        file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")  # Sends logs to the persistent file.
        file_handler.setFormatter(formatter)  # Applies the shared layout to file messages.
        logger.addHandler(file_handler)  # Connects the file output to this logger.

        console_handler = logging.StreamHandler()  # Sends logs to the terminal or app console.
        console_handler.setFormatter(formatter)  # Applies the shared layout to console messages.
        logger.addHandler(console_handler)  # Connects console output to this logger.

    return logger  # Gives the caller the configured logging object.
