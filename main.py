"""Command-line entry point for training and evaluating the ten models."""  # Documents how to run batch training.

import argparse  # Parses optional dataset and sampling settings.

from src.logger import get_logger  # Provides consistent terminal and file logging.
from src.train import train_models  # Connects this CLI to the modular training pipeline.

LOGGER = get_logger(__name__)  # Records command-line training progress.


def main() -> None:  # Takes command-line arguments and coordinates a training run.
    """Parse training options and print the saved comparison table."""
    parser = argparse.ArgumentParser(  # Creates the command-line argument parser.
        description="Train household power consumption regression models."  # Shows users what this command does.
    )
    parser.add_argument(  # Adds the optional source dataset path.
        "--data",  # Exposes the --data option in the terminal.
        help="Optional path to a UCI .txt or compatible .csv dataset.",  # Explains accepted input files.
    )
    parser.add_argument(  # Adds a limit to make runtime manageable.
        "--max-rows",  # Exposes the --max-rows option.
        type=int,  # Converts the typed value to an integer.
        default=10000,  # Caps training to a reproducible 10,000-row sample by default.
        help="Maximum chronological sample size used for model training.",  # Explains the sample setting.
    )
    arguments = parser.parse_args()  # Reads options supplied by the user.

    comparison = train_models(arguments.data, arguments.max_rows)  # Trains, validates, evaluates, and saves each model.
    print(comparison.to_string(index=False))  # Displays the full sorted results table in the terminal.
    print(f"\nBest model: {comparison.iloc[0]['Model']}")  # Reports the top-ranked model name.
    LOGGER.info("Training run completed.")  # Records successful CLI completion.


if __name__ == "__main__":  # Runs the CLI only when this file is executed directly.
    main()  # Starts parsing arguments and performing training.
