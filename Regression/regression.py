"""Backward-compatible entry point for the modular project."""  # Explains why the original script location still exists.

import sys  # Adds the project root so this legacy path can import main.py.
from pathlib import Path  # Resolves the project root from this wrapper location.

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # Finds the workspace root from this nested compatibility file.
if str(PROJECT_ROOT) not in sys.path:  # Avoids adding the same folder to Python's import search twice.
    sys.path.insert(0, str(PROJECT_ROOT))  # Lets this wrapper import main.py from the project root.

from main import main  # Reuses the maintained command-line entry point.


if __name__ == "__main__":  # Runs the forwarded command only for direct script execution.
    main()  # Starts the same training flow as python main.py.
