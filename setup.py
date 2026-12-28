"""Setuptools configuration for editable installation of the project."""  # Documents package installation metadata.

from pathlib import Path  # Locates requirements.txt relative to this setup file.

from setuptools import find_packages, setup  # Packages src and its dependencies.

PROJECT_ROOT = Path(__file__).parent  # Locates the folder containing setup.py.
REQUIREMENTS_FILE = PROJECT_ROOT / "requirements.txt"  # Points to the dependency manifest.
REQUIREMENTS = [  # Builds the install_requires list from nonempty requirement lines.
    line.strip()  # Removes whitespace around a dependency specification.
    for line in REQUIREMENTS_FILE.read_text(encoding="utf-8").splitlines()  # Reads the manifest as UTF-8 lines.
    if line.strip() and not line.startswith("#")  # Skips blank lines and human-readable comments.
]

setup(  # Registers this project with setuptools for installation.
    name="household-power-regression",  # Defines the package's distribution name.
    version="1.0.0",  # Identifies the initial project release.
    description="Time-aware household active power regression project",  # Summarizes the installed package.
    packages=find_packages(),  # Includes importable Python packages such as src.
    install_requires=REQUIREMENTS,  # Installs dependencies listed in requirements.txt.
    python_requires=">=3.12,<3.13",  # Restricts installation to the requested Python minor release.
)
