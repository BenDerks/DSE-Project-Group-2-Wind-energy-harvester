
"""Shared path setup for the battery unit-test suite."""

import sys
from pathlib import Path

PROJECT_ROOT = next(
    (
        parent
        for parent in Path(__file__).resolve().parents
        if (parent / "battery" / "main.py").is_file()
    ),
    None,
)

if PROJECT_ROOT is None:
    raise RuntimeError(
        "Could not find battery/. Place this unit_tests folder inside "
        "the project's verification/battery/ directory."
    )

EES_MODEL_PATH = PROJECT_ROOT / "battery"

if str(EES_MODEL_PATH) not in sys.path:
    sys.path.insert(0, str(EES_MODEL_PATH))
