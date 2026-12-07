
"""Shared path setup for the battery unit-test suite."""

import sys
from pathlib import Path

PROJECT_ROOT = next(
    (
        parent
        for parent in Path(__file__).resolve().parents
        if (parent / "EES-model").is_dir()
    ),
    None,
)

if PROJECT_ROOT is None:
    raise RuntimeError(
        "Could not find EES-model/. Place this unit_tests folder inside "
        "the project's verification/battery/ directory."
    )

EES_MODEL_PATH = PROJECT_ROOT / "EES-model"

if str(EES_MODEL_PATH) not in sys.path:
    sys.path.insert(0, str(EES_MODEL_PATH))
