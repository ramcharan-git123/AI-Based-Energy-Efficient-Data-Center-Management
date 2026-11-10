"""Execution script to run the dataset validation engine and generate reports."""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ml.data.validator import DatasetValidationEngine  # noqa: E402


def main() -> None:
    print("Initializing Dataset Validation Engine...")
    validator = DatasetValidationEngine()
    json_path, md_path = validator.save_reports()
    print("=" * 70)
    print("DATASET VALIDATION AUDIT COMPLETED")
    print(f"JSON Report:     {json_path}")
    print(f"Markdown Report: {md_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
