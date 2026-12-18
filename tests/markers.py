"""Shared pytest markers."""

import pytest

import config

# The raw export may not be redistributed, so it is not in the repository (see
# data/README.md). Tests that need it run locally once the file is downloaded,
# and are skipped elsewhere, for example in CI.
requires_raw_data = pytest.mark.skipif(
    not config.RAW_FILE.exists(),
    reason=f"raw data file not found: {config.RAW_FILE.name} (see data/README.md)",
)
