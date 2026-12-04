import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CASE = Path(os.environ.get("POND_CLI_CASE", ROOT / "outputs" / "pond_donor_limiter_20261201" / "case"))


@pytest.fixture(scope="session")
def case_dir():
    if not (CASE / "syrup" / "plot1_binding.json").is_file():
        pytest.skip(f"no verified Plot 1 case at {CASE} (set POND_CLI_CASE)")
    return CASE
