"""Qualified-runtime test configuration for the frozen-bed / first-case comparison utilities.

Reproduces root's recorded runtime_environment.json path order (MAPLE39 content-cache overlay, its source, then
SYRUP src) with THIS isolated tree's src in place of root's. No environment is installed or modified. If a
different `maple` package was already imported in this process (e.g. another test directory collected first),
these tests skip rather than mix runtimes: run this directory in its own pytest process.
"""
import sys
from pathlib import Path

import pytest
import os
FIXTURE_ROOT = Path(os.environ.get("SYRUP_FIXTURE_ROOT", str(Path(__file__).resolve().parents[2])))  # external data/artifact root; see docs/additional_mahleran_cases/portable_fixtures.md

ROOT = Path(__file__).resolve().parents[2]
CACHE = (FIXTURE_ROOT / "outputs/dependencies/content_cache" / "37a1bc69bfa034be7cd512d8aa7c30d33682b7c053a53c3b0c91edc34d59a96f")
EXPECTED_MAPLE_ROOT = CACHE / "source"
P1 = (FIXTURE_ROOT / "outputs/additional_mahleran_cases/input_p1")

if CACHE.is_dir():
    for entry in reversed([str(CACHE / "editable"), str(CACHE / "source/src"), str(ROOT / "src")]):
        if entry not in sys.path:
            sys.path.insert(0, entry)
sys.path.insert(0, str(ROOT / "benchmarks/additional_cases"))


def qualified_runtime_reason() -> str | None:
    if not CACHE.is_dir():
        return "qualified MAPLE39 content cache absent"
    maple = sys.modules.get("maple")
    if maple is not None and not str(Path(maple.__file__).resolve()).startswith(str(CACHE)):
        return f"maple already imported from {maple.__file__}; run tests/additional_cases_frozen in its own process"
    syrup = sys.modules.get("maple_syrup")
    if syrup is not None and not str(Path(syrup.__file__).resolve()).startswith(str(ROOT / "src")):
        return f"maple_syrup already imported from {syrup.__file__}"
    return None


@pytest.fixture(scope="session")
def qualified():
    reason = qualified_runtime_reason()
    if reason:
        pytest.skip(reason)
    return {"expected_maple_root": EXPECTED_MAPLE_ROOT, "p1": P1}
