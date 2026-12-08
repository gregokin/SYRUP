"""Qualification runner for the thin-slab capacity-tolerance rule of the floating porous column (NumPy / Numba / CUDA).

AUTHOR-WRITTEN, NOT EXECUTED by the author. Run from the repository root with the project interpreter:

    python scripts/qualify_floating_thin_slab_capacity_tolerance.py

It runs `tests/test_floating_thin_slab_capacity_tolerance.py` with skip reasons reported, then prints ONE JSON record: which backends were usable (so a skipped Numba/CUDA run is never read as a pass), the rendered CUDA source hashes
(the prepare kernel text changed, so any pinned `source_sha256` must be re-recorded) and the pytest exit code. It reads no simulation data and writes no file. All numbers in the tests are synthetic and illustrative; a pass does NOT
show that the seven cells flagged in the 5 cm fixed-bed run had a subnormal cover (that candidate was not retained).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    import pytest

    root = Path(__file__).resolve().parent.parent
    test = root / "tests" / "test_floating_thin_slab_capacity_tolerance.py"
    record: dict = {"test_file": str(test.relative_to(root)), "backends": {"numpy": True}}
    try:
        import numba  # noqa: F401

        record["backends"]["numba"] = True
    except Exception as exc:  # noqa: BLE001
        record["backends"]["numba"] = f"unavailable: {type(exc).__name__}: {exc}"
    try:
        from maple_syrup import floating_soil_layers_cuda as fcu

        fcu._rc().require_cuda()
        record["backends"]["cuda"] = True
    except Exception as exc:  # noqa: BLE001
        record["backends"]["cuda"] = f"unavailable: {type(exc).__name__}: {exc}"
    try:
        from maple_syrup import subsurface_cuda_floating as cf

        prov = cf.resident_provenance()
        record["cuda_resident_source_sha256"] = prov["source_sha256"]
        record["cuda_shared_body_sha256"] = prov["shared_body_sha256"]  # must equal the pre-change value: the shared physics text is untouched
    except Exception as exc:  # noqa: BLE001
        record["cuda_provenance_error"] = f"{type(exc).__name__}: {exc}"
    code = int(pytest.main([str(test), "-rs", "-q"]))
    record["pytest_exit_code"] = code
    record["qualified_backends"] = [b for b, ok in record["backends"].items() if ok is True] if code == 0 else []
    print(json.dumps(record, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
