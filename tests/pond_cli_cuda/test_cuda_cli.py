"""GPU selection through the Pond parameter file. IMPLEMENTED BUT NOT RUN by the publication author (no GPU without a Root release).
Runs only with POND_CLI_GPU_RELEASE=1 AND a usable CuPy device (the caller exports the Root-selected device through CUDA_VISIBLE_DEVICES).

Each solver runs the same short controlled fixture on `numpy` and on `cuda`. The comparison uses the EXISTING qualified contracts and is NOT widened:
hydraulics (depth, qx, qy) rtol 1e-9 / atol 1e-12; bed exchange (mobile pool, active-layer class mass) rtol 1e-9 / atol 1e-12; bucket soil water rtol 2e-12 / atol 1e-14
(the soil/history contract of the candidate GPU qualification). Per-field maximum differences are asserted separately; a failure is reported, never loosened.
Native water and class closure are asserted on both backends. Small fixtures: no large-domain claim."""
import os

import numpy as np
import pytest

from helpers import cli, summary, write

pytestmark = pytest.mark.skipif(os.environ.get("POND_CLI_GPU_RELEASE") != "1", reason="GPU tests need an explicit Root release (POND_CLI_GPU_RELEASE=1)")

SOLVERS = {"li": "solver:\n  kind: local_inertial\n", "m5": "solver:\n  kind: method5\n", "ip": "solver:\n  kind: implicit_pressure\n"}
CONTRACT = {"depth_m": (1e-9, 1e-12), "qx_m2_s": (1e-9, 1e-12), "qy_m2_s": (1e-9, 1e-12), "mobile_mass_by_cell_class_kg": (1e-9, 1e-12),
            "active_layer_mass_kg": (1e-9, 1e-12), "soil_water_m": (2e-12, 1e-14)}


def _need_gpu():
    backend = pytest.importorskip("maple.core.backend")
    if not backend.gpu_execution_available():
        pytest.skip("CuPy or a CUDA device is unavailable")


@pytest.mark.parametrize("name", list(SOLVERS))
def test_cuda_selection_matches_the_cpu_per_field_at_the_existing_contracts(tmp_path, case_dir, name):
    _need_gpu()
    for backend in ("numpy", "cuda"):
        cli("--config", write(tmp_path, f"{name}_{backend}", case_dir, SOLVERS[name], backend=backend), check=True)
    for backend in ("numpy", "cuda"):
        s = summary(tmp_path, f"out_{name}_{backend}")
        assert s["effective_options"]["backend"] == backend
        assert s["final_audit"]["water"]["closes"] and s["final_audit"]["sediment"]["closes"], backend
        assert s["source_stability"]["stable"] is True
    with np.load(tmp_path / f"out_{name}_cuda" / "final_arrays.npz") as g, np.load(tmp_path / f"out_{name}_numpy" / "final_arrays.npz") as c:
        expected = set(CONTRACT) - ({"qx_m2_s", "qy_m2_s"} if name == "m5" else set())  # Method 5 has no face-flux state
        assert expected <= set(g.files) == set(c.files) | set(), (set(g.files), set(c.files))
        report = {}
        for key in sorted(expected):
            rtol, atol = CONTRACT[key]
            diff = float(np.max(np.abs(g[key] - c[key]))) if g[key].size else 0.0
            report[key] = diff
            assert np.allclose(g[key], c[key], rtol=rtol, atol=atol), f"{name}.{key}: max |cuda - numpy| = {diff} exceeds rtol {rtol} atol {atol}; per-field diffs {report}"
