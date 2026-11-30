"""Task J (reporting only): the derived bed_change rounding-only cross-check is labelled by its applicability.

Synthetic arrays (no model run): the stored input masses differ by a tiny amount that is WITHIN the strict declared
sediment bound, yet the propagated derived difference exceeds the rounding-only inequality. The report must flag the
inequality as inapplicable to the full backend difference while every old field, value, `within` and threshold is
exactly what the frozen H comparator produces. Identical inputs are flagged applicable."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

FROZEN = Path("/tmp/syrup-wise-qualification-20261028/benchmarks/additional_cases/compare_frozen_bed.py")
GEOMETRY = types.SimpleNamespace(dx_m=0.5, dy_m=0.5, bulk_density_kg_m3=1250.0, voxel_dz_m=0.1,
                                 active_layer_thickness_m=0.002)  # capacities 31.25 kg (voxel), 0.625 kg (active)
NZ = 3


@pytest.fixture(scope="module")
def F(qualified):
    import compare_frozen_bed
    return compare_frozen_bed


def _side(voxel, active, initial):
    bed_change = voxel.sum(axis=2) + active - initial
    return {"final_state.npz": {"voxel_mass_kg": voxel, "active_mass_kg": active,
                                "initial_bed_by_cell_class_kg": initial, "bed_change_kg": bed_change}}


def _pair(input_delta_kg: float):
    rng = np.random.default_rng(7)
    voxel = rng.uniform(5.0, 30.0, size=(2, 3, NZ, 6))
    active = rng.uniform(0.01, 0.6, size=(2, 3, 6))
    initial = voxel.sum(axis=2) + active + rng.uniform(-1e-3, 1e-3, size=(2, 3, 6))
    gpu_voxel = voxel.copy()
    gpu_voxel[0, 0, 0, 0] += input_delta_kg
    return _side(voxel, active, initial), _side(gpu_voxel, active.copy(), initial.copy())


def _frozen_module():
    if not FROZEN.is_file():
        pytest.skip("root's frozen H candidate absent")
    before = list(sys.path)
    spec = importlib.util.spec_from_file_location("h_frozen_compare_frozen_bed", FROZEN)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = before  # the frozen module's own path insertions never leak into later imports
    return module


def test_tiny_input_delta_flags_the_rounding_only_inequality_inapplicable(F, qualified):
    from compare_cpu_gpu import SEDIMENT, field_report
    cpu, gpu = _pair(1.0e-12)
    voxel_rec = field_report(gpu["final_state.npz"]["voxel_mass_kg"], cpu["final_state.npz"]["voxel_mass_kg"], *SEDIMENT)
    assert voxel_rec["pass"]  # the input delta is WITHIN the strict declared sediment bound
    d = F.bed_change_bound(GEOMETRY, NZ, cpu, gpu)
    cross = d["rigorous_recursive_cross_check"]
    assert cross["within"] is False  # raw old inequality: the propagated input delta exceeds the rounding-only bound
    a = cross["applicability"]
    assert a["applicable_to_full_backend_difference"] is False
    assert a["interpretation"].startswith("INFORMATIONAL ROUNDING-ONLY INEQUALITY")
    assert a["inputs"]["voxel_mass_kg"] == {"identical": False, "n_differing": 1, "n_elements": 2 * 3 * NZ * 6,
                                            "max_abs_delta_kg": pytest.approx(1.0e-12, rel=1e-3)}
    assert a["inputs"]["active_mass_kg"]["identical"] and a["inputs"]["initial_bed_by_cell_class_kg"]["identical"]
    assert "not a proof" in d["policy_interpretation"]


def test_identical_inputs_are_flagged_applicable(F, qualified):
    cpu, gpu = _pair(0.0)
    d = F.bed_change_bound(GEOMETRY, NZ, cpu, gpu)
    a = d["rigorous_recursive_cross_check"]["applicability"]
    assert a["applicable_to_full_backend_difference"] is True
    assert all(rec["identical"] and rec["n_differing"] == 0 for rec in a["inputs"].values())
    assert a["interpretation"].startswith("inputs identical") and "not a universal rigorous test" in a["interpretation"]
    assert d["max_abs_difference_kg"] == 0.0 and d["rigorous_recursive_cross_check"]["within"]


@pytest.mark.parametrize("delta", [0.0, 1.0e-12, 1.0e-9])
def test_every_old_field_and_threshold_is_unchanged(F, qualified, delta):
    """Old keys/values (rule, capacities, bound_kg, pass, max differences, cross-check numbers and `within`) are
    exactly those of the frozen H comparator; only the metadata keys are new."""
    frozen = _frozen_module()
    cpu, gpu = _pair(delta)
    old, new = frozen.bed_change_bound(GEOMETRY, NZ, cpu, gpu), F.bed_change_bound(GEOMETRY, NZ, cpu, gpu)
    assert set(new) - set(old) == {"policy_interpretation"} and set(old) <= set(new)
    for key in old:
        if key not in ("rigorous_recursive_cross_check", "note"):
            assert new[key] == old[key], key
    oc, nc = old["rigorous_recursive_cross_check"], new["rigorous_recursive_cross_check"]
    assert set(nc) - set(oc) == {"applicability"}
    for key in oc:
        if key != "note":
            assert nc[key] == oc[key], key
