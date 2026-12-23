"""Regressions for the 2026-12-22 main reconciliation (main d12ee63 + water lineage b41d071 + MSL profiles 0cc4cec +
recovery attestation 370fbdc + C64 qualification 61dcf61). CPU only, synthetic/bounded; no GPU, no private case.

They pin the COMPOSITION decisions recorded in docs/integration/main-reconciliation-20261222.md:
  * main's published local-inertial donor default and explicit "off" survive the lineage merge;
  * both pre-admission refusals of FloatingPondVertical.bind_shape survive, in a fixed order, atomically;
  * the additive MSL descriptors and the 2026-12-23 current-MAPLE (4b90cbaf) descriptor are explicit opt-ins that do not
    retag or replace any historical pin; only the current descriptor reads the native resolved fixed-base record;
  * the default native source profile is still the historical native9f profile;
  * the C64 device module is gated out of default collection;
  * the lineage's new water options stay opt-in by default.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from maple_syrup import dense_cuda_source as dcs
from maple_syrup import floating_pond as fp
from maple_syrup import native_case_profile as ncp
from maple_syrup import native_dense_cuda_profile as ndc
from maple_syrup import native_dense_profile as ndp
from maple_syrup.experimental_hydrology import HydraulicControl
from maple_syrup.pond_event import PondEventControl

# Historical/branch source pins as committed before this reconciliation (independently restated, not imported).
HISTORICAL_COMMITS = {
    "native_maple_1dca": "1dca8539b87bf80e2b4bb72d4c6637d02013a305",
    "native_maple_terrain_20261123": "c4b9343706240d3f98e9abb9c7274958a45438cc",
    "native_maple_terrain_20261203": "cac231e92ce963ee749a413be50ae8fd5d0c1e2c",
    "native_maple_terrain_20261205": "19b6836bf703ab459b4adf39ec03ad0901e0a13e",
    "native_maple_terrain_20261210": "2ff2477f558df85ca74cc347a3cd52bb1caf039f",
}
NATIVE9F_DIGEST = "fbc504bbcd1ec0c02e6a96089134a06187532455ef7ba5e6f146801c8313c02e"
#: accepted current MAPLE 4b90cbaf: admitted ONLY by the separately named additive 20261222 terrain descriptor, whose pins were
#: generated from Root's genuine bundle receipt (agent_handoffs/integration_inputs/current_maple_bundle.json); restated here.
CURRENT_ACCEPTED_MAPLE_COMMIT = "4b90cbaf31bf611e318fa2995bd161a97e92b6ca"
CURRENT_ACCEPTED_MAPLE_DIGEST = "273e62b5b8e84d2df158d4ca42bc12e7841d739a56865894b86d5cc447ce21cf"


# --------------------------------------------------------------------------------------------- main defaults survive
def test_main_donor_default_and_explicit_off_survive_the_lineage():
    assert HydraulicControl().limiter == "donor"
    assert PondEventControl().hydraulic.limiter == "donor"
    assert HydraulicControl(limiter="off").validated().limiter == "off"
    from maple_syrup.pond_experiment import hydraulic_from_parameters

    control, record = hydraulic_from_parameters({"kind": "local_inertial"})
    assert control.limiter == "donor" and record["effective"]["limiter"] == "donor"
    control_off, _ = hydraulic_from_parameters({"kind": "local_inertial", "limiter": "off"})
    assert control_off.limiter == "off"


def test_windowed_controls_admit_the_donor_default_like_accepted_main():
    """Correction (Root P1, 2026-12-23): no control-level Windowed+donor gate. The Windowed bucket route keeps main's donor
    default; Windowed + floating vertical + donor is refused by the event constructor (tests in the windowed_donor module)."""
    assert PondEventControl(bed_storage="windowed").validated().hydraulic.limiter == "donor"
    assert PondEventControl(bed_storage="windowed", hydraulic=HydraulicControl(limiter="off")).validated()


# ------------------------------------------------------------------------- bind_shape refusals (composition order)
@pytest.fixture(scope="module")
def owner():
    from sbuild import make

    *_rest, owner = make("local_inertial")
    return owner


def _fresh(owner):
    return fp.FloatingPondVertical(owner, available_bytes_fn=lambda: 1 << 40)


@pytest.mark.parametrize("control, message", [
    (SimpleNamespace(limiter="bogus"), "surface limiter must be 'off' or 'donor'"),   # main's published refusal wins
    (SimpleNamespace(limiter="donor"), "supported HydraulicControl"),                  # lineage type refusal still applies
    (SimpleNamespace(limiter="off"), "supported HydraulicControl"),
    (object(), "supported HydraulicControl"),                                          # no limiter attribute -> "off"
])
def test_bind_shape_refuses_foreign_controls_atomically(owner, control, message):
    v = _fresh(owner)
    with pytest.raises(fp.FloatingPondError, match=message):
        v.bind_shape((3, 4), control)
    assert v.shape is None and not v.__dict__.get("_bound_kinds") and v.surface_kind is None


def test_bind_shape_still_admits_genuine_controls(owner):
    v = _fresh(owner)
    v.bind_shape((3, 4), HydraulicControl(limiter="off"))
    v.bind_shape((3, 4), HydraulicControl())  # donor default on the same vertical: conservative max model
    assert set(v._bound_kinds) == {"router", "router:donor"} and v._donor_bound


# ------------------------------------------------------------------------------------------ source descriptors
def test_historical_descriptor_pins_are_unchanged_and_new_ones_are_distinct():
    assert ncp.PACKAGE_DIGEST == NATIVE9F_DIGEST and ncp.PACKAGE_FILE_COUNT == 412
    mods = {}
    import importlib
    for name, commit in HISTORICAL_COMMITS.items():
        mod = importlib.import_module(f"maple_syrup.{name}")
        assert mod.PINS["commit"] == commit, name
        mods[name] = mod
    digests = [m.PINS["package_digest"] for m in mods.values()] + [NATIVE9F_DIGEST]
    assert len(set(digests)) == len(digests)  # no descriptor retags another source
    assert CURRENT_ACCEPTED_MAPLE_DIGEST not in digests  # no HISTORICAL descriptor was rebound to the current source
    from maple_syrup import native_maple_terrain_20261222 as cur
    assert cur.PINS["commit"] == CURRENT_ACCEPTED_MAPLE_COMMIT and cur.PINS["package_digest"] == CURRENT_ACCEPTED_MAPLE_DIGEST
    assert cur.PINS["package_file_count"] == 470 and len(cur.PINS["compiled_fields"]) == 49 and len(cur.PINS["resolved_fields"]) == 26
    assert cur.PINS["resolved_fields"][-1] == "fixed_base_admission" and "fixed_base_admission" in cur.PINS["compiled_fields"]


def test_only_the_current_profile_reads_the_resolved_fixed_base_record():
    from maple_syrup import native_maple_terrain_20261222 as cur
    assert set(ncp._FIXED_BASE_ROUTES_BY_PROFILE) == {cur.PROFILE_NAME, cur.CUDA_PROFILE_NAME}
    assert ncp._FIXED_BASE_ROUTES_BY_PROFILE[cur.PROFILE_NAME] == ("raster_base", "flat_plane", "ramp_along_nonperiodic_axes_only")
    assert "periodic_ramp_aerodynamic_detrending" not in cur.ADMITTED_FIXED_BASE_ROUTES
    for name in ("TERRAIN_PROFILE_NAME", "UPDATED_TERRAIN_PROFILE_NAME", "MANUAL_TERRAIN_PROFILE_NAME", "LATEST_TERRAIN_PROFILE_NAME"):
        assert ncp._check_resolved_fixed_base_admission(object(), getattr(ncp, name), "t") is None  # never read for older sources


@pytest.mark.parametrize("name", ["native_maple_terrain_20261123", "native_maple_terrain_20261203",
                                  "native_maple_terrain_20261205", "native_maple_terrain_20261210",
                                  "native_maple_terrain_20261222"])
def test_terrain_profile_dispatch_is_one_to_one_and_registry_consistent(name):
    import importlib
    mod = importlib.import_module(f"maple_syrup.{name}")
    stamp = name.rsplit("_", 1)[-1]
    assert ncp._profile_pins(mod.PROFILE_NAME) is mod.PINS
    assert ncp._profile_pins(mod.CUDA_PROFILE_NAME) is mod.PINS
    assert ncp._is_terrain(mod.PROFILE_NAME) and ncp._is_terrain(mod.CUDA_PROFILE_NAME)
    # Dense CPU admission is keyed by the native case profile and names this stamp's dense profile only
    assert ndp._DENSE_PROFILE_BY_ADMISSION[mod.PROFILE_NAME] == mod.DENSE_PROFILE_NAME
    dense_cuda, family = ndc._CUDA_ADMISSIONS[mod.CUDA_PROFILE_NAME]
    assert dense_cuda == mod.DENSE_CUDA_PROFILE_NAME and family == getattr(dcs, f"PROFILE_NATIVE_TERRAIN_{stamp}")
    # independently cross-checked: the CUDA source registry pins exactly this descriptor's package digest
    assert dcs._REGISTRY[family]["package_sha256"] == mod.PINS["package_digest"]
    assert dcs._REGISTRY[family]["family"] == f"native_terrain_{stamp}"


def test_default_source_profile_is_still_the_historical_native9f():
    import inspect
    assert inspect.signature(ncp.verify_source_profile).parameters["profile"].default == ncp.PROFILE_NAME
    assert ncp._profile_pins(ncp.PROFILE_NAME)["package_digest"] == NATIVE9F_DIGEST
    assert not ncp._is_terrain(ncp.PROFILE_NAME)
    with pytest.raises(ncp.NativeCaseProfileError, match="unknown native source profile"):
        ncp._profile_pins("native_maple_current_4b90cbaf_cpu_v1")  # only the exact named profile exists; no alias/fallback
    assert ncp.CURRENT_TERRAIN_PROFILE_NAME == "native_maple_terrain_20261222_case_latitude_cpu_v1"
    assert ncp._profile_pins(ncp.CURRENT_TERRAIN_PROFILE_NAME)["package_digest"] == CURRENT_ACCEPTED_MAPLE_DIGEST


# -------------------------------------------------------------------------------------------- C64 gate / opt-ins
def test_c64_device_module_is_gated_in_the_device_lane_with_its_own_root_fixture():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("_syrup_root_conftest_recon", root / "conftest.py")
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    rel = "tests/conservative_water/test_windowed_shared_device_c64_qualification.py"
    assert harness.GATED_MODULES[rel] == "device"
    assert harness.ROOT_ISSUED_FIXTURES[rel] == ("device_water_c64_qualification_budget",)
    assert rel in harness.not_selected_for("none") and rel in harness.not_selected_for("cpu")


def test_old_small_entries_refuse_the_c64_context_kind():
    import inspect
    from maple_syrup import windowed_shared_bed_device as device

    src = inspect.getsource(device.produce_device_water_phase)
    assert "C64_requires_separate_qualification_producer" in src
    assert hasattr(device, "WindowedDeviceWaterC64Context") and hasattr(device, "DeviceWaterC64QualificationBudget")


def test_lineage_water_options_are_opt_in_by_default():
    import inspect
    from maple_syrup import experimental_hydrology as eh
    from maple_syrup import pond_network as pn

    assert inspect.signature(eh.build_local_inertial_geometry).parameters["open_face_exterior_elevation_m"].default is None
    assert inspect.signature(pn.build_pond_topology).parameters["exterior_face_elevation_m"].default is None
    from maple_syrup import floating_soil_layers as fsl
    from maple_syrup import subsurface as ss
    assert fsl.FLOATING_BOTTOM_DRAINAGE_MODES == (*ss.BOTTOM_DRAINAGE_MODES, "open_through_base")
    assert "open_through_base" not in ss.BOTTOM_DRAINAGE_MODES  # never a legacy/default mode
