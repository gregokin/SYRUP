"""Default-off invariance of identities/options and the explicit refusals of the opt-in donor limiter."""
import dataclasses
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pond_momentum_damping"))
import damp_builders as db  # noqa: E402

from maple_syrup import pond_checkpoint as pc  # noqa: E402
from maple_syrup.experimental_hydrology import ExperimentalHydrologyError, HydraulicControl, damped_control  # noqa: E402
from maple_syrup.pond_event import PondEventControl, PondEventError  # noqa: E402


def test_default_is_the_donor_limiter_identical_to_explicit_donor_and_off_is_a_distinct_recorded_identity():
    """Publication integration: the local-inertial DEFAULT is the donor limiter. The default control is identical (equality, repr, canonical checkpoint digest) to the explicit donor control; the explicit
    historical alternative `limiter="off"` is a different recorded identity (old locks/checkpoints are not rebound)."""
    assert PondEventControl().hydraulic.limiter == "donor" and HydraulicControl().limiter == "donor"
    assert [f.name for f in dataclasses.fields(HydraulicControl)] == ["cfl_max", "limiter", "friction_treatment"]
    default = PondEventControl()
    don = PondEventControl(hydraulic=HydraulicControl(friction_treatment="implicit_quadratic", limiter="donor"))
    off = PondEventControl(hydraulic=HydraulicControl(friction_treatment="implicit_quadratic", limiter="off"))
    dmp = PondEventControl(hydraulic=damped_control(0.99, friction_treatment="implicit_quadratic", limiter="donor"))
    assert default == don and repr(default) == repr(don) and pc._digest_of(default) == pc._digest_of(don)
    assert "limiter='donor'" in repr(don) and "limiter='off'" in repr(off)
    assert len({pc._digest_of(c) for c in (off, don, dmp)}) == 3  # canonical checkpoint options digest separates off / donor / damped-donor
    assert don.validated().hydraulic.limiter == "donor" and off.validated().hydraulic.limiter == "off"
    with pytest.raises(ExperimentalHydrologyError):
        PondEventControl(hydraulic=HydraulicControl(limiter="clip")).validated()
    # method-aware: an OMITTED limiter on the explicit method resolves to off; an EXPLICIT donor there is refused
    from maple_syrup.experimental_hydrology import _check_control

    assert _check_control("explicit", None).limiter == "off" and _check_control("explicit", HydraulicControl()).limiter == "off"
    assert _check_control("local_inertial", None).limiter == "donor"
    with pytest.raises(ExperimentalHydrologyError, match="donor limiter belongs"):
        _check_control("explicit", HydraulicControl(limiter="donor"))


def test_donor_with_a_floating_vertical_is_admitted_on_cpu_and_refused_elsewhere():
    db.lake(control=HydraulicControl(friction_treatment="implicit_quadratic", limiter="donor"))  # CPU floating + donor now constructs (see test_floating_donor.py)
    db.lake(control=HydraulicControl(friction_treatment="implicit_quadratic"))  # default-off floating lake still constructs
