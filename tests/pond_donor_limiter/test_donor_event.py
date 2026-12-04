"""Genuine integrated PondEvent with the opt-in donor limiter on an ACTUAL MAPLE bed (native constructors, no fabricated state): default-off invariance,
the donor event through a REAL net-elevation terrain refresh/reroute (the bed crosses the 0.00075 m trigger), same-source checkpoint/restart continuation across
that refresh, and refusal of an off/donor/weight mismatch before any state is built. NOTE: the small native fixtures never limit a cell (no thin-film drying
with stale momentum occurs in them), so the limiter ACTIVATION is proven in test_donor_component.py (standalone real solvers) and, at Plot 1 scale, only in
the labelled harness observations; here the donor event must equal the off event bit for bit while exposing `limited_cells == 0`."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pond_event"))
import pond_helpers as ph  # noqa: E402

from maple_syrup import pond_checkpoint as pc  # noqa: E402
from maple_syrup.experimental_hydrology import HydraulicControl, damped_control  # noqa: E402
from maple_syrup.experimental_storm import ExperimentalControl  # noqa: E402
from maple_syrup.pond_event import PondEventControl  # noqa: E402
from maple_syrup.rainfall import constant_rainfall  # noqa: E402

IDENT = {"test": "donor_limiter"}


@pytest.fixture(params=["numpy", "numba"])
def backend(request):
    if request.param == "numba":
        pytest.importorskip("numba")
    return request.param


def hyd(limiter, weight=1.0):
    if weight == 1.0:
        return HydraulicControl(friction_treatment="implicit_quadratic", limiter=limiter)
    return damped_control(weight, friction_treatment="implicit_quadratic", limiter=limiter)


def build(backend, limiter, weight=1.0, *, rain_end=90.0):
    be = SimpleNamespace(hydraulics=backend, xp=np)
    bed, ctx = ph.make_bed(ph.basin(), depth=0.0)
    topo = ph.make_topology(bed, [(1, 4, 0, 1)], drop=0.02)
    ctl = PondEventControl(backend=backend, time=ExperimentalControl(max_dt_s=0.2, min_dt_s=1 / 1024, max_retries=12, max_steps=50_000), hydraulic=hyd(limiter, weight))
    ev = ph.make_event(bed, ctx, topo, backend=be, schedule=constant_rainfall(0.0, rain_end, 300.0), splash=True, control=ctl)
    return ev, ev.initial_state(bed, np.zeros(ev.shape)), bed


def walk(value, prefix, out):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            walk(getattr(value, f.name), f"{prefix}.{f.name}", out)
    elif isinstance(value, (tuple, list)):
        for i, x in enumerate(value):
            walk(x, f"{prefix}[{i}]", out)
    elif isinstance(value, dict):
        for k, x in value.items():
            walk(x, f"{prefix}[{k!r}]", out)
    elif isinstance(value, np.ndarray) or (hasattr(value, "shape") and hasattr(value, "dtype")):
        out[prefix] = np.asarray(value).tobytes()
    elif isinstance(value, (int, float, str, bool, type(None))):
        out[prefix] = repr(value).encode()


def snap(state):
    out = {}
    for name in ("hydraulic", "bed", "sediment_velocity_m_s", "phase_fraction", "phase_position_m", "held_source_m", "datum", "water", "sediment", "counters", "quiet", "topology"):
        walk(getattr(state, name), name, out)
    return out


def test_donor_event_equals_the_default_event_bit_for_bit_while_no_cell_is_limited(backend):
    ev0, s0, _ = build(backend, "off")
    ev1, s1, _ = build(backend, "donor")
    assert ev0.config_sha256 != ev1.config_sha256  # distinct recorded identities
    for t in (20.0, 40.0):
        r0, r1 = ev0.evolve(s0, t), ev1.evolve(s1, t)
        s0, s1 = r0.state, r1.state
        assert "limited_cells" not in r0.last_record.metrics  # default-off records are unchanged
        assert r1.last_record.metrics["limited_cells"] == 0 and r1.last_record.metrics["limited_volume_m3"] == 0.0
    a, b = snap(s0), snap(s1)
    diff = [k for k in a if a[k] != b[k]]
    assert not diff, diff[:5]
    for ev, s in ((ev0, s0), (ev1, s1)):
        au = ev.audit(s)
        assert au["water"]["closes"] and au["sediment"]["closes"]


@pytest.mark.parametrize("weight", [1.0, 0.99])
def test_donor_event_through_a_real_reroute_and_same_source_restart(tmp_path, backend, weight):
    ev, st, _ = build(backend, "donor", weight)
    r = ev.evolve(st, 110.0)
    assert r.reached_target
    st = r.state
    assert st.counters.n_refreshes >= 1 and st.topology.generation >= 1  # the actual net-elevation trigger (0.00075 m) was crossed
    assert st.counters.n_net_elevation_commits >= 1  # a genuine net-threshold commit, not forced accounting alone
    au = ev.audit(st)
    assert au["water"]["closes"] and au["sediment"]["closes"]
    ck = tmp_path / "ck"
    pc.save_pond_checkpoint(ck, st, ev, IDENT)
    ref = ev.evolve(st, 120.0).state
    ev2, _s0, _b = build(backend, "donor", weight)
    got = pc.load_pond_checkpoint(ck, ev2, IDENT)
    assert snap(got) == snap(st)
    cont = ev2.evolve(got, 120.0).state
    a, b = snap(ref), snap(cont)
    assert not [k for k in a if a[k] != b[k]]
    # mismatching options are refused BEFORE any state is produced
    for other in (("off", weight), ("donor", 0.9 if weight == 1.0 else 1.0)):
        evo, *_ = build(backend, other[0], other[1])
        with pytest.raises(pc.PondCheckpointError):
            pc.load_pond_checkpoint(ck, evo, IDENT)
