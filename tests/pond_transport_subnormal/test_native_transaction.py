"""Actual native pickup/transport/deposit/export and phase reconciliation on a three-cell bed.

These are bounded synthetic mechanical cases, with prescribed v/r, not validation of physical erosion rates.
The native bed builder is reused from the existing pond suite; no bed or transport physics is copied.
"""
from dataclasses import replace
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from maple_syrup.pond_bed import pickup_transport_deposit
from maple_syrup.pond_event import composite_mobile_balance
from maple_syrup.pond_transport import empty_phase_state, face_network_from_pond_topology, pond_transport_step
from maple_syrup.sediment_event import _PhaseReconcileInputs, _reconcile_phase_inputs
from maple_syrup.sediment_transport import water_demand_from_transport


def _helpers():
    path = Path(__file__).resolve().parents[1] / "pond_event" / "pond_helpers.py"
    name = "_pond_subnormal_native_helpers"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _host(a):
    return np.asarray(a) if isinstance(a, (np.ndarray, np.generic)) else np.asarray(a.get())


@pytest.mark.parametrize("backend", ["numpy", pytest.param("cupy", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("kind", ["source_decay", "arrival_decay", "export"])
def test_genuine_native_transaction_reconciliation_and_composite(backend, kind):
    if backend == "numpy":
        xp = np
    else:
        import cupy as xp
        assert xp.cuda.runtime.getDeviceCount() > 0  # no selected qualification skips
    h = _helpers()
    u = float(np.nextafter(0.0, 1.0))
    source = 2 if kind == "export" else 0
    M = np.zeros((1, 3, 6)); M[0, source, 0] = 3 * u
    bed, ctx = h.make_bed(h.plane(1, 3), depth=0.03, mobile=M, xp=xp)
    topo = h.make_topology(bed, h.east_outlets(1, 3))
    net = face_network_from_pond_topology(topo, xp=xp)
    phase = empty_phase_state((1, 3), 6, 1, 0.5, xp=xp)
    x = _host(phase.position_m).copy()
    x[0, source, 0, 0] = 0.0 if kind == "source_decay" else 0.4375
    phase = replace(phase, position_m=xp.asarray(x))
    vx = np.zeros((1, 4)); vx[:, 1:] = 1.0
    vy, zero = xp.zeros((2, 3)), xp.zeros_like(bed.water.mobile_mass_by_cell_class_kg)
    R = np.zeros_like(M)
    if kind == "source_decay": R[0, 0] = math.log(2.0) / 0.125
    elif kind == "arrival_decay": R[0, 1] = math.log(2.0) / 0.0625
    velocity, rate = xp.ones_like(zero), xp.asarray(R)
    holder = {}

    def transport(actual):
        out = pond_transport_step(net, bed.water.mobile_mass_by_cell_class_kg, phase,
                                  actual.actual_removal_by_cell_class_kg, velocity, rate,
                                  xp.zeros_like(zero, dtype=xp.bool_), xp.asarray(vx), vy, 0.125)
        holder["out"] = out
        return out.transport.mobile_after_transfer_kg, water_demand_from_transport(out.transport, zero)

    after, pick, dep = pickup_transport_deposit(bed, ctx, bed.water.depth_m, zero, transport)
    out = holder["out"]; t = out.transport
    inputs = _PhaseReconcileInputs(False, t.mobile_after_transfer_kg, t.deposition_request_kg,
                                   t.export_request_kg, out.mobile_remaining_kg, out.phase_after)
    phase2, diagnostics = _reconcile_phase_inputs(inputs, after.water.mobile_mass_by_cell_class_kg, xp)
    assert phase2.n_bins == 1 and float(_host(diagnostics["residual_max_kg"])) == 0.0
    actual_deposit, actual_export = _host(dep.deposition_by_cell_class_kg), _host(dep.boundary_export_by_class_kg)
    np.testing.assert_array_equal(actual_deposit, _host(t.deposition_request_kg))
    assert actual_export.sum() == (3 * u if kind == "export" else 0.0)
    assert actual_deposit.sum() == (0.0 if kind == "export" else 2 * u)
    wet = dict(x_net=t.x_face_net_kg, y_net=t.y_face_net_kg, x_gross=t.x_face_gross_kg,
               y_gross=t.y_face_gross_kg, mobile_before=bed.water.mobile_mass_by_cell_class_kg,
               before=bed.water.mobile_mass_by_cell_class_kg + pick.actual_removal_by_cell_class_kg,
               mobile_after_transfer=t.mobile_after_transfer_kg, internal_in=t.internal_transfer_in_kg,
               internal_out=t.internal_transfer_out_kg, n_substeps=1, n_bins=1)
    balance = composite_mobile_balance(xp, mobile_old=bed.water.mobile_mass_by_cell_class_kg,
                                        mobile_new=after.water.mobile_mass_by_cell_class_kg,
                                        pick_wet=pick.actual_removal_by_cell_class_kg, pick_splash=zero,
                                        dep_wet=dep.deposition_by_cell_class_kg, dep_splash=zero, wet=wet)
    assert not _host(balance["residual"]).any()
    assert (_host(balance["excess"]) <= 0.0).all()
    # Native transaction/phase reconciliation has not consumed or mutated the old accepted bed.
    assert _host(bed.water.mobile_mass_by_cell_class_kg).tobytes() == M.tobytes()
    assert _host(after.water.mobile_mass_by_cell_class_kg).sum() + actual_deposit.sum() + actual_export.sum() == M.sum()
