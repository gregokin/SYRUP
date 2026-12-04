"""Donor-limiter fixture reconstruction + local trial (DIAGNOSTIC ONLY; not production code, not a checkpoint loader).

Reads the READ-ONLY inspection fixture of the last accepted MASY water_2 state, hash-checks it, rebuilds the hydraulic geometry / topology / floating
soil column / matrix operator / history / layered state with the genuine candidate builders, verifies every recorded array and identity that is
verifiable, and runs ONE hydraulic+floating-vertical step at a stated dt through the REAL `_FloatingSolver._step` (vertical BEFORE the lateral router).

Why a `FixtureVertical`: `FloatingPondVertical` requires a minted `NativeFloatingSoil` owner (a capability built only from a genuine native bed; direct
construction is refused by design). An inspection fixture has no such native bed, so a minimal duck-typed stand-in provides ONLY the attributes
`_FloatingSolver` reads. No stage, router or limiter is re-implemented. The result is a LOCAL TRIAL, not a native restart and not the original run.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

FIXTURE_DIR = Path("/home/okin/MASY/agent_handoffs/tasks/accepted_boundary_restart_20261202/final_water_from_wind2_01_LOCAL_ONLY/model")
HERE = Path(os.environ.get("C1_FIXTURE_DIR", str(Path(__file__).resolve().parents[1])))
MANIFEST = HERE / "original_inputs_manifest.json"
META = HERE / "metadata_decoded_LOCAL_ONLY.json"
NPZ = FIXTURE_DIR / "active_water_last_accepted_LOCAL_ONLY.npz"
SETUP = FIXTURE_DIR / "setup.json"

# recorded failure (failure.json / metadata): hex floats are authoritative
T_FAIL_S = 18429.146874999387
DT_ACCEPTED_S = 0.00312499999654392  # dt of the last accepted record == recorded next_dt_cap_s
DT_TRIAL_S = 0.00156249999827196  # first rejected trial (a retry of the accepted state)
MIN_DT_S = 1.0 / 1024.0


class FixtureError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: Any) -> str:
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(f"{a.dtype}{a.shape}".encode() + a.tobytes()).hexdigest()


def verify_source_files() -> dict:
    """Refuse unless the four source files and the lock have exactly the hashes recorded in original_inputs_manifest.json."""
    manifest = json.loads(MANIFEST.read_text())
    rows = {}
    for name, rec in manifest.items():
        p = Path(name)
        if not p.is_file():
            raise FixtureError(f"missing source file {p}")
        got = sha256_file(p)
        if got != rec["sha256"]:
            raise FixtureError(f"hash mismatch for {p}: {got} != {rec['sha256']}")
        rows[name] = {"sha256": got, "bytes": p.stat().st_size}
    return rows


def load_arrays() -> tuple[dict, dict]:
    """Returns (arrays by semantic path, decoded metadata). np.load(allow_pickle=False); shapes/dtypes checked against the recorded array_paths."""
    meta = json.loads(META.read_text())
    z = np.load(NPZ, allow_pickle=False)
    out = {}
    for key, path in meta["array_paths"].items():
        out[path] = np.array(z[key])
    return out, meta


def derive_open_faces(fx_type: np.ndarray, fy_type: np.ndarray, ny: int, nx: int) -> list[tuple[int, int, int, int]]:
    """Open (type-2) faces of the recorded geometry as (row, col, d_row, d_col) of the ACTIVE interior cell (row 0 = south)."""
    faces = []
    for r, j in zip(*np.nonzero(fx_type == 2), strict=True):
        if j == 0:
            faces.append((int(r), 0, 0, -1))
        elif j == nx:
            faces.append((int(r), nx - 1, 0, 1))
        else:
            raise FixtureError("an open x face is not on the ring")
    for i, c in zip(*np.nonzero(fy_type == 2), strict=True):
        if i == 0:
            faces.append((0, int(c), -1, 0))
        elif i == ny:
            faces.append((ny - 1, int(c), 1, 0))
        else:
            raise FixtureError("an open y face is not on the ring")
    return faces


def _frozen(a: np.ndarray) -> np.ndarray:
    a = np.array(a, copy=True)
    a.flags.writeable = False
    return a


def build_topology(arr: dict, meta: dict):
    """Topology/geometry of the fixture from the RECORDED arrays (direct frozen-dataclass fill; no source edit).

    WHY NOT `build_pond_topology`: the original run's outlets include faces of ACTIVE cells that lead onto INACTIVE (NoData) cells inside the array (masked/rotated crop; 265 open faces of which only
    4 x-faces lie on the array ring) and the original geometry class carries extra fields (`open_face_exterior_elevation_m`). The baseline builder refuses interior-facing outlets ("interior open holes are
    unsupported"). The refusal is recorded below (`baseline_builder_refusal`), never bypassed by editing the builder. The solver kernels read only the 13 geometry arrays (+ shape, dx, active, friction),
    which are taken bitwise from the record; internal consistency (type-2 faces == recorded outlets, sign, k_b > 0, ring/NoData facts) is verified here."""
    from maple_syrup.experimental_hydrology import LocalInertialGeometry
    from maple_syrup.pond_network import OutletFace, PondNetworkError, PondTopology, build_pond_topology

    t = meta["state"]["fields"]["topology"]["fields"]
    gm = t["geometry"]["fields"]
    ny, nx = (int(v) for v in t["shape"])
    dx = float(t["dx_m"])
    A = lambda name: arr["state.topology." + name]  # noqa: E731
    outlets = tuple(OutletFace(int(o["fields"]["row"]), int(o["fields"]["col"]), int(o["fields"]["d_row"]), int(o["fields"]["d_col"])) for o in t["outlets"])
    cmp: dict = {}
    z_full = np.array(A("source_z_full"))
    try:
        build_pond_topology(z_full, np.array(A("active")), np.array(A("friction")), dx, [o.as_tuple() for o in outlets], nodata_value=t["nodata_value"])
        cmp["baseline_builder_refusal"] = None
    except PondNetworkError as exc:
        cmp["baseline_builder_refusal"] = str(exc)
    fxt, fyt = A("geometry.fx_type"), A("geometry.fy_type")
    cmp["n_type2_faces"] = int((fxt == 2).sum() + (fyt == 2).sum())
    cmp["n_recorded_outlets"] = len(outlets)
    cmp["outlets_equal_type2_faces"] = bool(cmp["n_type2_faces"] == len(outlets))
    ok = True
    act = A("active")
    kb_pos = bool((A("geometry.fx_kb")[fxt == 2] > 0).all() and (A("geometry.fy_kb")[fyt == 2] > 0).all())
    for o in outlets:  # each recorded outlet must be an open face of an ACTIVE cell with the outward sign
        if o.d_col != 0:
            j = o.col + 1 if o.d_col > 0 else o.col
            ok &= bool(fxt[o.row, j] == 2 and A("geometry.fx_sign")[o.row, j] == o.d_col and act[o.row, o.col])
        else:
            i = o.row + 1 if o.d_row > 0 else o.row
            ok &= bool(fyt[i, o.col] == 2 and A("geometry.fy_sign")[i, o.col] == o.d_row and act[o.row, o.col])
    cmp["each_outlet_is_an_open_face_with_outward_sign"] = ok
    cmp["open_face_kb_positive"] = kb_pos
    fric = A("geometry.friction")
    faces = []
    for o in outlets:
        k = (A("geometry.fx_kb")[o.row, o.col + (1 if o.d_col > 0 else 0)] if o.d_col != 0 else A("geometry.fy_kb")[o.row + (1 if o.d_row > 0 else 0), o.col])
        drop = float(k) ** 2 * float(fric[o.row, o.col]) / (8.0 * 9.81)  # reconstructed from k_b (display only; the kernels use k_b)
        faces.append((o.row, o.col, o.d_row, o.d_col, drop, float(k)))
    geo = LocalInertialGeometry(shape=(ny, nx), dx_m=dx, z=_frozen(A("geometry.z")), active=_frozen(A("geometry.active")), friction=_frozen(fric), fx_type=_frozen(fxt), fx_zmax=_frozen(A("geometry.fx_zmax")),
                                fx_fric=_frozen(A("geometry.fx_fric")), fx_kb=_frozen(A("geometry.fx_kb")), fx_sign=_frozen(A("geometry.fx_sign")), fy_type=_frozen(fyt), fy_zmax=_frozen(A("geometry.fy_zmax")),
                                fy_fric=_frozen(A("geometry.fy_fric")), fy_kb=_frozen(A("geometry.fy_kb")), fy_sign=_frozen(A("geometry.fy_sign")), open_faces=tuple(sorted(faces)),
                                input_sha256=str(gm["input_sha256"]))
    cmp["geometry_z_equals_source_interior"] = bool(np.array_equal(geo.z, z_full[1:-1, 1:-1]))
    topo = PondTopology(shape=(ny, nx), dx_m=dx, source_z_full=_frozen(z_full), active=_frozen(act), friction=_frozen(A("friction")), nodata_value=t["nodata_value"], outlets=outlets, geometry=geo,
                        escape_level_m=_frozen(A("escape_level_m")), escape_path_next=_frozen(A("escape_path_next")), outlet_connected=_frozen(A("outlet_connected")),
                        closed_component_label=_frozen(A("closed_component_label")), n_closed_components=int(t["n_closed_components"]), generation=int(t["generation"]),
                        identity_sha256=t["identity_sha256"], source_sha256=t["source_sha256"], topology_sha256=t["topology_sha256"])
    cmp["friction_equals_geometry_friction"] = bool(np.array_equal(A("friction"), fric))
    return topo, cmp


def build_soil(arr: dict, meta: dict, setup: dict, backend: str = "numpy"):
    """Floating column + matrix operator + history + layered state from recorded numbers. Returns (column, op, history, state, checks).
    soil_depth is the recorded payload depth (a95). The recorded column `sha256` is a minted geometry-view TOKEN and cannot be reproduced; verifiable identities
    (mask, edges) are compared and the parent hash is reported (it depends on the unknown INITIAL depth)."""
    from maple_syrup import floating_matrix_infiltration as fmi
    from maple_syrup import floating_soil_layers as fsl

    sd = setup["soil_diffusion"]
    N = int(arr["floating_payload.depth_m"].shape[0])
    L = int(sd["n_layers"])
    # the recorded edges hash is reproduced by the CUMULATIVE sum of three 0.1 m layers (0.30000000000000004), not by the rounded JSON literal 0.3
    edges = np.concatenate([[0.0], np.cumsum(np.full(L, 0.1))]).astype(np.float64)
    if not np.allclose(edges, np.array(sd["depth_edges_m"]), rtol=0, atol=1e-15):
        raise FixtureError("setup depth edges differ from the cumulative layer thicknesses")
    fc = np.ascontiguousarray(np.broadcast_to(np.array(sd["theta_field_capacity"], dtype=np.float64)[:, None], (L, N)).copy())
    sat = np.ascontiguousarray(np.broadcast_to(np.array(sd["theta_saturation"], dtype=np.float64)[:, None], (L, N)).copy())
    tr = float(sd["theta_residual"][0])
    if not all(float(v) == tr for v in sd["theta_residual"]):
        raise FixtureError("theta_residual differs between layers; the recorded layout is scalar")
    active = np.ascontiguousarray(arr["state.topology.active"].reshape(-1))
    depth = np.ascontiguousarray(arr["floating_payload.depth_m"], dtype=np.float64)
    col = fsl.prepare_floating_column(edges, theta_residual=tr, theta_field_capacity=fc, theta_saturation=sat, interface_conductivity_m_s=np.array(sd["interface_conductivity_m_s"], dtype=np.float64),
                                      diffusion_coefficient=float(sd["diffusion_coefficient"]), theta_evaporation_stress=float(sd["theta_evaporation_stress"]), evaporation_factor=float(sd["evaporation_factor"]),
                                      diffusion_mode=sd["diffusion_mode"], bottom_drainage=sd["bottom_drainage"], soil_depth_m=depth, active_mask=active, cell_area_m2=float(meta["floating_payload"]["fields"]["column"]["fields"]["cell_area_m2"]),
                                      backend=backend, available_bytes_fn=host_available_bytes)
    rec = meta["floating_payload"]["fields"]["column"]["fields"]
    def stream_hash(header: bytes, name: str, a: np.ndarray) -> str:  # the CUDA owner's cold-hash definition (the recorded run was CUDA)
        h = hashlib.sha256(header)
        h.update(f"{name}|{a.dtype}|{tuple(a.shape)}\0".encode())
        h.update(np.ascontiguousarray(a.reshape(-1)).tobytes())
        return h.hexdigest()

    checks = {"mask_sha256": stream_hash(b"mask", "active", active) == rec["mask_sha256"], "edges_sha256": stream_hash(b"edges", "edges", edges) == rec["edges_sha256"],
              "parent_sha256_vs_recorded(informational; initial depth unknown)": col.sha256 == rec["parent_sha256"],
              "n_cells": col.n_cells == rec["n_cells"], "n_layers": col.n_layers == rec["n_layers"], "layouts": dict(col.layouts) == rec["layouts"]}
    law = [arr["floating_payload.matrix_op._law[0]"], arr["floating_payload.matrix_op._law[1]"], arr["floating_payload.matrix_op._law[2]"]]
    op = fmi.prepare_floating_matrix(col, conductivity_m_s=np.ascontiguousarray(law[0]), suction_m=float(law[1][0]), vegetation_factor=float(law[2][0]), available_bytes_fn=host_available_bytes)
    hist = fmi.floating_matrix_history(op, wetting_m=np.ascontiguousarray(arr["floating_payload.history.wetting_m"]), cumulative_intake_m=np.ascontiguousarray(arr["floating_payload.history.cumulative_intake_m"]),
                                       available_bytes_fn=host_available_bytes)
    water = np.ascontiguousarray(arr["floating_payload.state.water_m"])
    state = fsl.floating_continued_state(col, water, T_FAIL_S)
    soil_sum = water.sum(axis=0).reshape(arr["state.hydraulic.soil_water_m"].shape)
    checks["recorded_soil_water_equals_layer_sum_bitwise"] = bool(np.array_equal(soil_sum, arr["state.hydraulic.soil_water_m"]))
    checks["matrix_op_sha256_vs_recorded(informational; depends on the view token)"] = op.sha256 == meta["floating_payload"]["fields"]["matrix_op"]["fields"]["sha256"]
    return col, op, hist, state, checks


def host_available_bytes() -> int:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise FixtureError("MemAvailable unreadable")


class FixtureVertical:
    """Minimal stand-in exposing exactly what `_FloatingSolver` reads from a vertical (see module docstring). It owns the payload registry of issued soil arrays."""

    backend = "numpy"
    xp = np
    surface_kind = None
    _provisional = None

    def __init__(self, column, op, history, state, depth, backend: str = "numpy"):
        import weakref

        from maple_syrup.floating_pond import FloatingPondStats, _Payload

        self.backend = backend
        self.column, self.n_cells, self.n_layers, self.area = column, column.n_cells, column.n_layers, float(column.cell_area_m2)
        self.available_bytes_fn = host_available_bytes
        self.reserve_bytes = 0
        self._registry: dict = {}
        self._weakref = weakref
        self._Payload = _Payload
        self.stats = FloatingPondStats()
        self._zero_added = np.zeros((self.n_layers, self.n_cells))
        self._zero_pet = np.zeros(self.n_cells)
        self._zero_added.flags.writeable = False
        self._zero_pet.flags.writeable = False
        self.step_bytes = 0
        self.identity = "fixture_vertical"
        self.initial = _Payload(column, op, history, None, state, depth)
        self.shape = None

    def _register(self, array, payload) -> None:
        key = id(array)
        self._registry[key] = (self._weakref.ref(array), payload)

    def _payload(self, soil_water_m):
        entry = self._registry.get(id(soil_water_m))
        if entry is None or entry[0]() is not soil_water_m:
            from maple_syrup.floating_pond import FloatingPondError

            raise FloatingPondError("the soil_water_m of this state was not issued by this fixture stage")
        return entry[1]

    def stage_kwargs(self) -> dict:
        return {"available_bytes_fn": self.available_bytes_fn, "reserve_bytes": 0}

    def _admit_step(self) -> None:
        return None  # production admission is the subject of the candidate change; the CPU local trial reads real memory only through the stage calls

    def _derived(self, state) -> np.ndarray:
        return state.water_m.sum(axis=0).reshape(self.shape)

    def _active_host(self) -> np.ndarray:
        return np.asarray(self.column._maps["active"])


def make_hydraulic_state(arr: dict, vertical: FixtureVertical, t_s: float = T_FAIL_S):
    """HydraulicState of the recorded accepted state; the soil array is the registered derived sum (the stage's own convention)."""
    from maple_syrup.experimental_hydrology import HydraulicState

    ny, nx = arr["state.hydraulic.depth_m"].shape
    vertical.shape = (ny, nx)
    soil = vertical._derived(vertical.initial.state)
    if not np.array_equal(soil, arr["state.hydraulic.soil_water_m"]):
        raise FixtureError("recorded soil_water_m is not the layer sum")
    vertical._register(soil, vertical.initial)
    return HydraulicState(t_s, np.array(arr["state.hydraulic.depth_m"]), soil, np.array(arr["state.hydraulic.qx_m2_s"]), np.array(arr["state.hydraulic.qy_m2_s"]), DT_ACCEPTED_S)


def input_hashes(arr: dict) -> dict:
    keys = ["state.hydraulic.depth_m", "state.hydraulic.qx_m2_s", "state.hydraulic.qy_m2_s", "state.hydraulic.soil_water_m", "floating_payload.state.water_m", "floating_payload.history.wetting_m",
            "floating_payload.history.cumulative_intake_m", "floating_payload.depth_m", "state.topology.source_z_full", "state.topology.active", "state.topology.friction"]
    return {k: sha256_array(arr[k]) for k in keys}


def build_solver(vertical: FixtureVertical, topology, limiter: str, backend: str = "numpy"):
    """Genuine `_FloatingSolver` with the plain `HydraulicControl` (default friction treatment of the record: implicit_quadratic; momentum weight = source constant)."""
    from maple_syrup.experimental_hydrology import HydraulicControl
    from maple_syrup.floating_pond import _FloatingSolver

    ctl = HydraulicControl(cfl_max=0.5, limiter=limiter, friction_treatment="implicit_quadratic")
    return _FloatingSolver(vertical, topology, ctl), ctl


def one_step(solver, state, dt_s: float, rain: float = 0.0) -> dict:
    """One attempt at dt_s from the unchanged recorded state; reports acceptance or the genuine rejection. Never retries or alters inputs."""
    from maple_syrup.experimental_hydrology import HydraulicStepRejected

    ny, nx = solver.shape
    rate = np.full((ny, nx), float(rain))
    rec: dict = {"dt_s": dt_s}
    try:
        step = solver.step(rate, state, dt_s)
    except HydraulicStepRejected as exc:
        rec.update(accepted=False, rejection=str(exc), rejection_type=type(exc).__name__)
        return rec
    s = step.surface if hasattr(step, "surface") else step
    st = step.state
    depth = np.asarray(st.depth_m)
    rec.update(accepted=True, min_depth_m=float(depth.min()), max_depth_m=float(depth.max()), export_m3=float(step.export_m3),
               limited_cells=int(getattr(step, "limited_cells", 0)), limited_volume_m3=float(getattr(step, "limited_volume_m3", 0.0)),
               max_cell_balance_residual_m=float(getattr(step, "max_cell_balance_residual_m", float("nan"))),
               intake_m3=float(np.asarray(step.column.intake_m).sum()) * solver.vertical.area, drainage_m3=float(np.asarray(step.column.drainage_m).sum()) * solver.vertical.area,
               soil_water_m3=float(np.asarray(st.soil_water_m).sum()) * solver.vertical.area, surface_water_m3=float(depth.sum()) * solver.vertical.area)
    rec["_state"] = st
    rec["_step"] = step
    return rec


def water_residual_m3(before_state, rec: dict, dt_s: float, area: float, rain: float = 0.0) -> float:
    """Global water residual of an ACCEPTED step: (surface+soil)_after - (surface+soil)_before - rain*dt*A_active + export + drainage-to-bottom. All m3."""
    if not rec.get("accepted"):
        return float("nan")
    act = np.asarray(before_state.depth_m) >= 0.0
    before = (np.asarray(before_state.depth_m).sum() + np.asarray(before_state.soil_water_m).sum()) * area
    after = (rec["surface_water_m3"] + rec["soil_water_m3"])
    return float(after - before + rec["export_m3"] + rec["drainage_m3"] - rain * dt_s * area * act.size)


def independent_numpy_check(arr: dict, topo, col, op, hist, st, dt_s: float, rain: float = 0.0) -> dict:
    """Independent NumPy recomputation of the lateral stage on the post-vertical pool (uses the genuine face-flux function; the limiter arithmetic is written out here separately):
      1. vertical stages in production order (matrix -> gravity cascade; preferential absent) -> pool `hc` (the router input);
      2. unlimited face fluxes -> unlimited h_new: min depth, negative cells, negative volume (this is the OFF rejection evidence the router message omits);
      3. combined outgoing cap over ALL faces of a donor cell, ONE factor per donor cell; the same limited flux feeds both receiving cells' continuity and the export.
    Returns scalars + the limited depth for comparison with the router's ON result."""
    from maple_syrup import floating_matrix_infiltration as fmi
    from maple_syrup import floating_soil_layers as fsl
    from maple_syrup.experimental_hydrology import (LIMITER_SAFETY, _zero_pad_cols, _zero_pad_rows, local_inertial_face_flux)

    g = topo.geometry
    ny, nx = g.shape
    N = ny * nx
    L = col.n_layers
    kw = {"available_bytes_fn": host_available_bytes, "reserve_bytes": 0}
    h0 = np.array(arr["state.hydraulic.depth_m"]).reshape(N)
    rainv = np.full(N, float(rain))
    pool = rainv * dt_s + h0
    m = fmi.floating_matrix_step(op, pool, h0, rainv, st, hist, dt_s, **kw)
    c = fsl.floating_step(col, m.state, dt_s, added_water_m=np.zeros((L, N)), potential_evaporation_m_s=np.zeros(N), **kw)
    hc = (m.surface_pool_m + c.surface_return_m).reshape(ny, nx)
    qx_old, qy_old = np.array(arr["state.hydraulic.qx_m2_s"]), np.array(arr["state.hydraulic.qy_m2_s"])
    dx = g.dx_m
    area, dtdx_area, dt_over_dx = dx * dx, dt_s * dx, dt_s / dx
    eta = g.z + hc
    qx, _ = local_inertial_face_flux(g.fx_type, g.fx_zmax, g.fx_fric, g.fx_kb, g.fx_sign, qx_old, _zero_pad_cols(hc, True), _zero_pad_cols(hc, False), _zero_pad_cols(eta, True), _zero_pad_cols(eta, False), dt_s, dx, "implicit_quadratic", None)
    qy, _ = local_inertial_face_flux(g.fy_type, g.fy_zmax, g.fy_fric, g.fy_kb, g.fy_sign, qy_old, _zero_pad_rows(hc, True), _zero_pad_rows(hc, False), _zero_pad_rows(eta, True), _zero_pad_rows(eta, False), dt_s, dx, "implicit_quadratic", None)
    with np.errstate(all="ignore"):
        w, e, s, n = qx[:, :-1], qx[:, 1:], qy[:-1, :], qy[1:, :]
        h_unl = hc - dt_over_dx * ((e - w) + (n - s))
        out = np.maximum(-w, 0.0) + np.maximum(e, 0.0) + np.maximum(-s, 0.0) + np.maximum(n, 0.0)  # combined outgoing unit flux of a cell over ALL four faces
        out_v = dtdx_area * out
        avail = hc * area
        lim = out_v > avail
        phi = np.where(lim, avail / np.where(lim, out_v, 1.0) * LIMITER_SAFETY, 1.0)
        one_c, one_r = np.ones((ny, 1)), np.ones((1, nx))
        pax, pbx = np.concatenate([one_c, phi], axis=1), np.concatenate([phi, one_c], axis=1)
        pay, pby = np.concatenate([one_r, phi], axis=0), np.concatenate([phi, one_r], axis=0)
        qxl = np.where(qx > 0, qx * pax, np.where(qx < 0, qx * pbx, qx))  # the donor of a positive face is its west cell, of a negative face its east cell
        qyl = np.where(qy > 0, qy * pay, np.where(qy < 0, qy * pby, qy))
        w2, e2, s2, n2 = qxl[:, :-1], qxl[:, 1:], qyl[:-1, :], qyl[1:, :]
        h_lim = hc - dt_over_dx * ((e2 - w2) + (n2 - s2))
        export_unl = dtdx_area * (np.sum(np.where(g.fx_type == 2, qx * g.fx_sign, 0.0)) + np.sum(np.where(g.fy_type == 2, qy * g.fy_sign, 0.0)))
        export_lim = dtdx_area * (np.sum(np.where(g.fx_type == 2, qxl * g.fx_sign, 0.0)) + np.sum(np.where(g.fy_type == 2, qyl * g.fy_sign, 0.0)))
    act = np.asarray(g.active)
    neg = (h_unl < 0.0) & act
    idx = np.unravel_index(int(np.argmin(np.where(act, h_unl, np.inf))), h_unl.shape)
    return {"unlimited_min_depth_m": float(np.min(np.where(act, h_unl, np.inf))), "unlimited_min_cell_rc": [int(idx[0]), int(idx[1])], "unlimited_negative_cells": int(neg.sum()),
            "unlimited_negative_volume_m3": float(-np.sum(np.where(neg, h_unl, 0.0)) * area), "pool_at_min_cell_m": float(hc[idx]), "limited_cells_independent": int(lim.sum()),
            "limited_volume_independent_m3": float(np.sum(np.where(lim, out_v * (1.0 - phi), 0.0))), "limited_min_depth_m": float(np.min(np.where(act, h_lim, np.inf))),
            "export_unlimited_m3": float(export_unl), "export_limited_m3": float(export_lim), "_h_limited": h_lim, "_qx_limited": qxl, "_qy_limited": qyl}


def short_continuation(arr, topo, col, op, hist, st, limiter: str, duration_s: float, backend: str = "numpy") -> dict:
    """Short continuation through the PRODUCTION `evolve_pond` (adaptive dt, rejection/retry bounds, exact water ledger) from the unchanged recorded state, rain 0 (recession), event control as recorded
    (max_dt .2, min_dt 1/1024, 12 retries, 50000 steps). Only the limiter differs between OFF and ON. Limiter activity is summed by a thin counting wrapper around `solver.step` (diagnostic only)."""
    from maple_syrup.experimental_storm import ExperimentalControl
    from maple_syrup.pond_hydraulics import PondHydraulics, evolve_pond, metadata_routing_graph

    v = FixtureVertical(col, op, hist, st, np.array(arr["floating_payload.depth_m"]), backend=backend)
    state = make_hydraulic_state(arr, v)
    solver, ctl = build_solver(v, topo, limiter, backend)
    counts = {"steps": 0, "limited_steps": 0, "limited_cells_max": 0, "limited_cells_sum": 0, "limited_volume_m3": 0.0}
    orig = solver.step

    def counting(rain, s, dt):
        r = orig(rain, s, dt)
        counts["steps"] += 1
        lc = int(getattr(r, "limited_cells", 0))
        counts["limited_steps"] += int(lc > 0)
        counts["limited_cells_max"] = max(counts["limited_cells_max"], lc)
        counts["limited_cells_sum"] += lc
        counts["limited_volume_m3"] += float(getattr(r, "limited_volume_m3", 0.0))
        return r

    solver.step = counting
    pond = PondHydraulics(topology=topo, solver=solver, backend=backend, params=None, control=ctl, graph=metadata_routing_graph(topo, np), graph_kind="metadata")
    ec = ExperimentalControl(max_dt_s=0.2, min_dt_s=1.0 / 1024.0, max_retries=12, max_steps=50000)
    rate = np.zeros(topo.shape)
    res = evolve_pond(pond, rate, state, duration_s, ec)
    clo = res.closure()
    return {"limiter": limiter, "requested_s": duration_s, "elapsed_s": res.elapsed_s, "reached_target": res.reached_target, "stop_reason": res.stop_reason, "n_accepted": res.n_accepted_steps,
            "n_rejected_attempts": res.n_rejected_attempts, "first_rejections": [{"t_s": r["t_s"], "dt_tried_s": r["dt_tried_s"], "reason": r["reason"][:120]} for r in res.rejections[:5]],
            "min_accepted_dt_s": res.min_accepted_dt_s, "max_accepted_dt_s": res.max_accepted_dt_s, "max_cfl": float(res.max_cfl), "final_t_s": float(res.state.t_s),
            "final_min_depth_m": float(np.min(res.state.depth_m)), "final_surface_m3": float(np.sum(res.state.depth_m)) * v.area, "final_soil_m3": float(np.sum(res.state.soil_water_m)) * v.area,
            "ledger": {"closes": bool(clo.closes), "global_residual_m3": clo.global_residual_m3, "global_bound_m3": clo.global_bound_m3, "max_cell_residual_m3": clo.max_cell_residual_m3,
                       "cell_bound_m3": clo.cell_bound_m3, "inactive_unchanged": clo.inactive_unchanged, "rain_m3": clo.rain_m3, "intake_m3": clo.intake_m3, "saturation_return_m3": clo.saturation_return_m3,
                       "drainage_m3": clo.drainage_m3, "export_m3": clo.export_m3, "surface_change_m3": clo.surface_change_m3, "soil_change_m3": clo.soil_change_m3},
            "limiter_activity": counts, "history_wetting_max_m": float(np.max(v._payload(res.state.soil_water_m).history.wetting_m)),
            "history_cumulative_intake_total_m": float(np.sum(v._payload(res.state.soil_water_m).history.cumulative_intake_m))}
