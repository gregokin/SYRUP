"""C1 corrected COMPONENT diagnostic of the donor fixture (CPU or CUDA). NOT a PondEvent, NOT a native owner, NOT a checkpoint restore.

Differences from the archived exploratory fixture_lib.py (kept unchanged in archive_pre_c1/):
 * the soil column is the ORIGINAL runtime's CONSTANT-diffusivity floating column (native_floating_soil always prepares diffusion_mode='constant'): the recorded interface diffusivity is
   `law.diffusivity_down_m2_s` of the paired runner's `native_soil_config` (soil_layers(... tietjen_donor_depth ...) -> two interface values), FC/SAT tiled per cell (supplied_final overrides),
   residual .01, stress .30255, factor 1, open bottom, soil_depth = recorded payload depth (a95), mask = recorded topology mask;
 * no FixtureVertical / fake owner / no-op admission: the stages are the genuine `floating_matrix_step` -> `floating_step` (gravity cascade, new FC) -> genuine surface router, called explicitly
   in the production order (pref absent -> matrix -> gravity -> router);
 * every physical reconstruction check FAILS CLOSED (FixtureError) before any trial;
 * recorded next_dt_cap_s is preserved.
The geometry-view identity is a minted token and is NOT restored; fresh genuine objects hold the identical water/history (explicit diagnostic initialization, no ancestry continuity)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

import fixture_lib as old  # arrays/metadata/topology reader; the file is only imported for its READ helpers (verify_source_files, load_arrays, build_topology, sha256_array)

FixtureError = old.FixtureError
INPUTS = old.FIXTURE_DIR / "inputs"


def host_avail() -> int:
    return old.host_available_bytes()


def recorded_diffusivity() -> tuple[np.ndarray, dict]:
    """The ORIGINAL caller's constant interface diffusivity: soil_layers(tietjen_donor_depth) down values, exactly as paired_terrain_runner.native_soil_config computes them."""
    from maple_syrup import subsurface as ss

    ref = json.loads((INPUTS / "jorn_soil_reference.json").read_text())
    pre = json.loads((INPUTS / "jorn_defaults.json").read_text())
    L = ref["layers"]
    law = ss.soil_layers(L["edges_m"], theta_residual=L["theta_residual"], theta_field_capacity=L["theta_field_capacity"], theta_saturation=L["theta_saturation"],
                         theta_evaporation_stress=pre["parameters"]["theta_evaporation_stress"], diffusion_mode="tietjen_donor_depth", diffusion_coefficient=pre["parameters"]["diffusion_coefficient"],
                         interface_conductivity_m_s=L["interface_conductivity_m_s"])
    down, up = np.array(law.diffusivity_down_m2_s, dtype=np.float64), np.array(law.diffusivity_up_m2_s, dtype=np.float64)
    if not np.allclose(down, up, rtol=8 * np.finfo(float).eps, atol=0):
        raise FixtureError("directional diffusivities differ; not a constant-diffusivity case")
    setup = json.loads(old.SETUP.read_text())["soil_diffusion"]
    if down.tolist() != setup["diffusivity_down_m2_s"]:
        raise FixtureError("recomputed diffusivity differs from setup.json record")
    return down, {"layers": L, "ref": ref}


def build_components(arr: dict, meta: dict, backend: str):
    """(column, op, history, state, checks). backend numpy|numba|cuda. Fails closed on any physical mismatch."""
    from maple_syrup import floating_matrix_infiltration as fmi
    from maple_syrup import floating_soil_layers as fsl

    D, R = recorded_diffusivity()
    L = R["layers"]
    N = int(arr["floating_payload.depth_m"].shape[0])
    edges = np.concatenate([[0.0], np.cumsum(np.full(3, 0.1))])
    fc = np.ascontiguousarray(np.tile(np.array(L["theta_field_capacity"])[:, None], (1, N)))
    sat = np.ascontiguousarray(np.tile(np.array(L["theta_saturation"])[:, None], (1, N)))
    depth = np.ascontiguousarray(arr["floating_payload.depth_m"], dtype=np.float64)
    active = np.ascontiguousarray(arr["state.topology.active"].reshape(-1))
    area = float(meta["floating_payload"]["fields"]["column"]["fields"]["cell_area_m2"])
    law = [arr[f"floating_payload.matrix_op._law[{i}]"] for i in range(3)]
    water = np.ascontiguousarray(arr["floating_payload.state.water_m"])
    wet, cum = np.ascontiguousarray(arr["floating_payload.history.wetting_m"]), np.ascontiguousarray(arr["floating_payload.history.cumulative_intake_m"])
    cond = np.ascontiguousarray(law[0])
    cuda = backend == "cuda"
    if cuda:
        import cupy as cp
        dev = lambda a: cp.asarray(a)  # noqa: E731
    else:
        dev = lambda a: a  # noqa: E731
    kw = {} if cuda else {"available_bytes_fn": host_avail}
    col = fsl.prepare_floating_column(edges, theta_residual=float(L["theta_residual"][0]), theta_field_capacity=dev(fc), theta_saturation=dev(sat), diffusivity_m2_s=dev(D),
                                      theta_evaporation_stress=float(L["theta_evaporation_stress"]), evaporation_factor=1.0, diffusion_mode="constant", bottom_drainage="open",
                                      soil_depth_m=dev(depth), active_mask=dev(active), cell_area_m2=area, backend=backend, **kw)
    op = fmi.prepare_floating_matrix(col, conductivity_m_s=dev(cond), suction_m=float(law[1][0]), vegetation_factor=float(law[2][0]), **kw)
    hist = fmi.floating_matrix_history(op, wetting_m=dev(wet), cumulative_intake_m=dev(cum), **kw)
    state = fsl.floating_continued_state(col, dev(water), old.T_FAIL_S)
    rec = meta["floating_payload"]["fields"]["column"]["fields"]

    def stream_hash(header: bytes, name: str, a: np.ndarray) -> str:  # CUDA owner's cold-hash definition (the recorded run was CUDA)
        h = hashlib.sha256(header)
        h.update(f"{name}|{a.dtype}|{tuple(a.shape)}\0".encode())
        h.update(np.ascontiguousarray(a.reshape(-1)).tobytes())
        return h.hexdigest()

    checks = {"mask_sha256": stream_hash(b"mask", "active", active) == rec["mask_sha256"], "edges_sha256": stream_hash(b"edges", "edges", edges) == rec["edges_sha256"],
              "diffusion_mode_constant": col.diffusion_mode == rec["diffusion_mode"] == "constant", "diffusion_coefficient_None": col.diffusion_coefficient is None and rec["diffusion_coefficient"] is None,
              "n_cells": col.n_cells == rec["n_cells"], "n_layers": col.n_layers == rec["n_layers"], "layouts": dict(col.layouts) == rec["layouts"], "stress": col.theta_evaporation_stress == rec["theta_evaporation_stress"],
              "bottom_open": col.bottom_drainage == rec["bottom_drainage"] == "open", "gravity_drainage": bool(rec["gravity_drainage"]),
              "soil_water_equals_layer_sum_bitwise": bool(np.array_equal(water.sum(axis=0).reshape(arr["state.hydraulic.soil_water_m"].shape), arr["state.hydraulic.soil_water_m"])),
              "matrix_law_scalars": float(law[1][0]) == 0.166 and float(law[2][0]) == R["ref"]["matrix"]["local_conductivity_factor"],
              "matrix_cond_equals_ks_texture_mode_range": bool(float(cond.min()) >= 2.8e-5 and float(cond.max()) <= 3.4e-5),
              "history_state_clock": float(state.t_s) == old.T_FAIL_S}
    info = {"diffusivity_m2_s": D.tolist(), "parent_sha256_informational_not_restorable": [col.sha256 if not cuda else None, rec["parent_sha256"]],
            "recorded_column_sha256_is_minted_token_NOT_restored": rec["sha256"], "identity_kind_recorded": rec["identity_kind"]}
    bad = [k for k, v in checks.items() if v is not True]
    if bad:
        raise FixtureError(f"physical reconstruction checks failed (fail closed): {bad}")
    return col, op, hist, state, checks, info


def build_router(topo, limiter: str, backend: str):
    from maple_syrup.experimental_hydrology import HydraulicControl
    from maple_syrup.pond_hydraulics import metadata_routing_graph

    ctl = HydraulicControl(cfl_max=0.5, limiter=limiter, friction_treatment="implicit_quadratic")
    if backend == "cuda":
        import cupy as cp
        from maple_syrup.experimental_cuda import CudaSurfaceRouter

        return CudaSurfaceRouter("local_inertial", metadata_routing_graph(topo, cp), geometry=topo.geometry, control=ctl), ctl
    from maple_syrup.experimental_hydrology import CpuSurfaceRouter
    if backend == "numba":
        from maple_syrup.experimental_numba import NumbaSurfaceRouter as cls
    else:
        cls = CpuSurfaceRouter
    return cls("local_inertial", metadata_routing_graph(topo, np), geometry=topo.geometry, control=ctl), ctl


def stage_and_route(arr, col, op, hist, st, router, backend: str, dt_s: float, qx, qy, depth, t_s: float, rain: float = 0.0):
    """ONE attempt from the recorded accepted state: matrix -> gravity cascade -> router (production order). Returns the SurfaceStep or raises HydraulicStepRejected. Inputs are never written."""
    from maple_syrup import floating_matrix_infiltration as fmi
    from maple_syrup import floating_soil_layers as fsl
    from maple_syrup.experimental_hydrology import SurfaceState

    cuda = backend == "cuda"
    xp = __import__("cupy") if cuda else np
    ny, nx = depth.shape
    N, Lr = ny * nx, col.n_layers
    kw = {} if cuda else {"available_bytes_fn": host_avail, "reserve_bytes": 0}
    h0 = depth.reshape(N)
    rainv = xp.full(N, float(rain))
    m = fmi.floating_matrix_step(op, rainv * dt_s + h0, h0, rainv, st, hist, dt_s, **kw)
    c = fsl.floating_step(col, m.state, dt_s, added_water_m=xp.zeros((Lr, N)), potential_evaporation_m_s=xp.zeros(N), **kw)
    post = (m.surface_pool_m + c.surface_return_m).reshape(ny, nx)
    if cuda:
        surf = router.step(SurfaceState(t_s, post, qx, qy), dt_s)
    else:
        surf = router._lateral(post, qx, qy, dt_s, t_s + dt_s, check_depth=True)
    return surf, m, c, post


def independent_from_pool(g, hc: np.ndarray, qx_old, qy_old, dt_s: float) -> dict:
    """Independent HOST NumPy recomputation from the post-vertical pool `hc` (host copy): unlimited depths (min/cell/negative volume) and the combined all-face outgoing cap with ONE factor per donor
    cell; limiter arithmetic written out here (the genuine face-flux function supplies q)."""
    from maple_syrup.experimental_hydrology import LIMITER_SAFETY, _zero_pad_cols, _zero_pad_rows, local_inertial_face_flux

    ny, nx = g.shape
    dx = g.dx_m
    area, dtdx_area, dt_over_dx = dx * dx, dt_s * dx, dt_s / dx
    eta = g.z + hc
    qx, _ = local_inertial_face_flux(g.fx_type, g.fx_zmax, g.fx_fric, g.fx_kb, g.fx_sign, qx_old, _zero_pad_cols(hc, True), _zero_pad_cols(hc, False), _zero_pad_cols(eta, True), _zero_pad_cols(eta, False), dt_s, dx, "implicit_quadratic", None)
    qy, _ = local_inertial_face_flux(g.fy_type, g.fy_zmax, g.fy_fric, g.fy_kb, g.fy_sign, qy_old, _zero_pad_rows(hc, True), _zero_pad_rows(hc, False), _zero_pad_rows(eta, True), _zero_pad_rows(eta, False), dt_s, dx, "implicit_quadratic", None)
    with np.errstate(all="ignore"):
        w, e, s, n = qx[:, :-1], qx[:, 1:], qy[:-1, :], qy[1:, :]
        h_unl = hc - dt_over_dx * ((e - w) + (n - s))
        out_v = dtdx_area * (np.maximum(-w, 0.0) + np.maximum(e, 0.0) + np.maximum(-s, 0.0) + np.maximum(n, 0.0))
        avail = hc * area
        lim = out_v > avail
        phi = np.where(lim, avail / np.where(lim, out_v, 1.0) * LIMITER_SAFETY, 1.0)
        o_c, o_r = np.ones((ny, 1)), np.ones((1, nx))
        pax, pbx = np.concatenate([o_c, phi], axis=1), np.concatenate([phi, o_c], axis=1)
        pay, pby = np.concatenate([o_r, phi], axis=0), np.concatenate([phi, o_r], axis=0)
        qxl = np.where(qx > 0, qx * pax, np.where(qx < 0, qx * pbx, qx))
        qyl = np.where(qy > 0, qy * pay, np.where(qy < 0, qy * pby, qy))
        h_lim = hc - dt_over_dx * ((qxl[:, 1:] - qxl[:, :-1]) + (qyl[1:, :] - qyl[:-1, :]))
        ex = lambda a, b: dtdx_area * (np.sum(np.where(g.fx_type == 2, a * g.fx_sign, 0.0)) + np.sum(np.where(g.fy_type == 2, b * g.fy_sign, 0.0)))  # noqa: E731
        exp_unl, exp_lim = ex(qx, qy), ex(qxl, qyl)
    act = np.asarray(g.active)
    neg = (h_unl < 0.0) & act
    idx = np.unravel_index(int(np.argmin(np.where(act, h_unl, np.inf))), h_unl.shape)
    return {"unlimited_min_depth_m": float(np.min(np.where(act, h_unl, np.inf))), "unlimited_min_cell_rc": [int(idx[0]), int(idx[1])], "unlimited_negative_cells": int(neg.sum()),
            "unlimited_negative_volume_m3": float(-np.sum(np.where(neg, h_unl, 0.0)) * area), "pool_at_min_cell_m": float(hc[idx]), "limited_cells": int(lim.sum()),
            "limited_volume_m3": float(np.sum(np.where(lim, out_v * (1.0 - phi), 0.0))), "limited_min_depth_m": float(np.min(np.where(act, h_lim, np.inf))), "export_unlimited_m3": float(exp_unl),
            "export_limited_m3": float(exp_lim), "_h": h_lim, "_qx": qxl, "_qy": qyl}
