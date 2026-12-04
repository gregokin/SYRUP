"""Shared small closed/open local-inertial fixtures for the q-centred momentum-damping tests (no repo test-helper changes)."""
from __future__ import annotations

import numpy as np

from maple_syrup.experimental_hydrology import HydraulicControl, build_local_inertial_geometry

try:  # absent in the BASE source (the default-bitwise comparison runs this module against both)
    from maple_syrup.experimental_hydrology import DampedHydraulicControl
except ImportError:  # pragma: no cover
    DampedHydraulicControl = None
from maple_syrup.routing import build_routing_graph

DX = 0.5


def graph_of(z_full, active=None, friction=1.0, export_south=False, xp=None):
    """Metadata-only legacy graph exactly like `pond_hydraulics.metadata_routing_graph` (flats/pits accepted, ring raised)."""
    ny, nx = z_full.shape[0] - 2, z_full.shape[1] - 2
    act = np.ones((ny, nx), bool) if active is None else active
    top = float(np.max(z_full[1:-1, 1:-1][act])) + 1.0
    full = np.full((ny + 2, nx + 2), top)
    full[1:-1, 1:-1] = np.where(act, z_full[1:-1, 1:-1], top)
    export = np.zeros(full.shape, dtype=bool)
    export[0, :] = export[-1, :] = export[:, 0] = export[:, -1] = True
    return build_routing_graph(full, export, np.full((ny, nx), float(friction)), DX, active_mask=act,
                               allow_pit_storage=True, allow_flat_storage=True, xp=xp)


def geometry_of(z_full, active=None, *, open_south=False, friction=1.0, xp=None):
    """(graph, geometry). `open_south` opens a normal-flow outlet on every active south-row cell (needs z_full[0] below the row)."""
    ny, nx = z_full.shape[0] - 2, z_full.shape[1] - 2
    act = np.ones((ny, nx), bool) if active is None else active
    graph = graph_of(z_full, act, friction, xp=xp)
    faces = [(0, c, -1, 0) for c in range(nx) if act[0, c]] if open_south else []
    geo = build_local_inertial_geometry(z_full, np.asarray(graph.active), np.asarray(graph.friction_factor), DX, faces)
    return graph, geo


def plain(friction_treatment="implicit_quadratic", **kw):
    return HydraulicControl(friction_treatment=friction_treatment, **kw).validated()


def damped(theta, friction_treatment="implicit_quadratic", **kw):
    return DampedHydraulicControl(friction_treatment=friction_treatment, momentum_weight=theta, **kw).validated()


def random_case(seed, ny=6, nx=7, *, open_south=False, dry_fraction=0.25, holes=True, xp=None):
    rng = np.random.default_rng(seed)
    z_full = 0.02 * rng.random((ny + 2, nx + 2)) + 0.05 * np.linspace(1.0, 0.0, ny + 2)[:, None]
    z_full[0, :] = -0.05  # south ring row: the only exported/lower ring (outlet drop); other ring sides are high walls
    z_full[1:, 0] = z_full[1:, -1] = z_full[-1, :] = 0.6
    active = np.ones((ny, nx), bool)
    if holes:
        active[2, 3] = False
        active[4, 1] = False
        z_full[3, 4] = z_full[5, 2] = 0.6  # raised walls: nothing routes into an inactive cell
    graph, geo = geometry_of(z_full, active, open_south=open_south, friction=0.5 + rng.random(), xp=xp)
    z = z_full[1:-1, 1:-1]
    h = np.where(rng.random((ny, nx)) < dry_fraction, 0.0, 1e-3 + 2e-3 * rng.random((ny, nx)))
    h = np.where(active, h, 0.0)
    qx = np.where(geo.fx_type == 1, 1e-8 * rng.standard_normal(geo.fx_type.shape), 0.0)
    qy = np.where(geo.fy_type == 1, 1e-8 * rng.standard_normal(geo.fy_type.shape), 0.0)
    for f_type, q, sign in ((geo.fx_type, qx, geo.fx_sign), (geo.fy_type, qy, geo.fy_sign)):
        out = f_type == 2
        q[out] = 1e-8 * sign[out]  # outward (old outlet flux must not be inflow)
    return graph, geo, z, h, qx, qy
