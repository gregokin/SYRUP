"""Builders for the Pond method-5 tests (not a test module): small real terrains through the real `build_pond_topology`."""
from __future__ import annotations

import numpy as np

from maple_syrup.infiltration import column_parameters
from maple_syrup.pond_network import OutletFace, build_pond_topology

DX = 0.5


def four_direction_topology(friction=2.0):
    """3x3 interior (row 0 = south). Edge-centre cells each have a DECLARED outlet to a lower ring cell on their own side
    (south (0,1), west (1,0), east (1,2), north (2,1)); corners and the centre drain into edge cells. Aspects (1=N,2=E,3=S,4=W)
    therefore include all four directions."""
    z = np.array([[0.60, 0.50, 0.60],
                  [0.50, 1.00, 0.50],
                  [0.60, 0.50, 0.60]])
    ny, nx = z.shape
    full = np.full((ny + 2, nx + 2), 12.0)
    full[1:-1, 1:-1] = z
    outlets = [(0, 1, -1, 0), (1, 0, 0, -1), (1, 2, 0, 1), (2, 1, 1, 0)]
    for r, c, dr, dc in outlets:
        full[r + 1 + dr, c + 1 + dc] = z[r, c] - 0.25
    # break the centre / corner ties so every receiver is strict and distinct
    z2 = full[1:-1, 1:-1]
    z2[1, 1] = 1.0
    return build_pond_topology(full, np.ones((ny, nx), bool), np.full((ny, nx), friction), DX, [OutletFace(*o) for o in outlets])


def plane_topology(ny=3, nx=5, drop=0.02, friction=2.0, base=0.5):
    """Plane falling EAST, outlets on the whole east side, ring cells a real drop lower."""
    cols = np.arange(nx, dtype=np.float64)[None, :]
    z = base + drop * (nx - 1 - cols) + np.zeros((ny, 1))
    full = np.full((ny + 2, nx + 2), z.max() + 5.0)
    full[1:-1, 1:-1] = z
    outlets = [(r, nx - 1, 0, 1) for r in range(ny)]
    for r, c, dr, dc in outlets:
        full[r + 1 + dr, c + 1 + dc] = z[r, c] - drop
    return build_pond_topology(full, np.ones((ny, nx), bool), np.full((ny, nx), friction), DX, [OutletFace(*o) for o in outlets])


def params_for(topology, *, ksat=0.0):
    """`ksat` scalar or an `(ny, nx)` array."""
    shape = topology.shape
    full = lambda v: np.full(shape, float(v))  # noqa: E731
    ks = np.array(ksat, dtype=np.float64) if np.ndim(ksat) else full(ksat)
    return column_parameters(model="fixed_ksat", ksat_m_per_s=ks, suction_m=full(0.01), drainage_parameter=full(0.0),
                             theta_sat=full(0.4), soil_thickness_m=full(0.3), active_mask=np.asarray(topology.active))
