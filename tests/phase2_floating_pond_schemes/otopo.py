"""Oriented / degenerate real topologies for the table and kernel ABI controls (Correction 2): eastward, westward, northward and southward falling planes, 1x1, 1xN, Nx1, and a masked interior cell. Real
`build_pond_topology` (strict D4 descent, declared outlets only); row 0 = south."""
from __future__ import annotations

import numpy as np

from maple_syrup.pond_network import OutletFace, build_pond_topology

DX = 0.5


def oriented(ny, nx, direction, *, drop=0.02, base=0.5, friction=2.0, active=None):
    """Plane falling `direction` in {"east","west","north","south"}; the outlets are the whole downhill edge, their ring cells a real drop lower."""
    r = np.arange(ny, dtype=np.float64)[:, None]
    c = np.arange(nx, dtype=np.float64)[None, :]
    z = {"east": base + drop * (nx - 1 - c) + 0 * r, "west": base + drop * c + 0 * r, "north": base + drop * (ny - 1 - r) + 0 * c, "south": base + drop * r + 0 * c}[direction]
    full = np.full((ny + 2, nx + 2), z.max() + 5.0)
    full[1:-1, 1:-1] = z
    if direction == "east":
        outlets = [(i, nx - 1, 0, 1) for i in range(ny)]
    elif direction == "west":
        outlets = [(i, 0, 0, -1) for i in range(ny)]
    elif direction == "north":
        outlets = [(ny - 1, j, 1, 0) for j in range(nx)]
    else:
        outlets = [(0, j, -1, 0) for j in range(nx)]
    for rr, cc, dr, dc in outlets:
        full[rr + 1 + dr, cc + 1 + dc] = z[rr, cc] - drop
    act = np.ones((ny, nx), bool) if active is None else np.asarray(active, bool)
    return build_pond_topology(full, act, np.full((ny, nx), friction), DX, [OutletFace(*o) for o in outlets])


def cases():
    """`(name, topology)`; every one is a strict-descent topology accepted by BOTH typed options except the masked one (method 5 refuses an inactive receiver by design)."""
    out = [("1x1_east", oriented(1, 1, "east")), ("1x1_west", oriented(1, 1, "west")), ("1x1_north", oriented(1, 1, "north")), ("1x1_south", oriented(1, 1, "south")),
           ("1x7_east", oriented(1, 7, "east")), ("1x7_west", oriented(1, 7, "west")), ("7x1_north", oriented(7, 1, "north")), ("7x1_south", oriented(7, 1, "south")),
           ("3x5_west", oriented(3, 5, "west")), ("5x3_south", oriented(5, 3, "south")), ("4x4_north", oriented(4, 4, "north")), ("3x5_east", oriented(3, 5, "east"))]
    return out


def masked():
    act = np.ones((3, 5), bool)
    act[2, :] = False  # an inactive north row: no flow across its faces (the downhill edge is east, so the receivers are active)
    r = np.arange(3, dtype=np.float64)[:, None]
    c = np.arange(5, dtype=np.float64)[None, :]
    z = 0.5 + 0.02 * (4 - c) + 0 * r
    full = np.full((5, 7), z.max() + 5.0)
    full[1:-1, 1:-1] = z
    outlets = [(0, 4, 0, 1), (1, 4, 0, 1)]
    for rr, cc, dr, dc in outlets:
        full[rr + 1 + dr, cc + 1 + dc] = z[rr, cc] - 0.02
    return build_pond_topology(full, act, np.full((3, 5), 2.0), DX, [OutletFace(*o) for o in outlets])
