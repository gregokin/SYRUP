"""Bounded red/black nonlinear-coordinate solve of the implicit-pressure volume equations.

Python/NumPy reference and Numba use the same scalar arithmetic (no fastmath).
Each colour is independent on a D4 grid; a CUDA implementation remains unqualified.
Pressure increments are transient. Only V=max(hc+delta,0) is physical inventory;
EVERY cell equation must close. No residual inequality or water/depth floor.
"""
from __future__ import annotations

import math
import numpy as np

_KERNELS = {}


def kernel(compiled=False):
    if compiled in _KERNELS:
        return _KERNELS[compiled]
    if compiled:
        from numba import njit
        decorate = njit(cache=False)
    else:
        decorate = lambda fn: fn
    eps = np.finfo(np.float64).eps
    native_rtol = 32.0 * eps
    scalar_rtol = 4.0 * eps

    @decorate
    def phi(n, h, friction, dt):
        if h == 0.0:
            return 0.0, 0.0
        if n == 0.0:
            return n, 1.0
        b = math.sqrt((dt * friction) * 0.5) * math.sqrt(abs(n))
        d = math.hypot(h, b)
        if not math.isfinite(d) or d == 0.0:
            return math.nan, math.nan
        t = h / d
        if t >= 0.5:
            q = n * ((2.0 * t) / (1.0 + t))
        else:
            q = ((n / d) * h) * (2.0 / (1.0 + t))
        return q, t  # dPhi/dN = h / hypot(h,b), no h²/alpha overflow

    @decorate
    def equation(i, x, delta, hc, faces, neighbors, face_type, old_n, coeff, hf, friction, kb, dt, dtdx):
        physical = hc[i] + x
        wet = physical > 0.0
        depth = physical if wet else 0.0
        storage_change = x if wet else -hc[i]
        deriv = 1.0 if wet else 0.0
        outward = 0.0
        absolute = 0.0
        for side in range(4):
            f = faces[i, side]
            if face_type[f] == 1 and hf[f] > 0.0:
                sg = -1.0 if side == 0 or side == 2 else 1.0
                critical = delta[neighbors[i, side]] - (sg * old_n[f]) / coeff[f]
                n = coeff[f] * (x - critical)
                flow, derivative = phi(n, hf[f], friction[f], dt)
                outward += flow
                absolute += abs(flow)
                deriv += dtdx * coeff[f] * derivative
            elif face_type[f] == 2:
                flow = kb[f] * (math.sqrt(depth) * depth)
                outward += flow
                absolute += flow
                if wet:
                    deriv += dtdx * kb[f] * (1.5 * math.sqrt(depth))
        residual = storage_change + dtdx * outward
        scale = (hc[i] + depth) + dtdx * absolute
        return residual, deriv, scale

    @decorate
    def scalar_root(i, delta, hc, faces, neighbors, face_type, old_n, coeff, hf, friction, kb, dt, dtdx, max_local):
        lo, hi = -hc[i], 0.0
        for side in range(4):
            f = faces[i, side]
            if face_type[f] == 1 and hf[f] > 0.0:
                sg = -1.0 if side == 0 or side == 2 else 1.0
                critical = delta[neighbors[i, side]] - (sg * old_n[f]) / coeff[f]
                if not math.isfinite(critical):
                    return delta[i], 0, 1
                lo = min(lo, critical)
                hi = max(hi, critical)
        # A dry no-supply constraint often has its exact root AT the bracket
        # endpoint. Test endpoints explicitly; a strict-interior Newton safeguard
        # would otherwise approach zero flux forever without representing it.
        for endpoint in (lo, hi):
            er, ed, es = equation(i, endpoint, delta, hc, faces, neighbors, face_type, old_n, coeff, hf, friction, kb, dt, dtdx)
            if math.isfinite(er) and (er == 0.0 or abs(er) <= scalar_rtol * es):
                return endpoint, 1, 0
        x = min(max(delta[i], lo), hi)  # initial PRESSURE iterate in bracket, not a clipped inventory
        best, best_residual = x, math.inf
        for iteration in range(max_local):
            r, derivative, scale = equation(i, x, delta, hc, faces, neighbors, face_type, old_n, coeff, hf, friction, kb, dt, dtdx)
            if not (math.isfinite(r) and math.isfinite(derivative) and math.isfinite(scale)):
                return x, iteration + 1, 1
            if abs(r) < best_residual:
                best, best_residual = x, abs(r)
            if abs(r) <= scalar_rtol * scale or r == 0.0:
                return x, iteration + 1, 0
            if r > 0.0:
                hi = x
            else:
                lo = x
            trial = x - r / derivative if derivative > 0.0 else math.nan
            if not math.isfinite(trial) or not lo < trial < hi:
                trial = lo + 0.5 * (hi - lo)
            if trial == x or trial == lo or trial == hi:
                return best, iteration + 1, 0  # final shared-face residual still decides acceptance
            x = trial
        return best, max_local, 0

    @decorate
    def compute(delta, hc, active, faces, face_type, a, b, sign, old_n, coeff, hf, friction, kb, dt, dtdx, q, depth):
        for i in range(hc.size):
            x = hc[i] + delta[i]
            depth[i] = (x if x > 0.0 else 0.0) if active[i] else hc[i]
        for f in range(q.size):
            if face_type[f] == 1 and hf[f] > 0.0:
                # Algebraically identical factored pressure differences preserve the exact
                # zero-flow scalar root on a dry side. No tolerance/snapping/flux floor.
                if depth[b[f]] == 0.0 and depth[a[f]] > 0.0:
                    n = -coeff[f] * (delta[b[f]] - (delta[a[f]] + old_n[f] / coeff[f]))
                else:
                    n = coeff[f] * (delta[a[f]] - (delta[b[f]] - old_n[f] / coeff[f]))
                q[f] = phi(n, hf[f], friction[f], dt)[0]
            elif face_type[f] == 2:
                h = depth[a[f]]
                q[f] = sign[f] * kb[f] * (math.sqrt(h) * h)
            else:
                q[f] = 0.0
        worst = 0.0
        all_close = True
        for i in range(hc.size):
            if not active[i]:
                continue
            w, e, s, n = q[faces[i, 0]], q[faces[i, 1]], q[faces[i, 2]], q[faces[i, 3]]
            divergence = (e - w) + (n - s)
            residual = (depth[i] - hc[i]) + dtdx * divergence
            scale = (hc[i] + depth[i]) + dtdx * ((abs(w) + abs(e)) + (abs(s) + abs(n)))
            if not (math.isfinite(residual) and math.isfinite(scale)):
                return False, math.inf
            worst = max(worst, abs(residual))
            if abs(residual) > native_rtol * scale:
                all_close = False
        return all_close, worst

    @decorate
    def solve(hc, active, nx, faces, neighbors, face_type, a, b, sign, old_n, coeff, hf, friction, kb, dt, dx, max_sweeps, max_local):
        delta = np.zeros(hc.size, dtype=np.float64)
        q = np.zeros(hf.size, dtype=np.float64)
        depth = np.empty(hc.size, dtype=np.float64)
        dtdx = dt / dx
        close, residual = compute(delta, hc, active, faces, face_type, a, b, sign, old_n, coeff, hf, friction, kb, dt, dtdx, q, depth)
        if close:
            return depth, q, delta, 0, 0, 0, residual
        total_local = 0
        for sweep in range(max_sweeps):
            for colour in range(2):
                for i in range(hc.size):
                    if not active[i] or ((i // nx + i % nx) & 1) != colour:
                        continue
                    x, iterations, failed = scalar_root(i, delta, hc, faces, neighbors, face_type, old_n, coeff, hf, friction, kb, dt, dtdx, max_local)
                    if failed:
                        return depth, q, delta, sweep + 1, total_local, 1, residual
                    delta[i] = x
                    total_local += iterations
            close, residual = compute(delta, hc, active, faces, face_type, a, b, sign, old_n, coeff, hf, friction, kb, dt, dtdx, q, depth)
            if close:
                return depth, q, delta, sweep + 1, total_local, 0, residual
        return depth, q, delta, max_sweeps, total_local, 2, residual

    _KERNELS[compiled] = solve
    return solve
