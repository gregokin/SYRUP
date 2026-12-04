"""CUDA kernels of the implicit-pressure pond solver (Stage B). Importing this module never imports CuPy or touches a device.

The scalar arithmetic is the SAME sequence of IEEE-754 double operations as the NumPy/Numba body `_pond_implicit_kernel.py` (`phi`, `equation`, `scalar_root`, `compute`): the pressure-volume law
`V = max(h_column + delta, 0)` (a negative argument is a dry pressure multiplier, never negative water), the factored dry-side flux form, the bracket endpoint tests, the safeguarded Newton/bisection scalar
solve, the per-cell closure `|(h - hc) + dt/dx div(q)| <= 32 eps scale`. Differences that cannot be avoided and are reported, not hidden: CUDA `hypot` and the libm used by Numba are not guaranteed
bit-identical, so CPU and GPU solved states agree to the stated tolerances, not bitwise; each backend independently applies the native 32-epsilon gates to ITS OWN arrays.

Compiled with `--fmad=false` (no FMA contraction) and no fast math (see `COMPILE_OPTIONS`).

Execution order of one red/black sweep (all on one stream; stream order is the only barrier):
  begin (1 thread)  ->  sweep(colour 0)  ->  sweep(colour 1)  ->  depth  ->  face flux  ->  residual (atomicOr / atomicMax)  ->  finalize (1 thread)
Every kernel starts with `if (st[DONE] || st[FAILED]) return;`. A cell or block NEVER sets `done`: only `finalize`, launched after the residual kernel completed (stream order), decides from the reduced
`fail_accum`. Same-colour cells read only opposite-colour `delta` (D4), so one colour is a race-free data-parallel map. The initial (zero-sweep) state is checked by the same depth/flux/residual/finalize
sequence (without `begin`). Reductions use only `atomicOr` and `atomicMax` on the bit pattern of a non-negative double (order independent, deterministic); the total scalar-iteration counter uses an
integer `atomicAdd` (exact).

State words (unsigned 64-bit, device): 0 DONE, 1 FAILED (0 ok, 1 scalar-root failure, 2 sweep bound reached without closure, 3 rejected before the solve), 2 SWEEPS, 3 TOTAL_LOCAL, 4 FAIL_ACCUM,
5 WORST_BITS, 6 MAX_SWEEPS (set by the host once per step), 7 reserved.
"""
from __future__ import annotations

import hashlib

COMPILE_OPTIONS = ("--fmad=false", "--std=c++11")
KERNEL_NAMES = ("pond_implicit_begin", "pond_implicit_sweep", "pond_implicit_depth", "pond_implicit_flux", "pond_implicit_residual", "pond_implicit_finalize")
STATE_WORDS = 8

SOURCE = r"""
typedef unsigned long long u64;
#define DONE 0
#define FAILED 1
#define SWEEPS 2
#define TOTAL_LOCAL 3
#define FAIL_ACCUM 4
#define WORST_BITS 5
#define MAX_SWEEPS 6

__device__ __forceinline__ bool stopped(const u64* st) {
    return (((volatile const u64*)st)[DONE] != 0ULL) || (((volatile const u64*)st)[FAILED] != 0ULL);
}

// phi(n, h, friction, dt) -> (q, dq/dn). Same operation order as the Python body.
__device__ void phi(double n, double h, double friction, double dt, double* q_out, double* t_out) {
    if (h == 0.0) { *q_out = 0.0; *t_out = 0.0; return; }
    if (n == 0.0) { *q_out = n; *t_out = 1.0; return; }
    double b = sqrt((dt * friction) * 0.5) * sqrt(fabs(n));
    double d = hypot(h, b);
    if (!isfinite(d) || d == 0.0) { *q_out = nan(""); *t_out = nan(""); return; }
    double t = h / d;
    double q;
    if (t >= 0.5) { q = n * ((2.0 * t) / (1.0 + t)); }
    else { q = ((n / d) * h) * (2.0 / (1.0 + t)); }
    *q_out = q; *t_out = t;
}

__device__ void equation(long long i, double x, const double* delta, const double* hc, const long long* faces, const long long* neighbors,
                         const int* face_type, const double* old_n, const double* coeff, const double* hf, const double* friction,
                         const double* kb, double dt, double dtdx, double* r_out, double* d_out, double* s_out) {
    double physical = hc[i] + x;
    bool wet = physical > 0.0;
    double depth = wet ? physical : 0.0;
    double storage_change = wet ? x : -hc[i];
    double deriv = wet ? 1.0 : 0.0;
    double outward = 0.0;
    double absolute = 0.0;
    for (int side = 0; side < 4; ++side) {
        long long f = faces[i * 4 + side];
        if (face_type[f] == 1 && hf[f] > 0.0) {
            double sg = (side == 0 || side == 2) ? -1.0 : 1.0;
            double critical = delta[neighbors[i * 4 + side]] - (sg * old_n[f]) / coeff[f];
            double n = coeff[f] * (x - critical);
            double flow, derivative;
            phi(n, hf[f], friction[f], dt, &flow, &derivative);
            outward += flow;
            absolute += fabs(flow);
            deriv += dtdx * coeff[f] * derivative;
        } else if (face_type[f] == 2) {
            double flow = kb[f] * (sqrt(depth) * depth);
            outward += flow;
            absolute += flow;
            if (wet) { deriv += dtdx * kb[f] * (1.5 * sqrt(depth)); }
        }
    }
    *r_out = storage_change + dtdx * outward;
    *d_out = deriv;
    *s_out = (hc[i] + depth) + dtdx * absolute;
}

// scalar root of one cell; returns x, writes iterations and failed (0/1).
__device__ double scalar_root(long long i, const double* delta, const double* hc, const long long* faces, const long long* neighbors,
                              const int* face_type, const double* old_n, const double* coeff, const double* hf, const double* friction,
                              const double* kb, double dt, double dtdx, long long max_local, double scalar_rtol, long long* iters, int* failed) {
    double lo = -hc[i], hi = 0.0;
    *failed = 0;
    for (int side = 0; side < 4; ++side) {
        long long f = faces[i * 4 + side];
        if (face_type[f] == 1 && hf[f] > 0.0) {
            double sg = (side == 0 || side == 2) ? -1.0 : 1.0;
            double critical = delta[neighbors[i * 4 + side]] - (sg * old_n[f]) / coeff[f];
            if (!isfinite(critical)) { *iters = 0; *failed = 1; return delta[i]; }
            lo = fmin(lo, critical);
            hi = fmax(hi, critical);
        }
    }
    for (int e = 0; e < 2; ++e) {
        double endpoint = (e == 0) ? lo : hi;
        double er, ed, es;
        equation(i, endpoint, delta, hc, faces, neighbors, face_type, old_n, coeff, hf, friction, kb, dt, dtdx, &er, &ed, &es);
        if (isfinite(er) && (er == 0.0 || fabs(er) <= scalar_rtol * es)) { *iters = 1; return endpoint; }
    }
    double x = fmin(fmax(delta[i], lo), hi);
    double best = x, best_residual = __longlong_as_double(0x7ff0000000000000LL);
    for (long long iteration = 0; iteration < max_local; ++iteration) {
        double r, derivative, scale;
        equation(i, x, delta, hc, faces, neighbors, face_type, old_n, coeff, hf, friction, kb, dt, dtdx, &r, &derivative, &scale);
        if (!(isfinite(r) && isfinite(derivative) && isfinite(scale))) { *iters = iteration + 1; *failed = 1; return x; }
        if (fabs(r) < best_residual) { best = x; best_residual = fabs(r); }
        if (fabs(r) <= scalar_rtol * scale || r == 0.0) { *iters = iteration + 1; return x; }
        if (r > 0.0) { hi = x; } else { lo = x; }
        double trial = (derivative > 0.0) ? (x - r / derivative) : nan("");
        if (!isfinite(trial) || !(lo < trial && trial < hi)) { trial = lo + 0.5 * (hi - lo); }
        if (trial == x || trial == lo || trial == hi) { *iters = iteration + 1; return best; }
        x = trial;
    }
    *iters = max_local;
    return best;
}

extern "C" __global__ void pond_implicit_begin(u64* st) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (stopped(st)) return;
    if (st[SWEEPS] >= st[MAX_SWEEPS]) { st[FAILED] = 2ULL; return; }
    st[SWEEPS] += 1ULL;
    st[FAIL_ACCUM] = 0ULL;
    st[WORST_BITS] = 0ULL;
}

extern "C" __global__ void pond_implicit_sweep(int colour, long long n_cells, long long nx, const unsigned char* active, double* delta, const double* hc,
                                               const long long* faces, const long long* neighbors, const int* face_type, const double* old_n,
                                               const double* coeff, const double* hf, const double* friction, const double* kb, double dt, double dtdx,
                                               long long max_local, double scalar_rtol, u64* st) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_cells) return;
    if (stopped(st)) return;
    if (!active[i] || (((i / nx) + (i % nx)) & 1LL) != (long long)colour) return;
    long long iters; int failed;
    double x = scalar_root(i, delta, hc, faces, neighbors, face_type, old_n, coeff, hf, friction, kb, dt, dtdx, max_local, scalar_rtol, &iters, &failed);
    if (failed) { atomicMax(&st[FAILED], 1ULL); return; }
    delta[i] = x;
    atomicAdd(&st[TOTAL_LOCAL], (u64)iters);
}

extern "C" __global__ void pond_implicit_depth(long long n_cells, const unsigned char* active, const double* hc, const double* delta, double* depth, u64* st) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_cells) return;
    if (stopped(st)) return;
    double x = hc[i] + delta[i];
    depth[i] = active[i] ? (x > 0.0 ? x : 0.0) : hc[i];
}

extern "C" __global__ void pond_implicit_flux(long long n_faces, const int* face_type, const long long* a, const long long* b, const double* sign,
                                              const double* delta, const double* depth, const double* old_n, const double* coeff, const double* hf,
                                              const double* friction, const double* kb, double dt, double* q, u64* st) {
    long long f = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= n_faces) return;
    if (stopped(st)) return;
    if (face_type[f] == 1 && hf[f] > 0.0) {
        double n;
        if (depth[b[f]] == 0.0 && depth[a[f]] > 0.0) { n = -coeff[f] * (delta[b[f]] - (delta[a[f]] + old_n[f] / coeff[f])); }
        else { n = coeff[f] * (delta[a[f]] - (delta[b[f]] - old_n[f] / coeff[f])); }
        double qq, tt;
        phi(n, hf[f], friction[f], dt, &qq, &tt);
        q[f] = qq;
    } else if (face_type[f] == 2) {
        double h = depth[a[f]];
        q[f] = sign[f] * kb[f] * (sqrt(h) * h);
    } else {
        q[f] = 0.0;
    }
}

extern "C" __global__ void pond_implicit_residual(long long n_cells, const unsigned char* active, const double* hc, const double* depth, const double* q,
                                                  const long long* faces, double dtdx, double native_rtol, u64* st) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_cells) return;
    if (stopped(st)) return;
    if (!active[i]) return;
    double w = q[faces[i * 4 + 0]], e = q[faces[i * 4 + 1]], s = q[faces[i * 4 + 2]], n = q[faces[i * 4 + 3]];
    double divergence = (e - w) + (n - s);
    double residual = (depth[i] - hc[i]) + dtdx * divergence;
    double scale = (hc[i] + depth[i]) + dtdx * ((fabs(w) + fabs(e)) + (fabs(s) + fabs(n)));
    if (!(isfinite(residual) && isfinite(scale))) { atomicOr(&st[FAIL_ACCUM], 1ULL); return; }
    double ar = fabs(residual);
    u64 bits = (u64)__double_as_longlong(ar);
    atomicMax(&st[WORST_BITS], bits);
    if (ar > native_rtol * scale) { atomicOr(&st[FAIL_ACCUM], 1ULL); }
}

extern "C" __global__ void pond_implicit_finalize(u64* st) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (stopped(st)) return;
    if (st[FAIL_ACCUM] == 0ULL) { st[DONE] = 1ULL; }
}
"""


def source_sha256() -> str:
    return hashlib.sha256(SOURCE.encode()).hexdigest()


def provenance() -> dict:
    return {"kernels": list(KERNEL_NAMES), "source_sha256": source_sha256(), "compile_options": list(COMPILE_OPTIONS), "fast_math": False, "fma_contraction": False,
            "reductions": ["atomicOr", "atomicMax(bits of a non-negative double)", "atomicAdd(u64 counter)"]}
