"""Approved boundary-only top-strip water debit, independent of plant uptake.

The native floating layer frame is unchanged. Surviving rows are not advected or
remapped; native capacity reconciliation follows this pure, separately closing
operation. The CUDA implementation remains resident and uses bounded selected
tiles, with no bed-volume or water-state download. Import never touches CUDA.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import threading

import numpy as np

from maple_syrup import floating_soil_layers as fsl
from maple_syrup.conservation import volume_roundoff_bound_m3

PRESERVE = "preserve"
REMOVE = "remove_net_erosion"
POLICIES = (PRESERVE, REMOVE)
SCHEMA = "maple_syrup.wind_net_erosion_water_loss/1"
THREADS = 128
_KERNELS = {}
_LOCK = threading.Lock()


def policy(value):
    if type(value) is not str or value not in POLICIES:
        raise fsl.FloatingSoilError(f"soil_water_policy must be exactly one of {POLICIES}")
    return value


@dataclass(frozen=True)
class WindErosionLossReceipt:
    storage_before_m3: float
    storage_after_m3: float
    loss_m3: float
    residual_m3: float
    bound_m3: float
    n_eroded_columns: int
    n_terms: int
    schema: str = SCHEMA
    policy: str = REMOVE

    def as_record(self):
        return asdict(self)


def _receipt(before, after, loss, L, N, count):
    # Account for per-row ratio/multiply/subtract/debit and all storage and
    # selected reductions. The scale is a real inventory/flux, never a floor.
    if count == 0:
        if before != after or loss != 0.0 or not np.isfinite(before):
            raise fsl.FloatingSoilError("a no-erosion boundary changed water")
        return WindErosionLossReceipt(float(before), float(after), 0.0, 0.0, 0.0, 0, 0)
    terms = 12 * L * N + 16
    residual = (float(after) - float(before)) + float(loss)
    bound = volume_roundoff_bound_m3(terms, max(abs(before), abs(after), abs(loss)))
    if not (np.isfinite(residual) and np.isfinite(loss) and loss >= 0.0 and abs(residual) <= bound):
        raise fsl.FloatingSoilError(f"wind erosion water loss does not close: {residual!r} m3 exceeds {bound!r}")
    return WindErosionLossReceipt(float(before), float(after), float(loss), residual, bound, int(count), terms)


def extra_memory(L, N, B):
    """Additional aggregate admission: two water copies, row/index scratch,
    bounded uploaded tiles, reduction packets and state-check/hash allowance.
    No voxel-volume mirror and no per-plant arrays.
    """
    B = min(max(int(B), 1), max(int(N), 1))
    blocks = (B + THREADS - 1) // THREADS
    return 2 * L * N * 8 + 4 * N * 8 + 4 * L * B * 8 + blocks * 16 + 4096, 4 * N * 8 + 4 * B * 8 + blocks * 16 + 65536


def _host_metadata(edges, old_depth, new_depth, active, water_shape):
    L, N = water_shape
    if L < 1 or N < 1:
        raise fsl.FloatingSoilError("positive native layer and cell counts required")
    for name, a, shape, dtype in (("edges", edges, (L+1,), np.float64),
            ("old depth", old_depth, (N,), np.float64), ("new depth", new_depth, (N,), np.float64),
            ("active", active, (N,), np.bool_)):
        if type(a) is not np.ndarray or a.shape != shape or a.dtype != dtype or not a.flags.c_contiguous:
            raise fsl.FloatingSoilError(f"{name} must be an exact contiguous {dtype} array of shape {shape}")
    if (edges[0] != 0.0 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0.0)
            or not np.all(np.isfinite(old_depth)) or not np.all(np.isfinite(new_depth))
            or np.any(old_depth < 0.0) or np.any(new_depth < 0.0)):
        raise fsl.FloatingSoilError("finite increasing native edges and nonnegative finite depths required")
    return L, N


def remove_numpy(edges, old_depth, new_depth, water, active, *, cell_area_m2, available_bytes_fn=None, memory_budget_bytes=None):
    """Pure CPU reference of the approved debit; no lifecycle/adoption claim."""
    from maple_syrup import spatial_soil_layers as sp
    if type(water) is not np.ndarray or water.ndim != 2 or water.dtype != np.float64 or not water.flags.c_contiguous:
        raise fsl.FloatingSoilError("water must be an exact contiguous float64 (L,N) array")
    L, N = water.shape
    area = fsl._real(cell_area_m2,"cell_area_m2")
    if not math.isfinite(area) or area <= 0:
        raise fsl.FloatingSoilError("positive finite cell area required")
    need = 3 * L * N * 8 + 16 * N * 8 + 65536
    if memory_budget_bytes is not None and need > fsl._count(memory_budget_bytes, "memory_budget_bytes"):
        raise fsl.FloatingMemoryError("wind erosion CPU reference exceeds its memory budget")
    reader = sp.default_host_available_bytes if available_bytes_fn is None else available_bytes_fn
    if not callable(reader) or need > fsl._count(reader(), "available bytes"):
        raise fsl.FloatingMemoryError("wind erosion CPU reference cannot fit host memory")
    _host_metadata(edges, old_depth, new_depth, active, water.shape)
    if not np.all(np.isfinite(water)) or np.any(water < 0.0):
        raise fsl.FloatingSoilError("finite nonnegative water required")
    erosion = np.maximum(old_depth-new_depth, 0.0)
    selected = active & (erosion > 0.0)
    out = np.array(water, copy=True)
    loss_terms = []
    for k in range(L):
        width = np.maximum(np.minimum(old_depth, edges[k+1])-edges[k], 0.0)
        if np.any(active & (width == 0.0) & (water[k] != 0.0)):
            raise fsl.FloatingSoilError("an active prewind rock slot holds water")
        overlap = np.maximum(np.minimum(np.minimum(erosion, old_depth), edges[k+1])-edges[k], 0.0)
        use = selected & (width > 0.0) & (overlap > 0.0)
        fraction = np.zeros(N)
        np.divide(overlap, width, out=fraction, where=use)
        if np.any(fraction[use] < 0.0) or np.any(fraction[use] > 1.0):
            raise fsl.FloatingSoilError("the eroded strip is outside its native layer")
        out[k, use] = water[k, use] - water[k, use] * fraction[use]
        full = use & (overlap >= width)
        out[k, full] = 0.0
        loss_terms.append(float(np.sum(water[k, selected]-out[k, selected])))
    before = float(np.sum(water[:, active])) * area
    after = float(np.sum(out[:, active])) * area
    loss = math.fsum(loss_terms) * area
    return out, _receipt(before, after, loss, L, N, int(np.count_nonzero(selected)))


_SOURCE = r'''
extern "C" __global__ void wind_net_erosion_loss(
    const long long n, const long long N, const int L, const long long* indices,
    const double* new_depth, const double* old_depth, const double* edges,
    const double* original, double* out, double* partial, unsigned int* bad)
{
    const int lane = threadIdx.x;
    const long long j = (long long)blockIdx.x * blockDim.x + lane;
    double debit = 0.0;
    unsigned int flag = 0;
    if (j < n) {
        const long long i = indices[j];
        if (i < 0 || i >= N) flag = 1;
        else {
            const double d0 = old_depth[i], d1 = new_depth[j];
            const double r = fmax(d0-d1, 0.0);
            if (!(isfinite(d0) && d0 >= 0.0 && isfinite(d1) && d1 >= 0.0 && r > 0.0)) flag = 1;
            for (int k = 0; k < L && !flag; ++k) {
                const double h = fmax(fmin(d0,edges[k+1])-edges[k],0.0);
                const double a = fmax(fmin(fmin(r,d0),edges[k+1])-edges[k],0.0);
                if (h > 0.0 && a > 0.0) {
                    const double f = a/h;
                    const long long p = (long long)k*N+i;
                    const double w = original[p];
                    const double next = a >= h ? 0.0 : w-w*f;
                    if (!(isfinite(f) && f >= 0.0 && f <= 1.0 && isfinite(next) && next >= 0.0 && next <= w)) flag = 2;
                    else { out[p] = next; debit += w-next; }
                }
            }
        }
    }
    __shared__ double sums[128];
    __shared__ unsigned int flags[128];
    sums[lane] = debit; flags[lane] = flag; __syncthreads();
    for (int stride=64; stride>0; stride>>=1) {
        if (lane<stride) { sums[lane]+=sums[lane+stride]; flags[lane]|=flags[lane+stride]; }
        __syncthreads();
    }
    if (lane==0) { partial[blockIdx.x]=sums[0]; bad[blockIdx.x]=flags[0]; }
}
'''


def remove_cuda(column, state, old_depth, new_depth, active, indices, *, edges_host, batch_cells, quota):
    """Genuine intermediate state on the OLD column, with independent closure.

    The caller supplies sealed native host depth/mask records and sorted erosion
    indices. Only B-sized depth/index tiles and block-sum packets cross devices.
    Neither the accepted state nor any bed/property/history leaf is mutated.
    """
    from maple.core.backend import to_host, to_device
    from maple_syrup import floating_soil_layers_cuda as fcu
    cp = fcu._rc().require_cuda()
    dev = fcu.gate_device(cp, column.device_id)
    if column.backend != "cuda":
        raise fsl.FloatingSoilError("resident CUDA column required")
    fsl._check_state(column, state)
    L, N = state.water_m.shape
    B = fsl._count(batch_cells, "batch_cells", minimum=1)
    d_need, h_need = extra_memory(L, N, B)
    fcu.admit(cp, dev, d_need, h_need, quota, "native wind erosion water loss")
    _host_metadata(edges_host, old_depth, new_depth, active, state.water_m.shape)
    if (type(indices) is not np.ndarray or indices.dtype != np.int64 or indices.ndim != 1 or not indices.flags.c_contiguous
            or (indices.size and (indices[0] < 0 or indices[-1] >= N or np.any(indices[1:] <= indices[:-1])))
            or np.any(~active[indices]) or np.any(new_depth[indices] >= old_depth[indices])):
        raise fsl.FloatingSoilError("sorted unique active net-eroded native indices required")
    fcu.raise_flags(fcu.state_check(cp, column, state.water_m, initial=False), fcu.STATE_FLAG_TEXT, "prewind soil water")
    before = float(fsl.floating_storage_m3(column, state, **quota))
    if not indices.size:
        return state, _receipt(before, before, 0.0, L, N, 0)
    from maple_syrup.routing_cuda import COMPILE_OPTIONS
    with _LOCK:
        kernel = _KERNELS.get(dev)
        if kernel is None:
            kernel = cp.RawKernel(_SOURCE, "wind_net_erosion_loss", options=COMPILE_OPTIONS, backend="nvrtc")
            _KERNELS[dev] = kernel
    water = cp.array(state.water_m, copy=True)
    total = []
    for offset in range(0, indices.size, B):
        tile = indices[offset:offset+B]
        n = int(tile.size); blocks = (n+THREADS-1)//THREADS
        idx = to_device(tile, cp)
        nd = to_device(np.ascontiguousarray(new_depth[tile]), cp)
        partial = cp.empty(blocks, dtype=cp.float64)
        flags = cp.empty(blocks, dtype=cp.uint32)
        kernel((blocks,), (THREADS,), (np.int64(n), np.int64(N), np.int32(L), idx, nd,
            column._maps['soil_depth'], column._maps['edges'], state.water_m, water, partial, flags))
        flag_host = np.asarray(to_host(flags))
        if np.any(flag_host):
            raise fsl.FloatingSoilError("native wind erosion debit refused an invalid layer/strip")
        total.extend(float(x) for x in np.asarray(to_host(partial)))
        del idx, nd, partial, flags, flag_host
    reduced = fsl.floating_continued_state(column, water, float(state.t_s), **quota)
    del water
    # Check every unselected column with bounded comparisons before publication.
    selected = np.zeros(N, dtype=bool); selected[indices] = True
    for start in range(0, N, B):
        stop = min(start+B, N)
        keep = to_device(~selected[start:stop], cp)
        if not bool(to_host(cp.array_equal(reduced.water_m[:,start:stop][:,keep], state.water_m[:,start:stop][:,keep]))):
            raise fsl.FloatingSoilError("wind erosion changed an unselected soil-water column")
        del keep
    after = float(fsl.floating_storage_m3(column, reduced, **quota))
    loss = math.fsum(total) * float(column.cell_area_m2)
    return reduced, _receipt(before, after, loss, L, N, int(indices.size))


def kernel_record():
    from maple_syrup.routing_cuda import COMPILE_OPTIONS
    return dict(schema=SCHEMA, source_sha256=hashlib.sha256(_SOURCE.encode()).hexdigest(),
                compile_options=list(COMPILE_OPTIONS), threads=THREADS)
