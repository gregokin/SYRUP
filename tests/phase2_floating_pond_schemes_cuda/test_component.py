"""Stage B component/coupled controls: the typed implicit-pressure and method-5 options on the REAL device, bucket AND layered, against the CPU twin. SYRUP_RELEASE_GPU=1 on a free GPU0 only."""
from __future__ import annotations

import numpy as np
import pytest
from fpond_builders import ph
from gbuild import RAIN, assert_close, bucket, digest, fields, host, layered, needs_gpu, north_outlets, north_plane, run

pytestmark = needs_gpu
SCHEMES = ["implicit", "method5"]


def terrains():
    return {"plane": dict(), "tiny_film": dict(depth=1.0e-6), "dry_front": dict(depth=0.0)}


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("terrain", ["plane", "tiny_film", "dry_front"])
def test_bucket_device_matches_cpu(scheme, terrain):
    kw = terrains()[terrain]
    cev, cst, *_ = bucket(scheme, backend="numpy", ksat=2e-6, splash=True, **kw)
    gev, gst, *_ = bucket(scheme, backend="cuda", ksat=2e-6, splash=True, **kw)
    cst, gst = run(cev, cst, 25), run(gev, gst, 25)
    assert_close(fields(cev, cst), fields(gev, gst))
    for ev, st in ((cev, cst), (gev, gst)):
        a = ev.audit(st)
        assert a["water"]["closes"] and a["sediment"]["closes"]


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("terrain", ["plane", "tiny_film", "dry_front"])
def test_layered_device_matches_cpu_and_repeats_bitwise(scheme, terrain):
    kw = terrains()[terrain]
    cev, cst, _b, _c, cvert, _o = layered(scheme, backend="numpy", splash=True, saturation=0.6, **kw)
    gev, gst, _b, _c, gvert, _o = layered(scheme, backend="cuda", splash=True, saturation=0.6, **kw)
    g2ev, g2st, _b, _c, g2vert, _o = layered(scheme, backend="cuda", splash=True, saturation=0.6, **kw)
    cst, gst, g2st = run(cev, cst, 25), run(gev, gst, 25), run(g2ev, g2st, 25)
    assert_close(fields(cev, cst, cvert), fields(gev, gst, gvert))
    assert digest(fields(gev, gst, gvert)) == digest(fields(g2ev, g2st, g2vert))  # same-GPU repeat is bitwise
    assert gvert.stats.touched_columns == cvert.stats.touched_columns and gvert.stats.depth_changed_columns == cvert.stats.depth_changed_columns
    for ev, st in ((cev, cst), (gev, gst)):
        a = ev.audit(st)
        assert a["water"]["closes"] and a["sediment"]["closes"]


@pytest.mark.parametrize("scheme", ["implicit"])
def test_y_oriented_flow_signed_faces(scheme):
    z = north_plane()
    outs = north_outlets(*z.shape)
    cev, cst, *_ = layered(scheme, backend="numpy", surface=z, outlets=outs, depth=0.002, splash=True)
    gev, gst, *_ = layered(scheme, backend="cuda", surface=z, outlets=outs, depth=0.002, splash=True)
    cst, gst = run(cev, cst, 20), run(gev, gst, 20)
    np.testing.assert_allclose(host(gst.hydraulic.qy_m2_s), np.asarray(cst.hydraulic.qy_m2_s), rtol=1e-9, atol=1e-12)
    assert float(np.abs(np.asarray(cst.hydraulic.qy_m2_s)).max()) > 0.0
    assert gev.audit(gst)["water"]["closes"]
