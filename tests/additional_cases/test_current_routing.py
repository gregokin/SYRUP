"""Current-source strict-refusal, native-zero-outlet and 30-step NumPy/Numba/CUDA controls.

Root-authored, independently reviewed and adopted. Self-contained: no historical MAPLE39 cache or case artifacts.
Numba/CuPy are optional and skip honestly only when the package/device is absent (real compile/launch failures fail).
"""
import numpy as np
import pytest
from maple_syrup.routing import build_routing_graph,route_step,RoutingGraphError,EXPORT

def geometry(xp=np):
    z=np.full((4,5),10.0);z[1:-1,1:-1]=[[2.,1.,.5],[3.,1.5,3.]]
    a=np.array([[False,True,False],[False,True,False]])
    ex=np.ones((4,5),dtype=bool);ex[1:-1,1:-1]=~a
    return z,ex,np.full(a.shape,21.45),a

def graph(xp=np,**options):
    z,e,ff,a=geometry()
    return build_routing_graph(z,e,ff,.5,active_mask=a,nodata_value=-9999.,xp=xp,**options)

def test_strict_and_incomplete_optins_refuse_without_mutation():
    for kw in ({},{'allow_pit_storage':True},{'allow_masked_nodata':True},{'allow_pit_storage':True,'allow_flat_storage':True}):
        z,e,ff,a=geometry();before=[x.copy() for x in (z,e,ff,a)]
        with pytest.raises(RoutingGraphError,match='edge rule'):
            build_routing_graph(z,e,ff,.5,active_mask=a,nodata_value=-9999.,**kw)
        for x,y in zip((z,e,ff,a),before):np.testing.assert_array_equal(x,y)

@pytest.mark.parametrize('flat',[False,True])
def test_native_zero_outlet_remains_export_without_becoming_pit(flat):
    g=graph(allow_masked_nodata=True,allow_pit_storage=True,allow_flat_storage=flat)
    assert int(g.receiver[0,1])==EXPORT and bool(g.outlet[0,1]) and not bool(g.pit_storage[0,1])
    assert int(g.aspect[0,1])==2 and float(g.slope[0,1])==0 and bool(g.edge_rule_applied[0,1])
    assert float(np.asarray(g.conveyance).reshape(g.shape)[0,1])==0
    assert int(g.receiver[1,1])==1

@pytest.mark.parametrize('solver',['bisection','newton'])
@pytest.mark.parametrize('device',[False,True])
def test_thirty_step_retention_and_cpu_compiled_or_cuda_parity(solver,device):
    if device:
        cp=pytest.importorskip('cupy')
        if cp.cuda.runtime.getDeviceCount()==0:pytest.skip('No available CUDA device')
        xp=cp; implementation='cuda';host=lambda x:cp.asnumpy(x)
    else:
        pytest.importorskip('numba')
        xp=np;implementation='numba';host=np.asarray
    kw={'allow_masked_nodata':True,'allow_pit_storage':True,'allow_flat_storage':True}
    refg=graph(**kw);g=graph(xp=xp,**kw)
    assert g.input_sha256==refg.input_sha256
    h=np.where(geometry()[3],.001,0.);ref=h.copy();got=xp.asarray(h.copy());initial=float(h.sum()*.25)
    for n in range(30):
        r=route_step(refg,ref,ref,.25,root_solver=solver)
        s=route_step(g,got,got,.25,root_solver=solver,implementation=implementation)
        for name in ('depth_m','discharge_m2_s','inflow_m2_s','face_volume_m3'):
            np.testing.assert_allclose(host(getattr(s,name)),getattr(r,name),rtol=2e-12,atol=1e-14)
        ref=r.depth_m;got=s.depth_m
        assert abs(float(host(got).sum()*.25)-initial)<1e-14
        assert np.all(host(got)[~geometry()[3]]==0)
        assert float(host(s.discharge_m2_s)[0,1])==0
    assert float(host(got)[0,1])>.001 and float(host(got)[1,1])<.001
