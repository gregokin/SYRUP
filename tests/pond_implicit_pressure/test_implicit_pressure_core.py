"""Independent analytic/storage controls for the experimental implicit solver."""
import sys
from pathlib import Path
from dataclasses import replace
import math

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'pond_method5'))
from m5_helpers import params_for
from maple_syrup.pond_network import OutletFace, build_pond_topology
from maple_syrup.pond_hydraulics import build_pond_hydraulics, uniform_rain_rate
from maple_syrup.pond_implicit_pressure import ImplicitPressureHydraulicControl as Control, ImplicitPressureError
from maple_syrup.experimental_hydrology import HydraulicStepRejected, implicit_quadratic_friction_flux, stage_face_diagnostics


def make(z, backend='numpy', outlets=(), active=None, control=None, friction=2., dx=.5):
    z=np.asarray(z,dtype=np.float64)
    active=np.ones(z.shape,dtype=bool) if active is None else active
    full=np.full((z.shape[0]+2,z.shape[1]+2),float(z.max()+2.))
    full[1:-1,1:-1]=z
    for o in outlets:
        full[o.row+1+o.d_row,o.col+1+o.d_col]=z[o.row,o.col]-.01
    t=build_pond_topology(full,active,np.full(z.shape,friction),dx,list(outlets),allow_closed_components=True)
    return build_pond_hydraulics(t,params_for(t),backend=backend,control=control or Control())


def initial(p,h):
    return p.initial_state(np.asarray(h,dtype=np.float64),np.zeros(p.shape))


def advance(p,s,dt=.1,rain=0.):
    return p.solver.step(uniform_rain_rate(p,rain),s,dt)


@pytest.mark.parametrize('backend',['numpy','numba'])
def test_two_cell_closed_wet_solution(backend):
    p=make([[0.,0.]],backend)
    st=initial(p,[[.02,.01]])
    qold=.001
    q=st.qx_m2_s.copy();q[0,1]=qold;st=replace(st,qx_m2_s=q)
    dt=.1;dx=.5;hf=.02;g=9.81;f=2.
    alpha=dt*f/(8*hf*hf);beta=1+2*g*dt*dt*hf/(dx*dx)
    rhs=qold-g*dt*hf/dx*(.01-.02)
    expected=2*rhs/(beta+math.sqrt(beta*beta+4*alpha*abs(rhs)))
    step=advance(p,st,dt)
    assert step.state.qx_m2_s[0,1]==pytest.approx(expected,rel=3e-14,abs=1e-18)
    np.testing.assert_allclose(step.state.depth_m,[[.02-dt/dx*expected,.01+dt/dx*expected]],rtol=3e-15,atol=0)
    assert abs(step.storage_change_m3)<1e-17 and step.export_m3==0.
    assert np.all(step.state.depth_m>0)


@pytest.mark.parametrize('backend',['numpy','numba'])
def test_lake_at_rest_and_thin_closed_cells(backend):
    for scale in [1.,1e-12,1e-100]:
        z=np.array([[0.,.125,.25],[.125,0.,.125]])*scale
        h=.5*scale-z
        p=make(z,backend)
        st=initial(p,h)
        step=advance(p,st,.05)
        np.testing.assert_array_equal(step.state.depth_m,h)
        assert not np.any(step.state.qx_m2_s) and not np.any(step.state.qy_m2_s)
        assert step.nonlinear_sweeps==0 and step.budget_residual_m3==0.


@pytest.mark.parametrize('backend',['numpy','numba'])
def test_dry_cell_cannot_supply_old_inward_momentum(backend):
    p=make([[0.,.005]],backend)
    st=initial(p,[[.01,0.]])
    q=st.qx_m2_s.copy();q[0,1]=-.01;st=replace(st,qx_m2_s=q)
    step=advance(p,st,.1)
    assert step.state.qx_m2_s[0,1]==0.
    # Wet-cell roundoff follows the existing native 32eps local contract;
    # the zero-storage cell and its only flux must be EXACTLY zero.
    bound=32*np.finfo(float).eps*(step.state.depth_m+st.depth_m)
    assert np.all(np.abs(step.state.depth_m-st.depth_m)<=bound)
    assert step.state.depth_m[0,1]==0.0 and step.dry_multiplier_cells==1
    assert step.export_m3==0 and step.max_cell_balance_residual_m<=float(bound.max())


@pytest.mark.parametrize('backend',['numpy','numba'])
def test_wet_front_above_lip_conserves(backend):
    p=make([[0.,.005]],backend)
    st=initial(p,[[.01,0.]])
    step=advance(p,st,.1)
    assert step.state.depth_m[0,1]>0 and np.all(step.state.depth_m>=0)
    assert step.state.qx_m2_s[0,1]>0
    assert float(step.state.depth_m.sum())==pytest.approx(.01,rel=2e-15)
    assert 'implicit' in stage_face_diagnostics(step)['stage']


@pytest.mark.parametrize('backend',['numpy','numba'])
def test_single_cell_implicit_outlet_and_inactive_storage(backend):
    p=make([[0.]],backend,[OutletFace(0,0,0,1)])
    st=initial(p,[[.01]])
    step=advance(p,st,.1)
    k=math.sqrt(8*9.81*(.01/.5)/2)
    h=float(step.state.depth_m[0,0])
    assert h+.1/.5*k*h**1.5==pytest.approx(.01,rel=2e-15)
    assert step.state.qx_m2_s[0,1]==pytest.approx(k*h**1.5,rel=2e-15)
    assert step.export_m3==pytest.approx((.01-h)*.25,rel=1e-13)


@pytest.mark.parametrize('backend',['numpy','numba'])
def test_unchanged_on_cfl_and_iteration_failure(backend):
    p=make([[0.,0.]],backend,control=Control(max_sweeps=1,max_scalar_iterations=1))
    st=initial(p,[[.02,.01]])
    before=st.depth_m.copy()
    with pytest.raises(HydraulicStepRejected):advance(p,st,.1)
    np.testing.assert_array_equal(st.depth_m,before)
    with pytest.raises(HydraulicStepRejected):advance(p,st,100.)
    np.testing.assert_array_equal(st.depth_m,before)


def test_numpy_numba_same_pressure_and_face_volumes():
    z=np.array([[.003,.002,.001],[.002,.001,0.]])
    pa,pb=make(z,'numpy'),make(z,'numba')
    a=initial(pa,np.full(z.shape,.01));b=initial(pb,np.full(z.shape,.01))
    for _ in range(5):
        ra,rb=advance(pa,a),advance(pb,b)
        np.testing.assert_allclose(ra.state.depth_m,rb.state.depth_m,rtol=3e-15,atol=0)
        for key in ['x','y']:np.testing.assert_allclose(ra.face_volume_m3[key],rb.face_volume_m3[key],rtol=1e-13,atol=1e-20)
        a,b=ra.state,rb.state


def test_refused_controls_and_gpu_not_fallback():
    for c in [Control(cfl_max=True),Control(cfl_max=1.),Control(limiter='donor'),Control(max_sweeps=0),Control(friction_treatment='lagged')]:
        with pytest.raises(ImplicitPressureError):c.validated()
    # Stage B: a 'cuda' request is served by the CUDA solver; it never falls back to the CPU. Without a device (or with NumPy column parameters) it is a typed refusal, never a CPU PondHydraulics.
    from maple_syrup.routing_cuda import CudaUnavailableError
    with pytest.raises((ImplicitPressureError, CudaUnavailableError)):make([[0.]],'cuda')


@pytest.mark.parametrize('backend',['numpy','numba'])
def test_depression_holds_water_then_overflows_raised_lip(backend):
    p=make([[0.,.005,0.,0.]],backend,[OutletFace(0,3,0,1)])
    st=initial(p,[[0.,0.,0.,0.]])
    rain=.0003;dt=.1;export=0.;crossing=[]
    forcing=np.array([[rain,0.,0.,0.]],dtype=np.float64)
    for i in range(300):
        step=p.solver.step(forcing,st,dt)
        export+=step.export_m3
        if i<20:assert step.state.qx_m2_s[0,1]==0., 'below lip, water must be retained'
        crossing.append(float(step.state.qx_m2_s[0,1]))
        st=step.state
    assert max(crossing)>0., 'pond must spill across rising bed once its surface reaches the lip'
    assert export>0. and np.all(st.depth_m>=0)
    received=rain*dt*300*.25
    assert float(st.depth_m.sum())*.25+export==pytest.approx(received,rel=2e-13,abs=1e-16)


@pytest.mark.parametrize('backend',['numpy','numba'])
def test_closed_momentum_dissipation_for_one_frozen_face_stage(backend):
    p=make([[0.,0.]],backend)
    st=initial(p,[[.01,.01]])
    q=st.qx_m2_s.copy();q[0,1]=.001;st=replace(st,qx_m2_s=q)
    step=advance(p,st,.1)
    hf=.01;g=9.81
    e0=float(np.sum(.5*st.depth_m**2))+.001**2/(2*g*hf)
    e1=float(np.sum(.5*step.state.depth_m**2))+step.state.qx_m2_s[0,1]**2/(2*g*hf)
    assert e1<e0
    assert float(step.state.depth_m.sum())==pytest.approx(.02,rel=3e-15)


def test_small_wet_grid_matches_independent_dense_nonlinear_reference():
    scipy=pytest.importorskip('scipy.optimize')
    z=np.array([[.001,.002,0.],[.002,0.,.001]])
    h=np.array([[.02,.021,.019],[.022,.018,.02]])
    p=make(z,'numba')
    st=initial(p,h)
    dt=.1;dx=.5;g=9.81;f=2.
    step=advance(p,st,dt)
    # Independently assemble all physical internal faces; no production solver,
    # its graph, phi or root functions participate in the dense reference.
    edges=[]
    for r in range(2):
        for c in range(3):
            for rr,cc in ((r,c+1),(r+1,c)):
                if rr<2 and cc<3:
                    hf=max(z[r,c]+h[r,c],z[rr,cc]+h[rr,cc])-max(z[r,c],z[rr,cc])
                    edges.append((r*3+c,rr*3+cc,hf))
    def residual(newh):
        res=newh-h.ravel()
        eta=z.ravel()+newh
        for a,b,hf in edges:
            n=-g*dt*hf/dx*(eta[b]-eta[a])
            alpha=dt*f/(8*hf*hf)
            q=2*n/(1+math.sqrt(1+4*alpha*abs(n)))
            res[a]+=dt/dx*q;res[b]-=dt/dx*q
        return res
    ref=scipy.root(residual,h.ravel(),tol=1e-11)
    assert ref.success and np.max(np.abs(residual(ref.x)))<1e-14
    np.testing.assert_allclose(step.state.depth_m,ref.x.reshape(h.shape),rtol=0,atol=2e-14)


@pytest.mark.parametrize('backend',['numpy','numba'])
def test_unrepresentable_pressure_coefficient_rejects_before_division(backend):
    p=make([[0.,0.]],backend)
    st=initial(p,[[1e-320,0.]])
    q=st.qx_m2_s.copy();q[0,1]=1e300;st=replace(st,qx_m2_s=q)
    before=st.depth_m.copy()
    with pytest.raises(HydraulicStepRejected):advance(p,st,1e-12)
    np.testing.assert_array_equal(st.depth_m,before)
