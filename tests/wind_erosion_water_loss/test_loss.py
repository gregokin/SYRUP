"""Illustrative analytic tests. No actual terrain or simulation payloads."""
from types import SimpleNamespace
import copy
import numpy as np
import pytest

from maple_syrup import floating_wind_water_loss as loss
from maple_syrup import floating_wind_handoff_cuda as wh
from maple_syrup import floating_event_lifecycle as lc
from maple_syrup import floating_soil_layers as fsl
from maple_syrup import native_floating_soil as nfs

EDGES = np.array([0., .125, .25, .5])


def evaluate(old, new, water, active=None, area=1.):
    old=np.ascontiguousarray(old,dtype=np.float64);new=np.ascontiguousarray(new,dtype=np.float64)
    water=np.ascontiguousarray(water,dtype=np.float64)
    active=np.ones(old.size,dtype=bool) if active is None else np.ascontiguousarray(active,dtype=bool)
    return loss.remove_numpy(EDGES,old,new,water,active,cell_area_m2=area,
        available_bytes_fn=lambda:1<<30,memory_budget_bytes=16<<20)


def context_record(policy='preserve'):
    rec=dict(schema=wh.CONTEXT_SCHEMA,shape=[1,1],n_classes=1,
        descriptor_sha256='a'*64,source_witness='b'*64,config_sha256='c'*64,
        representation='dense',backend='cuda',device_id=0)
    if policy==loss.REMOVE:rec.update(schema=wh.CONTEXT_SCHEMA_LOSS,soil_water_policy=policy)
    return rec


def ledger():
    return dict(storage0_m3=1.,rain_m3=0.,drainage_m3=0.,outlet_export_m3=0.,
        bottom_export_m3=0.,surface_return_m3=0.,bound_m3=0.,n_refreshes=0,n_occurrences=0)


def test_multilayer_analytic_topstrip_keeps_existing_layer_frame():
    water=np.array([[.03125],[.0625],[.125]])
    before=water.copy()
    out,r=evaluate([.5],[.3125],water)
    np.testing.assert_array_equal(out,np.array([[0.],[.03125],[.125]]))
    assert r.loss_m3==.0625 and r.residual_m3==0.
    np.testing.assert_array_equal(water,before)
    assert out[2,0]==water[2,0]  # no S1 shift or advection


@pytest.mark.parametrize('area',[.0625,1.,4.])
def test_partial_cover_uniform_moisture_has_exact_geometric_loss(area):
    out,r=evaluate([.0625],[.03125],[[.015625],[0.],[0.]],area=area)
    assert out[0,0]==.0078125
    assert r.loss_m3==.25*(.0625-.03125)*area
    assert r.storage_before_m3-r.storage_after_m3==r.loss_m3


def test_full_erosion_removes_even_residual_bound_water_once():
    out,r=evaluate([.0625],[0.],[[.001],[0.],[0.]])
    assert np.count_nonzero(out)==0 and r.loss_m3==.001
    again,q=evaluate([0.],[0.],out)
    np.testing.assert_array_equal(again,out)
    assert q.loss_m3==q.bound_m3==q.residual_m3==0.


def test_raw_depth_erosion_above_profile_bottom_is_not_hydraulic_change():
    cfg=SimpleNamespace(nominal_edges_m=EDGES,layers=SimpleNamespace(n_layers=3),bottom_drainage='closed')
    assert not nfs._geometry_changed(cfg,np.array([1.]),np.array([.9375]))[0]
    out,r=evaluate([1.],[.9375],[[.03125],[.0625],[.125]])
    assert r.n_eroded_columns==1 and r.loss_m3==.015625
    np.testing.assert_array_equal(out,np.array([[.015625],[.0625],[.125]]))


@pytest.mark.parametrize('old,new',[(.5,.3125),(.0625,.03125),(.0625,.125),(1.,.9375),(.0625,.0625)])
def test_depth_loss_agrees_with_native_fixed_base_physical_surface(old,new):
    from maple.core.parameters.geometry import GeometrySpec
    from maple.core.boundaries import resolve_axis_boundary
    from maple.core.types.active_layer import ActiveLayerState
    from maple.core.types.voxel import VoxelColumnState
    from maple.core.types.fixed_base import fixed_base_state_from_elevation
    from maple.surface.active_layer.diagnostics import diagnose_combined_surface_state
    from maple_syrup.compact_soil_profile import canonical_depth_m
    g=GeometrySpec(nx=1,ny=1,dx_m=.25,dy_m=.25,boundary_x=resolve_axis_boundary('periodic'),
        boundary_y=resolve_axis_boundary('periodic'),voxel_dz_m=.125,bulk_density_kg_m3=1250.,active_layer_thickness_m=.015625)
    base=fixed_base_state_from_elevation(np.array([[8.]]),source='uniform',source_label='illustrative exact binary test bed')
    def native(depth):
        cap=min(depth,.015625);remaining=depth-cap
        voxel=np.zeros((1,1,32,1))
        for k in range(32):
            h=min(max(remaining-k*.125,0.),.125)
            voxel[0,0,k,0]=h*1250.*.0625
        active=np.array([[[cap*1250.*.0625]]])
        vs=VoxelColumnState(mass_kg=voxel);aa=ActiveLayerState(mass_kg=active)
        surface=diagnose_combined_surface_state(vs,aa,g,0.,fixed_base=base).combined_elevation_m[0,0]
        depth_read=canonical_depth_m(voxel.reshape(1,32,1),active.reshape(1,1),g)[0]
        return surface,depth_read
    z0,d0=native(old);z1,d1=native(new)
    assert (z0-z1)==(d0-d1)  # independent actual MAPLE surface, exact binary operands
    widths=np.maximum(np.minimum(old,EDGES[1:])-EDGES[:-1],0.)
    _,receipt=evaluate([d0],[d1],(.25*widths).reshape(3,1),area=.0625)
    assert receipt.loss_m3==.25*min(max(z0-z1,0.),EDGES[-1])*.0625


@pytest.mark.parametrize('new',[.0625,.125,.5])
def test_deposition_or_net_noop_has_no_added_or_removed_water(new):
    water=np.array([[.01],[0.],[0.]])
    out,r=evaluate([.0625],[new],water)
    assert out.tobytes()==water.tobytes()
    assert r.loss_m3==r.bound_m3==r.residual_m3==0.


def test_erosion_beyond_modeled_depth_removes_all_tracked_water_no_deep_import():
    out,r=evaluate([2.],[1.],[[.03125],[.0625],[.125]])
    assert np.count_nonzero(out)==0 and r.loss_m3==.21875


def test_mixed_cells_inactive_and_deposits_keep_input_bits():
    water=np.array([[.015625,.01,.123],[0.,0.,.456],[0.,0.,.789]])
    out,r=evaluate([.0625,.0625,.0625],[.03125,.125,0.],water,[True,True,False])
    assert out[:,1:].tobytes()==water[:,1:].tobytes()
    assert r.n_eroded_columns==1 and r.loss_m3==.0078125


def test_tiny_actual_depth_is_not_snapped_or_floored():
    water=np.array([[2e-311],[0.],[0.]])
    out,r=evaluate([1e-310],[5e-311],water)
    assert out[0,0]>0 and r.loss_m3>0
    assert abs(r.residual_m3)<=r.bound_m3


@pytest.mark.parametrize('value',[None,False,'erosion','carried_with_sediment'])
def test_policy_rejects_unknown_or_deferred_laws(value):
    with pytest.raises(fsl.FloatingSoilError):loss.policy(value)


def test_preserve_context_record_closed_vocabulary_stays_unchanged():
    rec=context_record()
    before=copy.deepcopy(rec)
    assert wh.record_soil_water_policy(rec,ledger())==loss.PRESERVE
    assert rec==before and 'soil_water_policy' not in rec


def test_new_context_policy_requires_its_new_schema_and_optional_ledger():
    rec=context_record(loss.REMOVE);led=ledger();led['wind_erosion_loss_m3']=0.
    assert wh.record_soil_water_policy(rec,led)==loss.REMOVE
    for bad in (dict(rec,schema=wh.CONTEXT_SCHEMA),dict(rec,soil_water_policy='preserve'),
                {k:v for k,v in rec.items() if k!='soil_water_policy'}):
        with pytest.raises(wh.WindHandoffError):wh.record_soil_water_policy(bad,led)
    with pytest.raises(wh.WindHandoffError):wh.record_soil_water_policy(rec,ledger())
    with pytest.raises(wh.WindHandoffError):wh.record_soil_water_policy(context_record(),led)


def test_explicit_loss_ledger_closes_and_never_changes_other_export_terms():
    old=ledger();base=lc._scalar_ledger(old)
    assert base==old and 'wind_erosion_loss_m3' not in base
    led=dict(old,wind_erosion_loss_m3=.125)
    r,b=lc._balance_check(led,.875)
    assert r==0. and b>=0
    assert lc._scalar_ledger(led)['wind_erosion_loss_m3']==.125
    assert led['bottom_export_m3']==led['drainage_m3']==led['outlet_export_m3']==0
    with pytest.raises(lc.LifecycleError):lc._balance_check(led,1.)


@pytest.mark.parametrize('value',[-1.,float('nan'),float('inf'),True,'1'])
def test_loss_ledger_rejects_invalid_values(value):
    with pytest.raises(lc.LifecycleError):lc._scalar_ledger(dict(ledger(),wind_erosion_loss_m3=value))


def test_existing_cpu_handoff_refuses_optin_before_any_owner_work():
    from maple_syrup import floating_wind_handoff as cpu
    with pytest.raises(cpu.WindHandoffError,match='CUDA'):
        cpu.start_wind_boundary(None,None,None,bed_context=None,limits=None,
            available_bytes_fn=lambda:0,soil_water_policy=loss.REMOVE)
    with pytest.raises(cpu.WindHandoffError,match='CUDA'):
        cpu.stage_wind_handoff(None,None,None,None,context=None,occurrence_id='x',start_s=0.,
            limits=None,available_bytes_fn=lambda:0,soil_water_policy=loss.REMOVE)


def test_memory_refusal_precedes_reference_output_allocation():
    with pytest.raises(fsl.FloatingMemoryError):
        loss.remove_numpy(EDGES,np.array([.0625]),np.array([0.]),np.array([[.01],[0.],[0.]]),
            np.array([True]),cell_area_m2=1.,available_bytes_fn=lambda:0,memory_budget_bytes=1)


@pytest.mark.cuda
@pytest.mark.parametrize('batch',[1,3,128])
def test_real_cuda_component_agrees_with_analytic_reference(batch):
    cp=pytest.importorskip('cupy')
    try:cp.cuda.runtime.getDevice()
    except Exception as exc:pytest.skip(f'CUDA unavailable: {exc}')
    from maple.core.backend import to_device,to_host
    old=np.array([.5,.0625,1.,.0625,.0625])
    new=np.array([.3125,.03125,.9375,.125,0.])
    active=np.array([True,True,True,True,False])
    water=np.array([[.03125,.015625,.03125,.01,.123],[.0625,0.,.0625,0.,.456],[.125,0.,.125,0.,.789]])
    q=dict(memory_budget_bytes=64<<20,host_memory_budget_bytes=64<<20)
    col=fsl.prepare_floating_column(EDGES,theta_residual=0.,theta_field_capacity=.2,theta_saturation=.8,
        diffusivity_m2_s=0.,theta_evaporation_stress=.3,soil_depth_m=to_device(old,cp),active_mask=to_device(active,cp),
        cell_area_m2=1.,backend='cuda',**q)
    state=fsl.floating_continued_state(col,to_device(water,cp),0.,**q)
    idx=np.ascontiguousarray(np.flatnonzero(active & (new<old)),dtype=np.int64)
    reduced,r=loss.remove_cuda(col,state,old,new,active,idx,edges_host=EDGES,batch_cells=batch,quota=q)
    reference,rr=evaluate(old,new,water,active)
    np.testing.assert_array_equal(to_host(reduced.water_m),reference)
    np.testing.assert_array_equal(to_host(state.water_m),water)
    assert r.loss_m3==rr.loss_m3 and abs(r.residual_m3)<=r.bound_m3
