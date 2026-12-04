"""Actual MAPLE finite-bed transaction, restart and net-refresh controls."""
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
import pytest

T=Path(__file__).resolve().parents[1]
for path in (T,T/'pond_event'):
    sys.path.insert(0,str(path))
from pond_helpers import make_bed, make_topology, make_event, initial, east_outlets, plane, move_mass
from pond_checkpoint.pond_fixture import IDENTITY,assert_tree_equal,fingerprint
from maple_syrup.pond_checkpoint import save_pond_checkpoint,load_pond_checkpoint,PondCheckpointError
from maple_syrup.pond_event import PondEventControl,PondEventError
from maple_syrup.experimental_storm import ExperimentalControl
from maple_syrup.pond_implicit_pressure import ImplicitPressureHydraulicControl as Control
from maple_syrup.rainfall import constant_rainfall


def native(backend='numpy',hyd=None):
    from maple.core.parameters.topographic_commit import TopographicCommitSpec
    spec=TopographicCommitSpec(commit_interval_s=1e9,active_layer_turnover_fraction_trigger=.9,pending_elevation_trigger_m=.00075)
    bed,ctx=make_bed(plane(),depth=.003,spec=spec)
    topo=make_topology(bed,east_outlets(3,4),drop=.02)
    control=PondEventControl(backend=backend,hydraulic=hyd or Control(),time=ExperimentalControl(max_dt_s=.1,min_dt_s=1/1024,max_retries=12,max_steps=50000))
    ev=make_event(bed,ctx,topo,control=control,ksat=0.,schedule=constant_rainfall(0.,5.,60.))
    return ev,initial(ev,bed),ctx


@pytest.mark.parametrize('backend',['numpy','numba'])
def test_native_bed_balances_and_checkpoint_after_refresh(backend,tmp_path):
    ev,s,ctx=native(backend)
    a=ev.evolve(s,.3).state
    assert a.topology.generation==0
    moved=replace(a,bed=move_mass(a.bed,ctx,(1,1),(1,2),.0013))
    before=fingerprint(moved)
    result=ev.step(moved,0.,.1)
    assert fingerprint(moved)==before
    assert result.record.refreshed and result.state.topology.generation==1
    s=ev.evolve(result.state,.6).state
    audit=ev.audit(s)
    assert audit['water']['closes'] and audit['sediment']['closes']
    path=save_pond_checkpoint(tmp_path/'checkpoint',s,ev,IDENTITY)
    fresh,_,_=native(backend)
    loaded=load_pond_checkpoint(path,fresh,IDENTITY)
    assert_tree_equal(s,loaded)
    one=ev.evolve(s,.9).state;two=fresh.evolve(loaded,.9).state
    assert_tree_equal(one,two)
    wrong,_,_=native(backend,Control(max_sweeps=255))
    with pytest.raises(PondCheckpointError):load_pond_checkpoint(path,wrong,IDENTITY)


def test_cpu_backends_native_fields_agree():
    ea,a,_=native('numpy');eb,b,_=native('numba')
    a=ea.evolve(a,.5).state;b=eb.evolve(b,.5).state
    np.testing.assert_allclose(a.hydraulic.depth_m,b.hydraulic.depth_m,rtol=1e-13,atol=1e-18)
    np.testing.assert_allclose(a.bed.water.mobile_mass_by_cell_class_kg,b.bed.water.mobile_mass_by_cell_class_kg,rtol=1e-12,atol=1e-15)
    for ev,s in ((ea,a),(eb,b)):
        audit=ev.audit(s);assert audit['water']['closes'] and audit['sediment']['closes']


def test_explicit_unsupported_paths():
    with pytest.raises(PondEventError):PondEventControl(bed_storage='windowed',hydraulic=Control()).validated()
    # Stage B lifts the old CUDA refusal of the CONTROL (the CUDA solver exists); windowed + CUDA stays refused, and a CUDA control with host (NumPy) column/sediment parameters is refused at construction
    PondEventControl(backend='cuda',hydraulic=Control()).validated()
    with pytest.raises(PondEventError):PondEventControl(backend='cuda',bed_storage='windowed',hydraulic=Control()).validated()
