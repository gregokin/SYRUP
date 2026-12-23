"""Actual CUDA handoff/codec tests through a concrete small native provider.

Set MAPLE_SYRUP_WIND_LOSS_FIXTURE=module:callable. callable(kind) must return a
NEW independent small live native case for kind eroded_full/eroded_shallow/exposed:
lineage, wind_context (started with remove_net_erosion), finalized (actual native
finalized wind result/candidate), limits, quota, factory, identity,
original_topology, closure_history, terrain_source, bed_context, device_id and
advance_water(lineage, head) running a genuine next water event to completion.
The default source-only provider uses native sediment exchange, commit, a real
zero-wind scheduler and finalize_wind_event. It qualifies handoff mechanics;
wind entrainment is qualified by the separate genuine coupled short run.
"""
import importlib
import importlib.util
import os
from pathlib import Path
import numpy as np
import pytest

from maple_syrup import floating_wind_handoff_cuda as wh
from maple_syrup import floating_wind_water_loss as loss
from maple_syrup import floating_event_lifecycle as lc
from maple_syrup import floating_boundary_checkpoint_cuda as codec

pytestmark=pytest.mark.cuda


def case(kind):
    target=os.environ.get('MAPLE_SYRUP_WIND_LOSS_FIXTURE')
    if not target:
        path=Path(__file__).with_name('native_fixture.py')
        spec=importlib.util.spec_from_file_location('wind_loss_native_fixture',path)
        fixture=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixture)
        result=fixture.make_case(kind)
    else:
        module,separator,name=target.partition(':')
        assert separator and module and name,'fixture must be module:callable'
        result=getattr(importlib.import_module(module),name)(kind)
    assert result['wind_context'].soil_water_policy==loss.REMOVE
    assert result['lineage'].head.root.column.backend=='cuda'
    assert result['lineage'].head.root.column.n_cells<=4096,'unit fixture must stay bounded and small'
    return result


def stage(c,**over):
    parent=c['lineage'].head
    kw=dict(context=c['wind_context'],occurrence_id='wind_loss_fixture_1',occurrence_sha256='a'*64,
        start_s=float(parent.t_s),limits=c['limits'],terrain_source=c['terrain_source'],soil_water_policy=loss.REMOVE,**c['quota'])
    kw.update(over)
    return wh.stage_wind_handoff(c['lineage'],parent,c['finalized'].finalization,c['finalized'].candidate.state,**kw)


def snapshot(c):
    from maple.core.backend import to_host
    head=c['lineage'].head
    return (np.asarray(to_host(head.root.water_state.water_m)).tobytes(),
        np.asarray(to_host(head.root.history.wetting_m)).tobytes(),
        np.asarray(to_host(head.root.history.cumulative_intake_m)).tobytes(),dict(head.ledger),head)


def test_native_raw_full_depth_stage_then_transactional_adopt_once():
    from maple.core.backend import to_host
    c=case('eroded_full');before=snapshot(c);parent=c['lineage'].head
    candidate=stage(c)
    assert snapshot(c)==before and not candidate.consumed
    record=candidate.receipt()
    assert record['schema']==wh.RECEIPT_SCHEMA_LOSS
    assert record['water']['wind_water_physics']!='none'
    assert record['water']['wind_erosion_loss']['loss_m3']>0.
    assert record['water']['zero_time_reconcile']['performed'] is False
    def blocked():raise RuntimeError('synthetic prepublication backpressure')
    with pytest.raises(RuntimeError):
        wh.adopt_wind_handoff(c['lineage'],parent,candidate,before_publish=blocked,
            terrain_source=c['terrain_source'],**c['quota'])
    assert snapshot(c)==before and not candidate.consumed
    accepted=wh.adopt_wind_handoff(c['lineage'],parent,candidate,terrain_source=c['terrain_source'],**c['quota'])
    assert candidate.consumed and c['lineage'].head is accepted
    assert accepted.ledger['wind_erosion_loss_m3']==before[3]['wind_erosion_loss_m3']+record['water']['wind_erosion_loss']['loss_m3']
    reference,receipt=loss.remove_numpy(parent.root.edges_host,parent.root.host_depth,accepted.root.host_depth,
        np.ascontiguousarray(to_host(parent.root.water_state.water_m)),parent.root.host_active.reshape(-1),
        cell_area_m2=parent.root.column.cell_area_m2)
    np.testing.assert_array_equal(to_host(accepted.root.water_state.water_m),reference)
    assert abs(receipt.loss_m3-record['water']['wind_erosion_loss']['loss_m3'])<=receipt.bound_m3+record['water']['wind_erosion_loss']['bound_m3']
    with pytest.raises(lc.LifecycleError):
        wh.adopt_wind_handoff(c['lineage'],parent,candidate,terrain_source=c['terrain_source'],**c['quota'])


def test_native_context_cannot_switch_policy_before_stage():
    c=case('eroded_shallow');before=snapshot(c)
    with pytest.raises(wh.WindHandoffError,match='policy'):
        stage(c,soil_water_policy='preserve')
    assert snapshot(c)==before


def test_native_exposure_leaves_no_water_in_exposed_slots():
    from maple.core.backend import to_host
    c=case('exposed');before=snapshot(c);parent=c['lineage'].head;candidate=stage(c)
    accepted=wh.adopt_wind_handoff(c['lineage'],parent,candidate,terrain_source=c['terrain_source'],**c['quota'])
    exposed=parent.root.host_active.reshape(-1)&(parent.root.host_depth>0.)&(accepted.root.host_depth==0.)
    assert np.any(exposed),'fixture must expose at least one previously covered cell'
    assert np.all(np.asarray(to_host(accepted.root.water_state.water_m))[:,exposed]==0.)
    assert candidate.receipt()['water']['wind_erosion_loss']['loss_m3']>0.
    assert before[0]==np.asarray(to_host(parent.root.water_state.water_m)).tobytes()


def test_native_checkpoint_restores_loss_and_next_water_never_replays_it(tmp_path):
    from maple.core.backend import to_host
    c=case('eroded_shallow');parent=c['lineage'].head;candidate=stage(c)
    accepted=wh.adopt_wind_handoff(c['lineage'],parent,candidate,terrain_source=c['terrain_source'],**c['quota'])
    if not accepted.eligible_for_interevent:
        c['advance_water'](c['lineage'],accepted)
    head=c['lineage'].head
    assert head.eligible_for_interevent
    saved=codec.save_accepted_boundary_checkpoint_cuda(tmp_path/'loss_checkpoint',c['lineage'],c['factory'],c['identity'],
        original_topology=c['original_topology'],wind_context=c['wind_context'],closure_history=c['closure_history'],
        terrain_source=c['terrain_source'],**c['quota'])
    restored=codec.load_accepted_boundary_checkpoint_cuda(saved['path'],c['factory'],c['identity'],saved['manifest_sha256'],
        original_topology=c['original_topology'],bed_context=c['bed_context'],terrain_source=c['terrain_source'],
        expected_device_id=c['device_id'],**c['quota'])
    assert restored.wind_context.record()==c['wind_context'].record()
    assert restored.head.ledger==head.ledger
    np.testing.assert_array_equal(to_host(restored.head.root.water_state.water_m),to_host(head.root.water_state.water_m))
    count=restored.head.ledger['wind_erosion_loss_m3']
    c['advance_water'](restored.lineage,restored.head)
    assert restored.lineage.head.eligible_for_interevent
    assert restored.lineage.head.ledger['wind_erosion_loss_m3']==count
    with pytest.raises(wh.WindHandoffError,match='policy'):
        wh.restore_wind_context_cuda(restored.lineage.head,c['bed_context'],restored.wind_context.record(),
            soil_water_policy='preserve',terrain_source=c['terrain_source'],**c['quota'])
