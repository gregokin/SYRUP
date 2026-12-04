"""Independent genuine PondEvent test: four outgoing donor faces, sediment, layered soil, actual GPU. Diagnostic fixture, not MASY checkpoint."""
import sys,os,json,dataclasses,hashlib,numpy as np
from pathlib import Path
sys.path[:0]=['tests/phase2_floating_pond_schemes_cuda','tests/phase2_floating_pond_schemes','tests/phase2_floating_pond','tests/pond_event']
from gbuild import cupy,host
from fpond_builders import config,native_bed,ph
from maple.core.backend import to_device,to_device_tree
from maple_syrup import floating_pond as fp,native_floating_soil as nfs,floating_soil_layers_cuda as fcu
from maple_syrup.experimental_hydrology import HydraulicControl,HydraulicStepRejected
from maple_syrup.experimental_storm import ExperimentalControl
from maple_syrup.pond_event import PondEvent,PondEventControl
from maple_syrup.rainfall import constant_rainfall
from maple_syrup.sediment_physics import plot1_sediment_parameters
backend=os.environ.get('ROOT_DONOR_BACKEND','cuda');cp=cupy() if backend=='cuda' else np;r,c=1,1;dt=.05
outpath=Path(os.environ['ROOT_DONOR_OUTPUT'])
rows=[]
for limiter in ['off','donor']:
 z=ph.plane(ny=3,nx=4,base=.12,drop=.004)
 depth=np.full(z.shape,.05);depth[r,c]=1e-9
 mobile=np.zeros((*z.shape,6));mobile[r,c,2]=.1
 bed,ctx=ph.make_bed(z,depth=depth,mobile=mobile)
 topo=ph.make_topology(bed,[],allow_closed=True)
 if backend=='cuda':
  bed=to_device_tree(bed,cp);ctx=dataclasses.replace(ctx,initial_available_fraction=to_device(ctx.initial_available_fraction,cp))
 owner=nfs.initialize_native_floating_soil(native_bed(bed,ctx),config(backend=backend,bottom='closed'),initial_relative_saturation=float(np.nextafter(1.,0.)),**({} if backend=='cuda' else {'available_bytes_fn':lambda:16*1024**3}))
 vert=fp.FloatingPondVertical(owner,available_bytes_fn=fcu.device_reader(cp) if backend=='cuda' else lambda:16*1024**3)
 ev=PondEvent(ctx,None,plot1_sediment_parameters(xp=cp),constant_rainfall(0.,2.,0.),topo,control=PondEventControl(backend=backend,hydraulic=HydraulicControl(friction_treatment='implicit_quadratic',limiter=limiter),time=ExperimentalControl(max_dt_s=dt,min_dt_s=1/1024,max_retries=12)),splash=None,floating_vertical=vert)
 st=ev.initial_state(bed,vert.initial_soil_water());qx=cp.zeros_like(st.hydraulic.qx_m2_s);qy=cp.zeros_like(st.hydraulic.qy_m2_s)
 qx[:,1:-1]=.02;qy[1:-1,:]=.02
 qx[r,c]=-.02;qx[r,c+1]=.02;qy[r,c]=-.02;qy[r+1,c]=.02
 st=dataclasses.replace(st,hydraulic=dataclasses.replace(st.hydraulic,qx_m2_s=qx,qy_m2_s=qy))
 payload=vert.current_payload(st.hydraulic.soil_water_m)
 original=[host(a).copy() for a in [st.hydraulic.depth_m,st.hydraulic.soil_water_m,qx,qy,payload.state.water_m,payload.history.wetting_m,payload.history.cumulative_intake_m,st.bed.active_layer.mass_kg,st.bed.voxel_column.mass_kg,st.bed.water.mobile_mass_by_cell_class_kg]]
 try:
  step=ev.step(st,0.,dt)
 except HydraulicStepRejected as e:
  if limiter!='off':raise
  rows.append({'limiter':limiter,'rejected':str(e)})
 else:
  if limiter!='donor':raise AssertionError('Off should reject.')
  nxt=step.state
  audit=ev.audit(nxt)
  assert audit['water']['closes'] and audit['sediment']['closes'],audit
  xx,yy=host(nxt.hydraulic.qx_m2_s),host(nxt.hydraulic.qy_m2_s)
  assert xx[r,c]<0 and xx[r,c+1]>0 and yy[r,c]<0 and yy[r+1,c]>0,('Need four actual outgoing faces',xx,yy)
  np.testing.assert_allclose(host(nxt.water.net_x),dt*topo.dx_m*xx,rtol=0,atol=0)
  np.testing.assert_allclose(host(nxt.water.net_y),dt*topo.dx_m*yy,rtol=0,atol=0)
  assert host(nxt.hydraulic.depth_m).min()>=0
  follow=ev.evolve(nxt,.25)
  assert follow.reached_target and follow.state.t_s==.25
  audit2=ev.audit(follow.state);assert audit2['water']['closes'] and audit2['sediment']['closes']
  rows.append({'limiter':limiter,'minimum_depth_m':float(host(nxt.hydraulic.depth_m).min()),'metrics':step.record.metrics,'audits_after_cap':audit,'audits_after_continuation':audit2,'continuation_target_s':.25,'four_outgoing_faces':True})
 current=[host(a) for a in [st.hydraulic.depth_m,st.hydraulic.soil_water_m,qx,qy,payload.state.water_m,payload.history.wetting_m,payload.history.cumulative_intake_m,st.bed.active_layer.mass_kg,st.bed.voxel_column.mass_kg,st.bed.water.mobile_mass_by_cell_class_kg]]
 assert all(np.array_equal(a,b) for a,b in zip(original,current)), 'Accepted parent changed'
 rows[-1]['parent_arrays_unchanged']=True
 rows[-1]['initial_arrays_sha256']=[hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest() for a in original]
assert rows[0]['initial_arrays_sha256']==rows[1]['initial_arrays_sha256']
outpath.write_text(json.dumps(rows,indent=2,default=lambda o:o.item() if hasattr(o,'item') else str(o))+'\n')
print('PASS actual PondEvent active four-face donor + sediment + layered native GPU continuation')
