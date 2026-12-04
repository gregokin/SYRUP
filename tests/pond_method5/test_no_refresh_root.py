"""Independent no-refresh continuation control; compare carried flux against recomputation."""
import numpy as np
from m5_helpers import plane_topology, params_for
from maple_syrup.pond_hydraulics import build_pond_hydraulics, rebind_pond, uniform_rain_rate
from maple_syrup.pond_method5 import Method5HydraulicControl


def test_same_held_geometry_preserves_the_carried_state():
    topo=plane_topology()
    p=build_pond_hydraulics(topo,params_for(topo),backend='numpy',control=Method5HydraulicControl())
    st=p.initial_state(np.full(topo.shape,0.01),np.zeros(topo.shape))
    st=p.solver.step(uniform_rain_rate(p,0.),st,0.05).state
    recomputed=p.solver.rebase_state(st)
    assert not np.array_equal(recomputed.qx_m2_s,st.qx_m2_s), 'fixture must distinguish q carried from q recomputed'
    new,carried=rebind_pond(p,topo,st)
    assert carried is st, 'same held geometry is no refresh: carry original state exactly'
    assert np.array_equal(carried.qx_m2_s,st.qx_m2_s)
    new.solver.validate_state(carried)
