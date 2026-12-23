"""Small, source-only native CUDA engineering fixture; no saved run payload.

A native bed-demand pickup/deposit prescribes a conserved test displacement.
The resulting bed then traverses a genuine zero-wind scheduler record and the
actual finalize_wind_event.  This qualifies the handoff/lifecycle/codec, not the
wind entrainment response; real coupled wind is qualified separately.
"""
from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _builders():
    path = Path(__file__).resolve().parents[1] / "phase2_floating_pond" / "fpond_builders.py"
    spec = importlib.util.spec_from_file_location("wind_loss_fpond_builders", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scheduler_config(ctx, backend):
    """Native scalar specifications only; no duplicated physical algorithm."""
    from maple.aeolian.scheduler.state import SchedulerPhysicsConfig
    from maple.aeolian.trajectories.quantile_bins import build_hop_quantile_bins
    from maple.core.parameters.aeolian_process_mode import AeolianProcessModeSpec
    from maple.core.parameters.aerodynamic_detachment import AerodynamicDetachmentSpec
    from maple.core.parameters.fluid_threshold import FluidThresholdSpec
    from maple.core.parameters.impact_rebound_splash import ImpactReboundSplashSpec
    from maple.core.parameters.particle_transport import HopDistanceClassSpec, ParticleTransportSpec
    from maple.core.parameters.process_scheduler import ProcessSchedulerSpec
    from maple.core.parameters.wind_grain_feedback import WindGrainFeedbackSpec
    from maple.core.parameters.water_coupling import WaterCouplingSpec

    transport = ParticleTransportSpec(quantile_bins=2, max_active_cohorts=4,
        hop_distance_by_class={g.class_id: HopDistanceClassSpec(.3, 2., 3.) for g in ctx.grain_classes.classes})
    return SchedulerPhysicsConfig(geometry=ctx.geometry, grain_classes=ctx.grain_classes,
        fluid_threshold_spec=FluidThresholdSpec(), aerodynamic_detachment_spec=AerodynamicDetachmentSpec(),
        particle_transport=transport, hop_bins=build_hop_quantile_bins(transport, ctx.grain_classes),
        aeolian_process_mode=AeolianProcessModeSpec(mode="detachment_transport_deposition"),
        impact_rebound_splash_spec=ImpactReboundSplashSpec(), feedback_spec=WindGrainFeedbackSpec(),
        avalanching_spec=ctx.avalanching_spec, process_scheduler_spec=ProcessSchedulerSpec(),
        topographic_commit_spec=ctx.topographic_commit_spec, mass_resolution_kg=ctx.mass_resolution_kg,
        outer_timestep_s=1., execution_backend=backend,
        initial_available_fraction=ctx.initial_available_fraction,
        water_coupling_spec=WaterCouplingSpec(enabled=False, depth_update_rule="constant_depth"))


def finalize_engineering_child(child, ctx, *, xp, backend):
    """Native commit + actual scheduler + finalizer; never forge a completion."""
    from maple.aeolian.scheduler.finalization import finalize_wind_event
    from maple.aeolian.scheduler.record import advance_wind_record
    from maple.aeolian.scheduler.state import initial_scheduler_state
    from maple.core.backend import to_device_tree
    from maple.core.parameters.wind_forcing import resolve_wind_forcing_record
    from maple.core.types.cohort import zeros_mobile_cohort_state
    from maple.core.types.threshold_modifiers import neutral_threshold_modifier_state
    from maple.surface.topographic_commit.commit import force_commit_before_checkpoint

    committed = force_commit_before_checkpoint(child.ledger, child.committed_topography,
        child.voxel_column, child.active_layer, ctx.geometry, ctx.mass_resolution_kg, 0.)
    child = replace(child, voxel_column=committed.new_voxel_column, active_layer=committed.new_active_layer,
        ledger=committed.new_ledger, committed_topography=committed.new_committed_state)
    ny, nx = child.water.depth_m.shape
    cohorts = zeros_mobile_cohort_state(4)
    threshold = neutral_threshold_modifier_state(ny, nx)
    if backend == "cupy":
        cohorts, threshold = to_device_tree((cohorts, threshold), xp)
    initial = initial_scheduler_state(child.voxel_column, child.active_layer, cohorts, child.ledger,
        child.committed_topography, threshold, time_s=0., sediment_availability=child.sediment_availability,
        water=child.water)
    config = scheduler_config(ctx, backend)
    record = resolve_wind_forcing_record({"blocks": [{"duration_s": 1., "shear_velocity_m_s": 0., "direction_deg": 0.}]})
    advanced = advance_wind_record(initial, record, config, collect_block_results=False)
    final = finalize_wind_event(advanced.state, config, record, record_origin_s=0.)
    assert final.completed and final.water_handoff_ready, (final.status, final.reasons)
    physical = final.state.physical
    child = replace(child, voxel_column=physical.voxel_column, active_layer=physical.active_layer,
        ledger=physical.ledger, committed_topography=physical.committed_topography,
        sediment_availability=physical.sediment_availability, water=physical.water)
    return SimpleNamespace(finalization=final, candidate=SimpleNamespace(state=child, end_s=final.time_s))


def make_case(kind):
    """NEW independent genuine native owners; tiny 3x4 dense bed, 3 soil layers."""
    if kind not in ("eroded_full", "eroded_shallow", "exposed"):
        raise ValueError(kind)
    import pytest
    from maple.core import backend as mb
    if not mb.gpu_execution_available():
        pytest.skip("actual CUDA backend unavailable; no native device qualification")
    cp = mb.cupy_module()
    from maple_syrup import floating_event_lifecycle as lc
    from maple_syrup import floating_wind_handoff_cuda as wh
    from maple_syrup import native_floating_soil as nfs
    from maple_syrup.experimental_storm import ExperimentalControl
    from maple_syrup.pond_event import PondCompletionPolicy, PondEvent, PondEventControl
    from maple_syrup.rainfall import constant_rainfall
    from maple_syrup.sediment_physics import plot1_sediment_parameters

    fb = _builders()
    ph = fb.ph
    base = .25 if kind == "eroded_full" else (.00048828125 if kind == "exposed" else .125)
    drop = .0001220703125 if kind == "exposed" else .004
    # Strictly downhill east outlets remain downhill after the INTERNAL move.
    bed, ctx = ph.make_bed(ph.plane(base=base, drop=drop), xp=cp, n_voxels=32)
    topo = ph.make_topology(bed, ph.east_outlets(3, 4), drop=.02)
    overrides = {"theta_33_override": np.full((3, 12), .25),
        "theta_saturation_override": np.full((3, 12), .42),
        "saturated_conductivity_override_m_s": np.full((1, 12), 2e-6)}
    cfg = fb.config(backend="cuda", bottom="closed", property_mode="supplied_final", overrides=overrides,
        matrix_conductivity_mode="texture_ks", matrix_conductivity_m_s=None, latent_saturated_conductivity_m_s=2e-6)
    quota = dict(available_bytes_fn=lambda: int(cp.cuda.runtime.memGetInfo()[0]), reserve_bytes=0,
        memory_budget_bytes=256 << 20, host_available_bytes_fn=lambda: 512 << 20,
        host_reserve_bytes=0, host_memory_budget_bytes=256 << 20)
    owner = nfs.initialize_native_floating_soil(fb.native_bed(bed, ctx), cfg,
        initial_relative_saturation=.25, **quota)
    control = PondEventControl(backend="cuda", time=ExperimentalControl(max_dt_s=1.,
        min_dt_s=1. / 1024., max_retries=12, max_steps=2000))
    policy = PondCompletionPolicy(hold_s=1., deposit_mobile_at_flow_end=True)
    sediment = plot1_sediment_parameters(xp=cp)
    schedule = constant_rainfall(0., 1., 0.)

    def factory(vertical, carried_topology=None):
        return PondEvent(ctx, None, sediment, schedule, topo if carried_topology is None else carried_topology,
            control=control, policy=policy, floating_vertical=vertical)

    limits = wh.WindHandoffLimits(max_cells=4096, max_voxels=64, max_classes=6, max_batch_cells=4096,
        max_scan_bytes=256 << 20, max_candidate_bytes=256 << 20, max_receipt_bytes=200000, max_cohorts=4)
    lineage, boundary, context = wh.start_wind_boundary(owner, bed, factory, bed_context=ctx,
        limits=limits, soil_water_policy="remove_net_erosion", **quota)
    requested = 1e-4 if kind != "exposed" else 2. * float(boundary.root.host_depth.reshape(3, 4)[1, 1])
    child = ph.move_mass(bed, ctx, (1, 1), (1, 2), requested, xp=cp)
    finalized = finalize_engineering_child(child, ctx, xp=cp, backend="cupy")

    def advance_water(lin, head):
        occurrence, state = lc.begin_occurrence(lin, head, factory, **quota)
        event = occurrence.event
        for _ in range(4):
            evolved = event.evolve(state, float(state.t_s) + 20., stop_when_quiet=True)
            state = evolved.state
            if evolved.quiet_ready:
                handoff = event.settle_retaining_water(state)
                state = handoff.state
                if handoff.complete:
                    cap = event.completion_capability(handoff, state)
                    return lc.close_occurrence(lin, occurrence, cap, state, **quota)
        raise AssertionError("real native next-water occurrence failed to complete within the engineering bound")

    return dict(lineage=lineage, wind_context=context, finalized=finalized, limits=limits, quota=quota,
        factory=factory, identity={"fixture": "wind_net_erosion_native_cuda", "kind": kind},
        original_topology=topo, closure_history=[], terrain_source=None, bed_context=ctx,
        device_id=int(cp.cuda.runtime.getDevice()), advance_water=advance_water)
