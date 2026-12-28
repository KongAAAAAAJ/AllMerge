"""Front-to-rear selection using communicated, post-projection intentions."""
from __future__ import annotations

import time
import torch

from ..common.candidate_scoring import score_candidate_modes
from ..common.fuel import compute_fuel_objective
from ..projection.types import JTPResult
from ..common.stage_timing import stage


def local_to_world(poses, origins):
    c, s = origins[:, 2].cos()[:, None], origins[:, 2].sin()[:, None]
    x, y = poses[..., 0], poses[..., 1]
    return torch.stack((c*x-s*y+origins[:, None, 0],
                        s*x+c*y+origins[:, None, 1], poses[..., 2]+origins[:, None, 2]), -1)


def communicated_obstacles(world, dimensions, origins, index):
    """Convert every other batch member to this vehicle's fixed local frame."""
    keep = torch.arange(len(world), device=world.device) != index
    other = world[keep]
    origin = origins[index]
    dx, dy = other[..., 0]-origin[0], other[..., 1]-origin[1]
    yaw = other[..., 2]-origin[2]
    poses = torch.stack((origin[2].cos()*dx+origin[2].sin()*dy,
                         -origin[2].sin()*dx+origin[2].cos()*dy,
                         torch.atan2(yaw.sin(), yaw.cos())), -1)
    return dict(poses=poses[None], dimensions=dimensions[keep][None],
                valid=torch.ones((1, int(keep.sum())), dtype=torch.bool, device=world.device))


def historical_controls(history, current, elapsed, horizon, dt):
    if history is None:
        return current[:, None].expand(-1, horizon, -1).clone()
    steps = torch.arange(horizon, device=history.device, dtype=torch.float64)*dt
    indices = torch.floor((steps+elapsed)/dt+1e-9).long().clamp(max=history.shape[1]-1)
    return history[:, indices].clone()


def _row(values, index):
    return {k: v[index:index+1] if torch.is_tensor(v) else v for k, v in values.items()}


@stage('risk_ms')
def _risk(runtime, controls, prediction, features, context, obstacles):
    features = {**features, 'mode_valid_mask': torch.ones(
        controls.shape[:2], dtype=torch.bool, device=controls.device)}
    cfg = {**runtime.model.loss_config['candidate_scoring'],
           'efficiency': {'fuel_weight': 0., 'progress_weight': 1.}}
    score = score_candidate_modes(controls, prediction, features, context,
        dt=runtime.model.ctrl_cfg.dt, safety_config=runtime.model.loss_config['safety'],
        scoring_config=cfg, fuel_parameters=None, fuel_source='none',
        execution_kind=runtime.model.vehicle_model.kind, platoon_prediction=obstacles)
    return {name: score['candidate_'+name][0, 0].item() for name in
            ('safe_mask', 'violation_count', 'collision_margin_violation', 'ttc_violation',
             'road_violation', 'stability_violation', 'min_gap_m')}


@stage('jtp_latency_ms')
def _project(runtime, controls, context):
    return runtime.jtp_projector.project(controls, context)


@stage('jtp_latency_ms')
def _apply(runtime, prediction, projection, context, dt):
    runtime._apply_jtp_result(prediction, projection, context, dt_s=dt)


def plan_platoon(runtime, features, context, inputs, generator, *, capture=None):
    model, cfg = runtime.model, runtime.model.ctrl_cfg
    now, ids = float(inputs['time_s']), tuple(inputs['vehicle_ids'])
    if runtime._intent_ids != ids:
        runtime.reset()
    elapsed = 0. if runtime._intent_time is None else now-runtime._intent_time
    is_k2 = model.vehicle_model.kind == 'koopman_k2'
    current = (context['koopman_control_hist_si'][:, -1] if is_k2 else
               torch.as_tensor(inputs['current_controls'], device=runtime.device, dtype=features['ego_state'].dtype))
    reference = historical_controls(runtime._intent_controls, current, elapsed, cfg.horizon_steps, cfg.dt)
    reference_prediction = model._all_predictions(reference[:, None], features, context)
    origins = (context['koopman_pose0_si'] if is_k2 else
               torch.as_tensor(inputs['pose0'], device=runtime.device, dtype=reference.dtype))
    world = local_to_world(reference_prediction['poses'][:, 0], origins)
    dimensions = torch.as_tensor(inputs['dimensions'], device=world.device, dtype=world.dtype)
    features, candidates, predictions = model.generate_candidates(
        features, generator=generator, num_steps=runtime.inference_steps, context=context)
    selections, projections, diagnostics = [], [], []
    projection_ms = 0.
    if capture is not None:
        references = []
    for index in range(len(ids)):
        f, ctx, pred = _row(features, index), _row(context, index), _row(predictions, index)
        controls = candidates[index:index+1]
        obstacles = communicated_obstacles(world, dimensions, origins, index)
        if capture is not None:
            # Independent local tensor from before the in-place update of world.
            references.append(obstacles['poses'][0])
        selection = model._select_candidate_mode(controls, pred, f, ctx,
                                                  platoon_prediction=obstacles)
        selected = model.selected_prediction(f, controls, pred, selection)
        mode = int(selection['selected_mode'][0])
        chosen_prediction = {k: v[:, mode:mode+1] if torch.is_tensor(v) else v
                             for k, v in pred.items()}
        before = _risk(runtime, selected['control'][:, None], chosen_prediction, f, ctx, obstacles)
        row = dict(vehicle_id=ids[index], planning_time_s=now,
            references=[dict(vehicle_id=ids[j], source='current' if j<index else
                            'history' if runtime._intent_controls is not None else 'initial',
                            intent_time_s=now if j<index or runtime._intent_time is None else runtime._intent_time)
                        for j in range(len(ids)) if j != index],
            selected_mode=mode, pre_projection=before,
            fuel_before_l=float(selection['candidate_fuel_total'][0, mode]))
        if runtime.jtp_enabled:
            if runtime.device.type == 'cuda': torch.cuda.synchronize(runtime.device)
            start = time.perf_counter()
            projected = _project(runtime, selected['control'], ctx)
            if runtime.device.type == 'cuda': torch.cuda.synchronize(runtime.device)
            projection_ms += (time.perf_counter()-start)*1000
            projections.append(projected)
            _apply(runtime, selected, projected, ctx, cfg.dt)
            world[index] = projected.trajectories[0]
        else:
            world[index] = local_to_world(selected['pose'], origins[index:index+1])[0]
        final_prediction = dict(poses=selected['pose'][:, None], speeds=selected['speeds'][:, None],
            states=selected['states'][:, None] if is_k2 else None,
            ltr=selected['ltr'][:, None] if is_k2 else None)
        # The geometry evaluator also receives the physical body representation
        # through f when an articulated execution model is used.
        row['post_projection'] = _risk(runtime, selected['control'][:, None],
                                       final_prediction, f, ctx, obstacles)
        selections.append(selection); diagnostics.append(row)
    combined_selection = {k: torch.cat([r[k] for r in selections]) for k in selections[0]}
    if capture is not None:
        capture.update(combined_selection, reference_local=torch.stack(references),
                       anchor_controls=features['coarse_controls'], prepared=features)
    output = model.selected_prediction(features, candidates, predictions, combined_selection)
    nominal_control = output['control'].clone()
    nominal_dense = output['trajectory_dense'].clone()
    projected_batch = None
    if projections:
        statuses = [r.status for r in projections]
        per_vehicle = [r.diagnostics['per_vehicle'][0] for r in projections]
        projected_batch = JTPResult(
            *[torch.cat([getattr(r, key) for r in projections]) for key in
              ('controls','trajectories','states','ltr')],
            all(r.projector_constraints_satisfied for r in projections),
            statuses[0] if len(set(statuses))==1 else 'mixed_vehicle_statuses',
            max(r.iterations for r in projections),
            dict(per_vehicle=per_vehicle, status_by_vehicle=statuses,
                 final_metrics=dict(max_violation=max(d['final_metrics']['max_violation'] for d in per_vehicle))))
        _apply(runtime, output, projected_batch, context, cfg.dt)
    final_controls = output['control']
    final_prediction = model._all_predictions(final_controls[:, None], features, context)
    parameters = model._fuel_parameters() if model._fuel_source()=='vt_cpfm' else None
    fuel = compute_fuel_objective(final_prediction, context.get('koopman_payload_kg'),
                                  model._fuel_source(), params=parameters, dt=cfg.dt)[:, 0]
    for index, row in enumerate(diagnostics):
        row['fuel_after_l'] = float(fuel[index])
        row['final_platoon'] = _risk(runtime, final_controls[index:index+1, None],
            _row(final_prediction,index), _row(features,index), _row(context,index),
            communicated_obstacles(world, dimensions, origins, index))
    runtime._intent_controls = final_controls.detach().clone()
    runtime._intent_time, runtime._intent_ids = now, ids
    runtime.last_jtp_latency_ms = projection_ms
    return output, nominal_control, nominal_dense, projected_batch, diagnostics
