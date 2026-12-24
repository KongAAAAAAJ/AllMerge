"""Scoped observation of the real runtime, not a parallel planner."""
from copy import deepcopy
from unittest.mock import patch
import numpy as np


def arr(x):
    return x.detach().cpu().numpy().copy() if hasattr(x,'detach') else np.asarray(x).copy()


def capture(runtime, features, origins, dimensions, time_s, seed):
    """Keep original candidate generation/selection/JTP path. A local fuel=0
    re-score holds communicated obstacles fixed and never changes actual choice.
    """
    import torch
    delegate=runtime._control_delegate
    model=runtime.model
    delegate.reset();delegate.deterministic_seed=int(seed)
    for name in vars(model.anchor_manager):
        if name.startswith('last_'): setattr(model.anchor_manager,name,None)
    generated=[];scores=[];alternatives=[]
    generate=model.generate_candidates;select=model._select_candidate_mode
    def observe_generation(*args,**kwargs):
        f,u,p=generate(*args,**kwargs)
        generated.append((f,u,p,kwargs['context']))
        return f,u,p
    def observe_selection(*args,**kwargs):
        actual=select(*args,**kwargs)
        scores.append({k:arr(v) for k,v in actual.items()})
        cfg=model.loss_config['candidate_scoring']
        efficiency=deepcopy(cfg['efficiency']);efficiency['fuel_weight']=0.
        with patch.dict(cfg,{'efficiency':efficiency}):
            counter=select(*args,**kwargs)
        alternatives.append(int(counter['selected_mode'][0]))
        return actual
    with torch.no_grad(),patch.object(model,'generate_candidates',side_effect=observe_generation),patch.object(model,'_select_candidate_mode',side_effect=observe_selection):
        out=runtime.infer(features,jtp_inputs={'ready':True},a1_road_geometry=features,
            platoon_inputs=dict(time_s=time_s,vehicle_ids=list(range(len(origins))),dimensions=dimensions[:len(origins)],pose0=origins,current_controls=features['koopman_control_hist_si'][:,-1]))
    if len(generated)!=1 or len(scores)!=len(origins):
        raise RuntimeError('Unexpected runtime path; expected one candidate batch and one selection per truck')
    f,u,p,ctx=generated[0]; n=len(origins)
    chosen=arr(out['trajectory_mode_idx']).astype(int)
    if not np.array_equal(chosen,[int(s['selected_mode'][0]) for s in scores]):
        raise RuntimeError('Captured selection does not match final runtime mode')
    if not np.allclose(arr(u)[np.arange(n),chosen],out['control_nominal'],atol=1e-6,rtol=0):
        raise RuntimeError('Captured nominal controls do not match runtime')
    with torch.no_grad():
        anchor=model._all_predictions(f['coarse_controls'],f,ctx)
        # This is deliberately AFTER actual planning, outside its timing and selection.
        hold=ctx['koopman_control_hist_si'][:,-1,None,None,:].expand(n,1,40,2).clone()
        zero=torch.zeros_like(hold)
        hold_pred=model._all_predictions(hold,f,ctx);zero_pred=model._all_predictions(zero,f,ctx)
    data=dict(anchor_u=arr(f['coarse_controls']),anchor_pose=arr(anchor['poses']),anchor_states=arr(anchor['states']),
        diffusion_u=arr(u),diffusion_pose=arr(p['poses']),diffusion_states=arr(p['states']),valid=arr(f['mode_valid_mask']).astype(bool),
        selected_mode=chosen,fuel_zero_mode=np.asarray(alternatives),final_u=arr(out['control']),final_pose=arr(out['pose']),final_states=arr(out['states']),
        hold_u=arr(hold[:,0]),hold_pose=arr(hold_pred['poses'][:,0]),hold_states=arr(hold_pred['states'][:,0]),
        zero_u=arr(zero[:,0]),zero_pose=arr(zero_pred['poses'][:,0]),zero_states=arr(zero_pred['states'][:,0]),
        previous_u=arr(ctx['koopman_control_hist_si'][:,-1]),
        origin=arr(ctx['koopman_pose0_si']))
    for key in ('candidate_safe_mask','candidate_violation_count','candidate_violation_severity','candidate_scores','candidate_fuel_total','candidate_progress_m'):
        data[key]=np.concatenate([s[key] for s in scores],axis=0)
    # No future expert labels have been passed to this function.
    return data,out,f,ctx
