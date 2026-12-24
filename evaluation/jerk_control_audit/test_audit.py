import numpy as np
from types import SimpleNamespace
import torch
import pytest
from .metrics import signals,summarize,recover_controls
from .run import aggregate
from .capture import capture


def test_trapezoid_stencil_and_rotating_frame():
    t=np.arange(41)*.1;yaw=.08*t;states=np.stack((20+.2*t,np.sin(t),np.full_like(t,.08)),-1)
    c,s=np.cos(yaw),np.sin(yaw);v=np.stack((states[:,0]*c-states[:,1]*s,states[:,0]*s+states[:,1]*c),-1)
    p=np.vstack((np.zeros((1,2)),np.cumsum(.05*(v[1:]+v[:-1]),axis=0)))
    pose=np.column_stack((p,yaw));u=np.tile([.2,.02],(40,1));a=signals(pose,states,u,u[0]);
    assert np.max(np.abs(a['position_velocity_jerk_error']))<1e-9
    assert np.max(np.abs(a['integration_error']))<1e-12
    assert np.max(np.abs(a['command_rate']))==0
    assert len(a['position_jerk'])==38


def test_alternating_position_error():
    t=np.arange(41)*.1;p=np.column_stack((20*t+.005*(-1.)**np.arange(41),np.zeros(41),np.zeros(41)))
    s=summarize(signals(p));assert s['position_jerk_lon_rms']==pytest.approx(40.)


def test_recover_observed_prefix_no_padding():
    seq=np.arange(80,dtype=float).reshape(40,2);frames=[];egos=[];h=[]
    for k in range(4,21):
        for e in range(3):frames.append(k);egos.append(e);h.append(seq[k-4:k]+e)
    result,n=recover_controls(frames,egos,h,8,3)
    assert n==12;np.testing.assert_allclose(result[1],seq[8:20]+1)
    h[-1]=h[-1].copy();h[-1][0,0]+=1
    with pytest.raises(ValueError,match='Conflicting'):recover_controls(frames,egos,h,8,3)


def test_pool_weighted_nodes():
    a=aggregate([dict(method='m',stage='s',sample_index=i,signal_lon_rms=v,signal_lon_nodes=n) for i,(v,n) in enumerate([(3,2),(5,6)])],('method','stage'))[0]
    assert a['signal_lon_rms']==pytest.approx(np.sqrt(21));assert a['signal_lon_rms_total_nodes']==8


def test_scoped_capture_keeps_actual_choice_and_restores_weight():
    class Model:
        def __init__(self):
            self.anchor_manager=SimpleNamespace(last_latency_ms=1);self.loss_config={'candidate_scoring':{'efficiency':{'fuel_weight':1.,'progress_weight':1.}}}
        def _all_predictions(self,u,f,ctx):
            n,m,h,_=u.shape;return {'poses':torch.zeros(n,m,h+1,3),'states':torch.zeros(n,m,h+1,5)}
        def generate_candidates(self,features,*,context):
            u=torch.zeros(3,2,40,2);u[:,1,:,0]=1.;features={'coarse_controls':u.clone(),'mode_valid_mask':torch.ones(3,2,dtype=torch.bool)};return features,u,self._all_predictions(u,features,context)
        def _select_candidate_mode(self,*a,**kw):
            m=int(self.loss_config['candidate_scoring']['efficiency']['fuel_weight']>0)
            return dict(selected_mode=torch.tensor([m]),**{k:torch.zeros(1,2) for k in ('candidate_safe_mask','candidate_violation_count','candidate_violation_severity','candidate_scores','candidate_fuel_total','candidate_progress_m')})
    class Runtime:
        def __init__(self):self.model=Model();self._control_delegate=SimpleNamespace(reset=lambda:None)
        def infer(self,features,**kwargs):
            ctx={k:torch.tensor(v) for k,v in features.items()};f,u,p=self.model.generate_candidates(features,context=ctx)
            chosen=torch.cat([self.model._select_candidate_mode()['selected_mode'] for _ in range(3)])
            nominal=u[torch.arange(3),chosen];return {'trajectory_mode_idx':chosen.numpy(),'control_nominal':nominal.numpy(),'control':nominal.numpy(),'pose':p['poses'][:,0].numpy(),'states':p['states'][:,0].numpy()}
    r=Runtime();f={'koopman_control_hist_si':np.zeros((3,4,2),np.float32),'koopman_pose0_si':np.zeros((3,3),np.float32)}
    data,*_=capture(r,f,np.zeros((3,3)),np.ones((3,2)),0.,0)
    assert data['selected_mode'].tolist()==[1,1,1];assert data['fuel_zero_mode'].tolist()==[0,0,0]
    assert r.model.loss_config['candidate_scoring']['efficiency']['fuel_weight']==1.
    assert not hasattr(r.model.generate_candidates,'mock_calls')


def test_stage_record_pipeline():
    from .run import analyze_sample
    n,m=3,2;t=np.arange(41)*.1
    pose=np.column_stack((24*t,np.zeros_like(t),np.zeros_like(t)))
    states=np.column_stack((np.full_like(t,24.),np.zeros((41,4))))
    p=np.tile(pose,(n,m,1,1));x=np.tile(states,(n,m,1,1));u=np.zeros((n,m,40,2));
    data=dict(valid=np.ones((n,m),bool),selected_mode=np.ones(n,int),fuel_zero_mode=np.zeros(n,int),origin=np.zeros((n,3)),previous_u=np.zeros((n,2)))
    for name in ('anchor','diffusion'):data.update({name+'_pose':p.copy(),name+'_states':x.copy(),name+'_u':u.copy()})
    for name in ('hold','zero','final'):data.update({name+'_pose':p[:,0].copy(),name+'_states':x[:,0].copy(),name+'_u':u[:,0].copy()})
    for key in ('candidate_safe_mask','candidate_violation_count','candidate_violation_severity','candidate_scores','candidate_fuel_total','candidate_progress_m'):data[key]=np.ones((n,m))
    expert=np.zeros((n,41,9));expert[:,:,:3]=p[:,0];expert[:,:,4]=24.
    class Model:
        def _all_predictions(self,u,f,ctx):
            return {'poses':torch.tensor(p[:,:1,:u.shape[2]+1]),'states':torch.tensor(x[:,:1,:u.shape[2]+1])}
    identity=dict(sample_index=0,physical_case='L4',scenario='straight')
    r,t,q=analyze_sample(identity,'trace',0,data,{'jtp_status':'ok'},expert,np.zeros((3,12,2)),12,Model(),{}, {'koopman_pose0_si':torch.zeros((3,3))})
    assert len(q)==3 and all(v['expert_control_prefix_steps']==12 for v in q)
    assert len([v for v in r if v['stage']=='anchor_all'])==6
    assert max(abs(v['position_jerk_lon_rms']) for v in r)<1e-8
    assert {v['horizon_steps'] for v in r if v['stage']=='expert_control_replay'}=={12}
    assert len(t)>0 and 'expert_replay_pose' in data
