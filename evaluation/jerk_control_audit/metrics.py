"""SI-unit diagnostics; no smoothing or changes to formal V4 metrics."""
import numpy as np

DT = .1
H = 40


def rms(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x*x))) if x.size else None


def axes_project(v, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((v[..., 0]*c+v[..., 1]*s, -v[..., 0]*s+v[..., 1]*c), -1)


def state_velocity(states, yaw):
    vx, vy = states[..., 0], states[..., 1]
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((vx*c-vy*s, vx*s+vy*c), -1)


def signals(pose, states=None, controls=None, previous=None, dt=DT):
    """Pose includes t=0; V4 uses third forward difference at ending yaw.
    Match its stencil exactly for the independent velocity-derived check:
    trapezoid position integration implies Jpos=(Jvel[k]+Jvel[k+1])/2.
    Body acceleration rate is a distinct physical comfort proxy.
    """
    p = np.asarray(pose, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or len(p)<4 or not np.isfinite(p).all():
        raise ValueError('Expected finite pose [T+1,3], T>=3')
    j = axes_project(np.diff(p[:,:2], n=3, axis=0)/dt**3, p[3:,2])
    result = {'position_jerk': j}
    if states is not None:
        x = np.asarray(states,dtype=np.float64)
        if x.shape[0]!=len(p) or x.shape[1]<3 or not np.isfinite(x).all():
            raise ValueError('Expected aligned finite body states')
        v = state_velocity(x,p[:,2])
        jv = np.diff(v,n=2,axis=0)/dt**2
        aligned = axes_project(.5*(jv[1:]+jv[:-1]),p[3:,2])
        result['velocity_jerk_aligned'] = aligned
        result['position_velocity_jerk_error'] = j-aligned
        result['integration_error'] = np.diff(p[:,:2],axis=0)-.5*(v[1:]+v[:-1])*dt
        # Body-frame acceleration = derivative of body velocity + omega cross v.
        mid = .5*(x[1:,:3]+x[:-1,:3])
        acc = np.diff(x[:,:2],axis=0)/dt + np.stack((-mid[:,2]*mid[:,1],mid[:,2]*mid[:,0]),-1)
        result['body_acceleration'] = acc
        result['body_acceleration_rate'] = np.diff(acc,axis=0)/dt
    if controls is not None:
        u = np.asarray(controls,dtype=np.float64)
        if u.shape!=(len(p)-1,2) or not np.isfinite(u).all():
            raise ValueError('Expected aligned finite control commands')
        result['command_rate'] = np.diff(u,axis=0)/dt
        if previous is not None:
            result['initial_command_rate'] = (u[0]-np.asarray(previous,dtype=float))/dt
    return result


def summarize(signals_dict):
    out={}
    for name,x in signals_dict.items():
        if name=='initial_command_rate':
            out['initial_accel_rate_mps3']=float(x[0]);out['initial_steer_rate_radps']=float(x[1]);continue
        for i,axis in enumerate(('lon','lat')):
            v=x[:,i]
            out[f'{name}_{axis}_rms']=rms(v)
            out[f'{name}_{axis}_p95_abs']=float(np.percentile(np.abs(v),95))
            out[f'{name}_{axis}_max_abs']=float(np.max(np.abs(v)))
            out[f'{name}_{axis}_nodes']=len(v)
    return out


def recover_controls(frame_ids, ego_ids, histories, frame, n, horizon=H):
    """Future requested commands recovered ONLY from later observed windows.
    History at k covers commands k-4,...,k-1. No invented terminal values.
    Return complete prefix across every truck; reject inconsistent overlap.
    """
    values=np.full((n,horizon,2),np.nan,dtype=np.float64)
    for k,e,hist in zip(frame_ids,ego_ids,histories):
        k,e=int(k),int(e)
        if not frame<k<=frame+horizon+3: continue
        for j,u in enumerate(hist):
            offset=k-len(hist)+j-frame
            if 0<=offset<horizon:
                old=values[e,offset]
                if np.isfinite(old).all() and not np.allclose(old,u,rtol=0,atol=1e-6):
                    raise ValueError('Conflicting observed command history')
                values[e,offset]=u
    complete=np.isfinite(values).all(axis=(0,2))
    bad=np.flatnonzero(~complete)
    prefix=int(bad[0]) if len(bad) else horizon
    return values[:,:prefix],prefix
