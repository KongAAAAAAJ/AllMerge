"""Observed world-frame tracks. Missing observations remain masked, not invented."""
import numpy as np
from .geometry import wrap


# x,y,yaw,vx,vy,ax,ay,length,width (world-frame velocities/accelerations)
TRACK_FIELDS = ('x_global','y_global','yaw_global','vel_x','vel_y','acc_x','acc_y','length','width')
EGO_CLASSES = ('Vehicle-EgoVehicle-Cab','Vehicle-EgoVehicle-Trailer')


def valid_box(obj):
    return (obj['Tracking_ID'] >= 0 and all(k in obj for k in TRACK_FIELDS)
            and np.isfinite([obj[k] for k in TRACK_FIELDS]).all()
            and obj['length']>0 and obj['width']>0)


def build_tracks(scene):
    keys = sorted({o['id'] for f in scene.boxes for o in f.objects if valid_box(o)})
    indices = {k:i for i,k in enumerate(keys)}
    shape=(len(scene.boxes),len(keys))
    states=np.full((*shape,9),np.nan,np.float64)
    valid=np.zeros(shape,bool); classes=np.full(shape,'',dtype='U64'); parents=np.full(shape,'',dtype='U64')
    hard=np.full(shape,'',dtype='U16'); interp=np.zeros(shape,bool)
    bodies=np.full((len(scene.boxes),2),-1,np.int64)
    transforms=[]; invalid=0
    for t,f in enumerate(scene.boxes):
        accepted=[o for o in f.objects if valid_box(o)]
        invalid += len(f.objects)-len(accepted)
        if not accepted: raise ValueError(f'{scene.name}: no valid boxes at {f.sync}')
        mat=np.asarray(accepted[0]['velodyne2global'],float)
        if mat.shape!=(4,4) or not np.isfinite(mat).all(): raise ValueError('invalid annotation transform')
        transforms.append(mat)
        for o in accepted:
            j=indices[o['id']]
            if valid[t,j]: raise ValueError(f'duplicate object {o["id"]} at {f.sync}')
            if not np.allclose(mat,o['velodyne2global'],atol=1e-6): raise ValueError('inconsistent annotation transform')
            states[t,j]=[o[k] for k in TRACK_FIELDS]; valid[t,j]=True
            classes[t,j]=o['class-id']; parents[t,j]=str(o['Parent_id']); hard[t,j]=str(o['hardLabel_3d']); interp[t,j]=str(o['interpolated']).lower()=='true'
            if o['class-id'] in EGO_CLASSES:
                k=EGO_CLASSES.index(o['class-id'])
                if bodies[t,k]>=0: raise ValueError('duplicate ego body')
                bodies[t,k]=j
        if np.all(bodies[t]>=0):
            cab,trailer=bodies[t]
            if parents[t,trailer]!=keys[cab].split(':')[-1]:
                bodies[t,1]=-1
    # The pose quaternion is localization-frame orientation, not chassis roll truth.
    # Backward finite differences are causal. Use full pose timeline before selecting sync frames.
    times=scene.times; yaw=np.unwrap(scene.rpy[:,2]); p=scene.xyz[:,:2]
    velocity=np.full_like(p,np.nan); acceleration=np.full_like(p,np.nan); rates=np.full_like(scene.rpy,np.nan)
    dt=np.diff(times)
    velocity[1:]=np.diff(p,axis=0)/dt[:,None]
    acceleration[2:]=np.diff(velocity[1:],axis=0)/dt[1:,None]
    rates[1:]=np.diff(np.unwrap(scene.rpy,axis=0),axis=0)/dt[:,None]
    motion=np.column_stack((velocity,acceleration,rates[:,2],scene.rpy[:,0],rates[:,0],scene.rpy[:,1],rates[:,1]))
    # Do not treat derivative estimates across dropped pose intervals as 10 Hz values.
    bad=np.flatnonzero(abs(dt-.1)>.015)+1
    for i in bad: motion[i:min(i+2,len(motion))]=np.nan
    # Cab annotation is the canonical planning reference. Keep localization
    # poses separately for provenance; they are not known to be Cab centers.
    cab_pose=np.full((len(bodies),3),np.nan)
    present=bodies[:,0]>=0
    cab_pose[present]=states[np.flatnonzero(present),bodies[present,0],:3]
    box_times=np.array([f.time for f in scene.boxes])
    cab_dt=np.diff(box_times); cab_motion=np.full((len(bodies),9),np.nan)
    good=(abs(cab_dt-.1)<=.015)&present[:-1]&present[1:]
    ii=np.flatnonzero(good)+1
    cab_motion[ii,:2]=(cab_pose[ii,:2]-cab_pose[ii-1,:2])/cab_dt[ii-1,None]
    cab_motion[ii,4]=wrap(cab_pose[ii,2]-cab_pose[ii-1,2])/cab_dt[ii-1]
    jj=np.flatnonzero(good[1:]&good[:-1])+2
    cab_motion[jj,2:4]=(cab_motion[jj,:2]-cab_motion[jj-1,:2])/cab_dt[jj-1,None]
    # Chassis roll/pitch at the Cab reference are not observed.
    return dict(cab_pose_world=cab_pose,cab_motion_world=cab_motion,track_ids=np.array(keys),track_states=states,track_valid=valid,track_classes=classes,
                track_parent_ids=parents,track_hard_labels=hard,track_interpolated=interp,
                ego_body_indices=bodies,annotation_transforms=np.stack(transforms),invalid_boxes=invalid,
                pose_world=np.column_stack((p,yaw)),pose_motion=motion)
