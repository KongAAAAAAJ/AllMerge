"""Reference-point and 2D polyline utilities; use float64 until feature export."""
import numpy as np


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def local_vector(v, yaw):
    c,s = np.cos(yaw),np.sin(yaw)
    return np.asarray(v) @ np.array([[c,-s],[s,c]])


def local_point(p, pose):
    return local_vector(np.asarray(p)-pose[:2], pose[2])


def local_poses(p, origin):
    p = np.asarray(p)
    return np.concatenate((local_point(p[...,:2],origin),wrap(p[...,2:3]-origin[2])),axis=-1)


def global_points(points, mat):
    p = np.asarray(points, dtype=np.float64)
    return (p @ mat[:3,:3].T + mat[:3,3])[:,:2]


def arc(points):
    return np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]


def clean_line(p):
    p = np.asarray(p,dtype=float)
    p = p[np.r_[True,np.linalg.norm(np.diff(p,axis=0),axis=1)>1e-6]]
    if len(p)<2 or not np.isfinite(p).all():
        raise ValueError('invalid polyline')
    return p


def interpolate(p, s):
    a = arc(p)
    return np.stack([np.interp(s,a,p[:,j]) for j in range(2)],axis=-1)


def project(points, queries):
    """Closest point, arc length, signed lateral offset and tangent per query."""
    q = np.atleast_2d(queries)
    d = np.diff(points,axis=0)
    lengths = np.linalg.norm(d,axis=1)
    u = np.clip(np.sum((q[:,None,:]-points[None,:-1,:])*d,axis=-1)/lengths**2,0,1)
    proj = points[None,:-1,:] + u[...,None]*d
    idx = np.argmin(np.sum((q[:,None,:]-proj)**2,axis=-1),axis=1)
    r = np.arange(len(q)); nearest = proj[r,idx]; unit = d[idx]/lengths[idx,None]
    delta=q-nearest
    return nearest,arc(points)[idx]+u[r,idx]*lengths[idx],unit[:,0]*delta[:,1]-unit[:,1]*delta[:,0],np.arctan2(unit[:,1],unit[:,0])
