import numpy as np
from data_pipeline.truckdrive.control_reconstruction import nominal_rear, causal_velocity, invert, rollout


def test_nominal_rear_geometry():
    pose=np.array([[5.,2.,0.],[5.,2.,np.pi/2]])
    np.testing.assert_allclose(nominal_rear(pose,-4.),[[1.,2.],[5.,-2.]],atol=1e-12)


def test_causal_velocity_no_future_leakage():
    t=np.arange(30)*.1; xy=np.column_stack((2*t+.1*t*t,3*t))
    changed=xy.copy(); changed[20:]+=300
    v=causal_velocity(t,xy,5); v2=causal_velocity(t,changed,5)
    np.testing.assert_allclose(v[:20],v2[:20],equal_nan=True)
    np.testing.assert_allclose(v[2:,0],2+.2*t[2:],atol=1e-10)
    assert np.isnan(v[:2]).all()


def test_inverse_and_midpoint_rollout():
    t=np.arange(41)*.1; L=6.35
    u=np.column_stack((.2*np.ones(40),.03*np.ones(40)))
    p,v=rollout(u,15.,.1,L)
    recovered,valid=invert(np.column_stack((v,p[:,2])),t,L,1.)
    assert valid.all()
    np.testing.assert_allclose(recovered,u,atol=1e-12)
    np.testing.assert_allclose(rollout(recovered,15.,.1,L)[0],p,atol=1e-10)
