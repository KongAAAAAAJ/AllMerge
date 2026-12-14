# Apollo EM Planner (minimal adapted port)

This package adapts the core Apollo Release 3.0 EM planning algorithms for the
AllMerge comparative-planning environment. It is isolated under
`evaluation/comparative_planning/apollo_em/` and is disabled outside the
comparative runner unless explicitly enabled.

## Retained core

1. Frenet DP path search with layered sampling, quintic transition curves,
   Apollo-style lexicographic path costs and backtracking.
2. DP ST speed search with acceleration/jerk costs and time-indexed obstacle
   occupancy constraints.
3. Piecewise-quintic QP ST speed optimization with C3 knot continuity,
   cruise-reference, acceleration/jerk kernels, ST, speed and acceleration
   constraints.

The source mapping, exact upstream file references and adaptation boundaries
are documented in `SOURCE_MAPPING.md`. Apollo's Apache 2.0 license is retained
in `APOLLO_LICENSE.txt`.

## AllMerge integration

`MultiAgentAction` calls `run_apollo_em_batch()` when
`Planner.ApolloEM.enabled: true`. The adapter plans all controlled vehicles
from the same pre-execution environment snapshot and publishes one future
world-frame trajectory per vehicle.

In the four-method comparative runner, Apollo EM publishes the shared
trajectory contract (`time_s`, `xy`, `heading`, `speed_mps`, `accel_mps2`,
`source`, and `diagnostics`). `FOLLOWVehicle.act()` delegates this trajectory
to `highway_env/vehicle/trajectory_tracking.py`. TransFuser-AR uses the same
interface and the same tracking parameters. Both methods therefore share
Pure Pursuit steering, the existing `speed_control()` longitudinal controller,
and TruckSim's unchanged acceleration-to-throttle/brake mapping.

The standalone legacy Apollo execution branch remains available when
`TrajectoryTracking.enabled` is not set. The comparative runner enables the
shared tracker and does not use a separate Apollo-specific tracking parameter
set.

## Runtime dependencies

- NumPy
- SciPy
- PyYAML
- OSQP (required; no alternative solver or emergency trajectory).

DP path search uses three lateral samples plus the target center, 40–60 m
layer spacing, 3 m cost sampling and 1 m final path resolution. Signed ST
occupancy bands allow passing on either side; the DP solution defines the
convex QP corridor. Followers use the already planned predecessor trajectory
and a 5 m minimum net-gap ST constraint plus a net-gap PID acceleration cap,
then reintegrate distance and resample the
path. Infeasible DP/QP/corridor results raise an error instead of publishing a
fallback trajectory. Stage A uses the nominal truck geometry from
`configs/data/expert_collection.yaml` (8.0 m × 2.6 m).

No Apollo C++ build, ROS, Cyber RT, Protobuf runtime, HDMap or qpOASES install
is required.

## Validation

Run the algorithm-level tests without TruckSim:

```bash
python -m pytest evaluation/comparative_planning/tests/test_apollo_em_planner.py -q
```

These tests validate the algorithm adapter and numerical contracts. They do
not replace the four-method native TruckSim closed-loop smoke evaluation.
