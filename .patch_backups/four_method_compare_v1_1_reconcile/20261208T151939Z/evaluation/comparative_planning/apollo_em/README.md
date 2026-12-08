# Apollo EM Planner (minimal adapted port)

This package ports the core Apollo r3.0 EM planning algorithms into the
AllMerge comparative-planning environment. It is deliberately isolated under
`evaluation/comparative_planning/apollo_em/` and is disabled by default.

## Retained core

1. Frenet DP path search with layered sampling, quintic transition curves,
   Apollo-style lexicographic path costs and backtracking.
2. DP ST speed search with acceleration/jerk costs and time-indexed obstacle
   occupancy constraints.
3. Piecewise quintic QP ST speed optimization with C3 knot continuity,
   cruise-reference, acceleration/jerk kernels, ST, speed and acceleration
   constraints.

The source mapping and deviations are documented in `SOURCE_MAPPING.md`.
Apollo's Apache 2.0 license is retained in `APOLLO_LICENSE.txt`.

## AllMerge integration

`MultiAgentAction` calls `run_apollo_em_batch()` when
`Planner.ApolloEM.enabled: true`. The adapter plans all controlled vehicles
from the same pre-execution environment snapshot and publishes one future
trajectory per vehicle. `FOLLOWVehicle.act()` reuses the existing
`trajectory_steering_control()` Pure Pursuit implementation and inherited
`speed_control()`; TruckSim's existing acceleration-to-throttle/brake mapping
is unchanged.

Example planner configuration:

```yaml
Planner:
  state: true
  type: ApolloEM
  ApolloEM:
    enabled: true
    config_yaml: evaluation/comparative_planning/apollo_em/config.yaml
```

The configuration file shipped here defaults to `enabled: false`. The
comparative runner's `METHODS` registry and worker dispatch are intentionally
not modified by this installation. A subsequent runner change is required to
register `apollo_em` as one of the four paper comparison methods and to record
its trajectory and latency fields.

## Runtime dependencies

- NumPy
- SciPy (already listed in the project's `jtp` optional dependency group)
- PyYAML (already listed in the project's `jtp` optional dependency group)
- OSQP is used when installed; SciPy SLSQP is the fallback QP backend.
  For 10 Hz closed-loop evaluation, install the project's `jtp` extras so
  OSQP is available. The SLSQP fallback is intended for tests/development and
  is not expected to meet the real-time planning deadline.

No Apollo C++ build, ROS, Cyber RT, Protobuf runtime, HDMap or qpOASES install
is required.

## Validation

Run the algorithm-level tests without TruckSim:

```bash
python -m pytest evaluation/comparative_planning/tests/test_apollo_em_planner.py -q
```

These tests validate the algorithm adapter and numerical contracts. They do
not replace the later native TruckSim closed-loop smoke test.
