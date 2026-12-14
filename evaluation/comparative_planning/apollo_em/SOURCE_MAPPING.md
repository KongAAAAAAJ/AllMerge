# Apollo r3.0 source mapping

This module is a minimal Python port for AllMerge comparative planning. Its
algorithmic reference is the user-provided Apollo Release 3.0 source archive
(`r3.0model.zip`). It does not import or execute the Apollo runtime, C++ Tasks,
ROS, Protobuf messages, HDMap, Frame, or AdapterManager.

Verified source archive SHA-256: `4d06882e139b947a047ccc68983fa717982a789cea8bdfe9d671cd6b332faa42`.


## Upstream algorithm mapping

| AllMerge port | Apollo r3.0 source | Preserved algorithmic elements | Adapted boundary |
|---|---|---|---|
| `path_dp.py` | `modules/planning/tasks/dp_poly_path/dp_road_graph.cc/.h` | Layered Frenet sampling, quintic transitions, DP predecessor search, direct initial-node connection, minimum-cost backtracking | Uses AllMerge lane `local_coordinates`, `position`, `heading_at`, and `width_at` instead of Apollo `ReferenceLine` / `SLPoint` |
| `path_dp.py` | `modules/planning/tasks/dp_poly_path/trajectory_cost.cc/.h` | Lateral offset quasi-softmax cost, `dl` and `ddl` smoothness costs, lane boundary and obstacle risk costs | Uses AllMerge vehicle dimensions and constant-velocity obstacle snapshots |
| `path_dp.py` | `modules/planning/tasks/dp_poly_path/comparable_cost.h` | Lexicographic collision, boundary and accumulated-cost comparison | Stores equivalent tuple cost `(collision, out_of_boundary, total_cost)` |
| `speed_dp.py` | `modules/planning/tasks/dp_st_speed/dp_st_graph.cc/.h` | ST lattice, acceleration reachability, predecessor dynamic programming, speed/acceleration/jerk edge costs, backtracking | Uses compact Python arrays and AllMerge-generated ST occupancy bands |
| `speed_dp.py` | `modules/planning/tasks/dp_st_speed/dp_st_cost.cc/.h` | Speed-limit, acceleration, jerk and obstacle cost structure | Uses configured speed limit and signed occupied ST intervals and DP-selected passage side |
| `speed_qp.py` | `modules/planning/tasks/qp_spline_st_speed/qp_spline_st_graph.cc/.h` | Piecewise quintic spline, C3 knot continuity, cruise reference, integrated acceleration/jerk kernels, monotonicity, ST position, speed and acceleration constraints | Builds the same polynomial QP form in NumPy/SciPy and uses OSQP exclusively |
| `speed_qp.py` | `modules/planning/math/smoothing_spline/spline_1d_kernel.cc`, `spline_1d_constraint.cc`, `spline_1d_generator.cc`, `spline_seg_kernel.cc` | Power-basis spline kernels, derivative integral matrices, equality/inequality constraints and QP solve | No Eigen, qpOASES or C++ compilation |
| `obstacle.py` | `modules/planning/tasks/st_graph/st_boundary_mapper.cc`, `modules/planning/common/obstacle.cc`, `path_obstacle.cc` | Time-indexed obstacle occupancy and ST boundaries | Uses current AllMerge vehicle states and constant-velocity prediction; does not migrate Perception/Prediction modules |
| `geometry.py` | `modules/common/math/cartesian_frenet_conversion.h`, `modules/planning/math/curve1d/quintic_polynomial_curve1d.cc` | Frenet projection, quintic polynomial boundary conditions and reference-line geometry | Delegates coordinate transforms to AllMerge lane objects |
| `adapter.py`, `planner.py` | `modules/planning/planner/em/em_planner.cc` | EM planning order: DP path, DP ST speed, QP spline ST speed, path-speed combination | Replaces Apollo `Frame`, `ReferenceLineInfo`, `EMPlanner` and task registry with a small AllMerge-facing Python runtime |

## Deliberately omitted

- `PATH_DECIDER` and `SPEED_DECIDER` as complete task modules. The existing
  AllMerge group-action layer supplies the target lane/maneuver intent; the
  minimal port builds signed occupancy constraints directly and uses DP-selected passage sides.
- `QP_SPLINE_PATH_OPTIMIZER`, which is not registered in the uploaded Apollo
  r3.0 EM task chain.
- Apollo `Planning::RunOnce`, `Frame`, `FrameHistory`, `ReferenceLineProvider`,
  HDMap, Routing, Perception, Prediction, Localization, Cyber RT, ROS adapters,
  Protobuf message runtime, CMake/Bazel and qpOASES build stack.

## Important equivalence boundary

This is an **adapted Apollo EM baseline**, not a binary-compatible or bitwise
reproduction of the complete Apollo 3.0 planning stack. The DP path search,
DP ST speed search and piecewise-quintic QP speed formulation are retained;
map/obstacle/task interfaces are intentionally replaced with AllMerge-native
interfaces. In particular, obstacle decisions are reduced to DP-selected ST passage sides because the full Apollo decision-task layer is not
migrated. This distinction should be reflected in manuscript wording.

Stage A V2 adaptation: reduced DP path samples and batched geometry; lead-first PID coordination is an AllMerge-specific addition, not an upstream Apollo task.
