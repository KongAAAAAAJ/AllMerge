"""Summaries use each three-truck batch as one planning latency observation."""
import numpy as np


def summarize(results, failures, rows):
    def group(items):
        durations = [r['batch_planning_ms'] for r in items]
        vehicles = [v for r in items for v in r['vehicles']]
        n = len(vehicles)
        return dict(batches=len(items), vehicles=n,
                    p95_batch_ms=float(np.percentile(durations,95)) if durations else None,
                    max_batch_ms=max(durations,default=None),
                    dp_fallback_count=sum(v['speed_dp_fallback'] for v in vehicles),
                    qp_fallback_count=sum(bool(v['speed_qp_fallback']) for v in vehicles),
                    osqp_primary_failed_count=sum(not v['osqp_primary_ok'] for v in vehicles),
                    offroad_vehicle_count=sum(v['offroad_points']>0 for v in vehicles),
                    predicted_bg_collision_vehicle_count=sum(v['predicted_bg_collision_points']>0 for v in vehicles),
                    predicted_pair_collision_vehicle_count=sum(v['predicted_pair_collision_points']>0 for v in vehicles),
                    target_lane_fallback_count=sum(v['target_lane_fallback'] for v in vehicles),
                    lane_change_requested_count=sum(v['lane_requested_change'] for v in vehicles),
                    lane_change_direction_failed_count=sum(not v['goal_direction_ok'] for v in vehicles),
                    quality_failed_count=sum(not v['quality_ok'] for v in vehicles))
    summary = group(results)
    summary.update(failed_cases=len(failures),
        by_intent={k:group([r for r in results if r['intent']==k]) for k in sorted({r['intent'] for r in results})},
        by_scenario={k:group([r for r in results if r['scenario']==k]) for k in sorted({r['scenario'] for r in results})},
        stage_a_quality_and_timing_ok=bool(results and not failures and all(r['quality_ok'] and r['real_time_budget_ok'] for r in results)),
        note='Snapshot diagnostic only. Small-sample P95 is descriptive, not a closed-loop real-time certification.')
    return summary
