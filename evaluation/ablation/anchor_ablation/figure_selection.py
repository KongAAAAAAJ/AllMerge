"""Select explicit A2 advantage examples for figures, never for metric averages."""
from __future__ import annotations

import random

import numpy as np


def sample_figure_candidates(metadata, *, count: int, seed: int):
    """Sample observed ego scenes without using any model result."""
    if count < 1:
        raise ValueError('figure candidate sample count must be positive')
    keys = sorted({tuple(int(meta[k]) for k in ('episode_index', 'frame_index', 'ego_index'))
                   for meta in metadata})
    return sorted(random.Random(seed).sample(keys, min(count, len(keys))))


def _planning_comparison(payloads, key):
    items = {method: scenes[key] for method, scenes in payloads.items()}
    weights = items['A2']['efficiency_weights']
    normalized = {}
    for field in ('fuel', 'progress'):
        values = np.concatenate([item[field][item['diffusion_valid']] for item in items.values()])
        lo, hi = values.min(), values.max()
        normalized[field] = {
            method: ((item[field] - lo) / (hi - lo) if hi > lo
                     else np.full_like(item[field], 0.5))
            for method, item in items.items()}
    metrics = {}
    for method, item in items.items():
        scores = (weights[0] * (1 - normalized['fuel'][method])
                  + weights[1] * normalized['progress'][method]) / sum(weights)
        safe = item['candidate_safe'] & item['diffusion_valid']
        indices = np.flatnonzero(safe)
        indices = indices[np.argsort(-scores[indices], kind='stable')][:3]
        xy = item['diffusion_candidates'][indices]
        distances = [np.linalg.norm(xy[i] - xy[j], axis=-1).mean()
                     for i in range(len(xy)) for j in range(i)]
        metrics[method] = dict(top_scores=scores[indices].tolist(),
                               safe_count=int(safe.sum()),
                               top3_diversity_m=float(np.mean(distances)) if distances else 0.0,
                               selected_safe=bool(safe[item['selected_mode']]))
        item['planning_comparison'] = metrics[method]
    a2 = metrics['A2']
    comparisons = []
    for method, other in metrics.items():
        if method == 'A2':
            continue
        count_gap = len(a2['top_scores']) - len(other['top_scores'])
        gaps = [a - b for a, b in zip(a2['top_scores'], other['top_scores'])]
        # Scores lie in [0, 1]; count differences take precedence over scores.
        comparisons.append((2 * count_gap + (min(gaps) if gaps else 0.0),
                            a2['top3_diversity_m'] - other['top3_diversity_m'],
                            2 * count_gap + (gaps[0] if gaps else 0.0)))
    score_gap, diversity_gap, best_gap = map(min, zip(*comparisons))
    ready = a2['selected_safe'] and len(a2['top_scores']) == 3
    return dict(methods=metrics, a2_ready=ready,
                joint_advantage=ready and score_gap > 0 and diversity_gap > 0,
                top3_score_gap=score_gap, diversity_gap_m=diversity_gap,
                best_score_gap=best_gap, efficiency_weights=list(weights))


def select_safety_improvement_scenes(payloads, *, count: int, planning_payloads=None):
    """Select A2 safety/quality/diversity examples in a single unique-frame pass."""
    common = set.intersection(*(set(scenes) for scenes in payloads.values()))
    ranked = []
    for key in sorted(common):
        a1, a2 = (payloads[method][key]['safety'] for method in ('A1', 'A2'))
        row = dict(episode_index=key[0], frame_index=key[1], ego_index=key[2],
                   A1=a1, A2=a2,
                   unsafe_anchor_reduction=a1['unsafe_count'] - a2['unsafe_count'],
                   road_unsafe_reduction=a1['road_unsafe_count'] - a2['road_unsafe_count'],
                   collision_unsafe_reduction=a1['collision_unsafe_count'] - a2['collision_unsafe_count'])
        if planning_payloads is not None:
            row['planning'] = _planning_comparison(planning_payloads, key)
        ranked.append(row)

    def order(row):
        planning = ()
        if planning_payloads is not None:
            p = row['planning']
            planning = (-int(row['unsafe_anchor_reduction'] > 0), -int(p['a2_ready']),
                        -int(p['joint_advantage']), -p['top3_score_gap'],
                        -p['diversity_gap_m'], -p['best_score_gap'])
        return (*planning, -row['unsafe_anchor_reduction'], -row['road_unsafe_reduction'],
                -row['collision_unsafe_reduction'], row['A2']['unsafe_count'],
                row['episode_index'], row['frame_index'], row['ego_index'])

    ranked.sort(key=order)
    selected, frames = [], set()
    for rank, row in enumerate(ranked, 1):
        key = tuple(row[k] for k in ('episode_index', 'frame_index', 'ego_index'))
        row['rank'] = rank
        row['selected'] = len(selected) < count and key[:2] not in frames
        row['selection_order'] = len(selected) + 1 if row['selected'] else None
        if row['selected']:
            selected.append(key)
            frames.add(key[:2])
    return selected, ranked
