"""Stratified payload-group sampling and reproducible figure example selection."""
from __future__ import annotations
import math
from collections import defaultdict
import numpy as np
from torch.utils.data import Dataset

def parse_payloads(value):
    result = [float(v.strip()) for v in value.split(',')] if isinstance(value, str) else [float(v) for v in value]
    if len(result) != 3 or any(not math.isfinite(x) or x < 0 for x in result) or len(set(result)) != 3:
        raise ValueError('Exactly three distinct nonnegative payloads required, e.g. 0,3500,7000')
    return result


class IndexedSubset(Dataset):
    """Preserve NPZ shard provenance and indices while stratifying the split."""
    def __init__(self, source, indices):
        self.source = source
        self.source_indices = [int(i) for i in indices]
        self._index = [source._index[i] for i in self.source_indices]
        self.shard_paths = source.shard_paths

    def __len__(self):
        return len(self.source_indices)

    def __getitem__(self, i):
        return self.source[self.source_indices[i]]


def select_payload_samples(ds, payloads, *, max_samples=0, sample_seed=2026, tolerance_kg=1.0):
    """Scan all split shards for actual payload values; select without replacement.

    max_samples=0 selects all matching samples. Otherwise sample as evenly as
    possible across the three payloads. Do not take the dataset's first N items:
    they may belong to only one loading condition.
    """
    if tolerance_kg < 0 or not math.isfinite(tolerance_kg):
        raise ValueError('Invalid payload tolerance')
    if max_samples < 0 or 0 < max_samples < 3:
        raise ValueError('--num-samples must be 0 (all) or >=3 for three payloads')
    if any(abs(a-b) <= 2*tolerance_kg for i,a in enumerate(payloads) for b in payloads[i+1:]):
        raise ValueError('Payload groups overlap at the requested tolerance')
    by_payload = {float(x): [] for x in payloads}
    # Dataset index is shard-major; avoid expensive __getitem__ and per-sample
    # decompression solely for payload discovery.
    by_shard = defaultdict(list)
    for global_idx, (shard_idx, row_idx) in enumerate(ds._index):
        by_shard[shard_idx].append((global_idx, row_idx))
    for shard_idx, entries in sorted(by_shard.items()):
        with np.load(ds.shard_paths[shard_idx], allow_pickle=False) as shard:
            if 'koopman_payload_kg' not in shard.files:
                raise KeyError(f'Missing koopman_payload_kg in {ds.shard_paths[shard_idx]}')
            values = np.asarray(shard['koopman_payload_kg']).reshape(-1)
        for global_idx, row_idx in entries:
            value = float(values[row_idx])
            matches = [p for p in payloads if abs(value-p) <= tolerance_kg]
            if len(matches) == 1:
                by_payload[matches[0]].append(global_idx)
    missing = [p for p in payloads if not by_payload[p]]
    if missing:
        raise ValueError(f'No samples for payload(s) {missing}; available groups: '
                         + str({k:len(v) for k,v in by_payload.items()}))
    rng = np.random.default_rng(int(sample_seed))
    if max_samples == 0:
        chosen = {p: list(by_payload[p]) for p in payloads}
    else:
        # Round-robin quota allocation, compensating for short groups.
        quota = {p:0 for p in payloads}
        available = sum(len(v) for v in by_payload.values())
        needed = min(max_samples, available)
        for _ in range(needed):
            eligible = [p for p in payloads if quota[p] < len(by_payload[p])]
            p = min(eligible, key=lambda v: (quota[v], payloads.index(v)))
            quota[p] += 1
        chosen = {p: rng.choice(by_payload[p], size=quota[p], replace=False).tolist()
                  for p in payloads}
    selected = sorted(i for ids in chosen.values() for i in ids)
    offset = {source_idx: local_idx for local_idx, source_idx in enumerate(selected)}
    groups = {p: sorted(offset[i] for i in chosen[p]) for p in payloads}
    return IndexedSubset(ds, selected), groups, {p: len(by_payload[p]) for p in payloads}


def _percentiles(values):
    values = np.asarray(values)
    ordered = np.sort(values)
    ranks = (np.searchsorted(ordered, values, side='left')
             + np.searchsorted(ordered, values, side='right') - 1) / 2
    return ranks / max(len(values) - 1, 1)


def _arc_path(xy):
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    arc = distance / distance[-1]
    return np.column_stack([np.interp(np.linspace(0., 1., 41), arc, xy[:, k])
                            for k in range(2)])


def select_figure_samples(groups, payloads, records, traces, ours):
    """Keep the best trajectory half, then rank fuel saving and speed contrast."""
    rows = defaultdict(list)
    for row in records:
        if row['method'] in ('F0', ours):
            rows[row['sample_index'], row['method']].append(row)
    selected, details = {}, {}
    for payload in payloads:
        candidates = []
        for idx in groups[payload]:
            baseline, comparison = rows[idx, 'F0'], rows[idx, ours]
            fuel = [sum(r['fuel_l'] for r in reps) / sum(r['distance_m'] for r in reps)
                    for reps in (baseline, comparison)]
            paths = [[_arc_path(r['xy']) for r in traces[idx][method]]
                     for method in ('F0', ours)]
            speeds = [np.mean([r['speeds_kmh'] for r in traces[idx][method]], axis=0)
                      for method in ('F0', ours)]
            candidates.append(dict(sample_index=idx,
                original_sample_index=baseline[0]['original_sample_index'],
                worst_ade_m=max(float(np.mean([r['ade_m'] for r in reps]))
                                for reps in (baseline, comparison)),
                worst_fde_m=max(float(np.mean([r['fde_m'] for r in reps]))
                                for reps in (baseline, comparison)),
                path_gap_m=float(np.linalg.norm(np.asarray(paths[0]) - paths[1], axis=2).mean()),
                fuel_saving_rate=(fuel[0] - fuel[1]) / fuel[0],
                speed_gap_kmh=float(np.abs(speeds[0][1:] - speeds[1][1:]).mean())))
        quality = np.maximum.reduce([_percentiles([c[key] for c in candidates])
            for key in ('worst_ade_m', 'worst_fde_m', 'path_gap_m')])
        for candidate, score in zip(candidates, quality):
            candidate['quality_score'] = float(score)
        candidates.sort(key=lambda c: (c['quality_score'], c['original_sample_index']))
        qualified = candidates[:math.ceil(len(candidates) / 2)]
        scores = (_percentiles([c['fuel_saving_rate'] for c in qualified])
                  + _percentiles([c['speed_gap_kmh'] for c in qualified])) / 2
        for candidate, score in zip(qualified, scores):
            candidate['combined_score'] = float(score)
        best = min(qualified, key=lambda c: (-c['combined_score'], -c['fuel_saving_rate'],
            -c['speed_gap_kmh'], c['quality_score'], c['original_sample_index']))
        selected[payload] = best['sample_index']
        details[payload] = {k: v for k, v in best.items()
                            if k not in ('sample_index', 'original_sample_index')}
    return selected, details
