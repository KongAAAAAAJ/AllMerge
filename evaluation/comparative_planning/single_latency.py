"""Formal open-loop lead-vehicle timing contract (milliseconds)."""
from math import isclose, isfinite

PROTOCOL = 'lead_vehicle_excluding_risk_selection_v1'
WARMUP = 10
MODULES = ('anchor_generation_ms', 'jtp_latency_ms', 'diffusion_latency_ms', 'koopman_latency_ms')
FIELDS = ('total_latency_ms', *MODULES)
MEANS = tuple('mean_' + key for key in FIELDS)
AUDIT = ('runtime_ms', 'risk_ms', 'selection_ms')


def validate(row, trace):
    values = {k: float(row[k]) if row.get(k) not in (None, '') else None for k in (*FIELDS, *AUDIT)}
    for k, v in values.items():
        if not trace and k in MODULES:
            if v is not None:
                raise ValueError(f'Unexpected baseline timing for {k}')
        elif v is None or not isfinite(v) or v < 0:
            raise ValueError(f'Invalid single-vehicle timing for {k}')
    excluded = values['risk_ms'] + values['selection_ms']
    if (not trace and excluded) or not isclose(values['runtime_ms'], values['total_latency_ms'] + excluded,
                                               abs_tol=1e-6):
        raise ValueError('Inconsistent single-vehicle runtime')
    if trace and sum(values[k] for k in MODULES) > values['total_latency_ms'] + 1e-6:
        raise ValueError('Overlapping planning stages')
    return values


def summarize(rows):
    # Legacy batch records also contain jtp_latency_ms, but with a different definition.
    if not rows or any(row.get('total_latency_ms') is None for row in rows):
        return dict.fromkeys(MEANS)
    return {
        'mean_' + key: sum(row[key] for row in rows) / len(rows)
        if all(row.get(key) is not None for row in rows) else None
        for key in FIELDS
    }
