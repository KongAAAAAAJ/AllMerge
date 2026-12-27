import numpy as np
import pytest

from evaluation.comparative_planning.open_loop import planning_timing
from evaluation.comparative_planning.metrics import latency_without_jtp_summary
from evaluation.comparative_planning.reporting import PAPER_GROUPS, _metric_group_values


def test_per_call_subtraction_before_percentile():
    rows = [planning_timing(total, jtp) for total, jtp in [(100., 90.), (80., 0.), (60., 50.)]]
    result = latency_without_jtp_summary(rows)
    assert result['mean_latency_without_jtp_ms'] == pytest.approx(100 / 3)
    assert result['p95_latency_without_jtp_ms'] == pytest.approx(np.percentile([10., 80., 10.], 95))


def test_zero_jtp_and_rounding():
    assert planning_timing(20., 0.)['planning_latency_without_jtp_ms'] == 20.
    assert planning_timing(20., 20.0000001)['planning_latency_without_jtp_ms'] == 0.


@pytest.mark.parametrize('total,jtp', [(1., 2.), (-1., 0.), (1., -1.), (float('nan'), 0.), (1., float('inf'))])
def test_invalid_timing(total, jtp):
    with pytest.raises(ValueError):
        planning_timing(total, jtp)


def test_legacy_and_mixed_groups_are_unavailable():
    rows = [planning_timing(20., 5.), {}]
    assert all(v is None for v in latency_without_jtp_summary(rows).values())
    assert all(v is None for v in latency_without_jtp_summary([]).values())
    records = [dict(r, method='trace', physical_case='L4', planning_latency_ms=20.) for r in rows]
    summary = {'expert_deviation_distribution': {'records': records}}
    spec = {'source': 'open_loop_latency_records', 'field': 'planning_latency_without_jtp_ms'}
    assert _metric_group_values(summary, spec, case='L4', method='trace') == []


def test_main_table_includes_both_statistics():
    fields = {field[0] for _, group in PAPER_GROUPS for field in group}
    assert {'mean_latency_without_jtp_ms', 'p95_latency_without_jtp_ms'} <= fields
