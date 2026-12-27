import csv
import json
from types import SimpleNamespace

import pytest

from evaluation.comparative_planning import open_loop, reporting, single_latency as latency
from evaluation.comparative_planning import metrics, runner
from evaluation.comparative_planning.tests.test_metrics import _rows, CASES, METHODS, SCENARIOS
from highway_env.planner.diffusion.common import stage_timing


def test_lead_only_and_exclusions(monkeypatch):
    vehicles = [1, 2, 3]
    env = SimpleNamespace(controlled_vehicles=vehicles, background_vehicles=[4])
    runtime = SimpleNamespace(device=SimpleNamespace(type='cpu'))

    def predict(runtime, method, features, origins, dims, observed, targets, seed):
        assert features['x'] == origins == targets == observed.controlled_vehicles == [1]
        assert observed.background_vehicles == [2, 3, 4]
        if method.startswith('trace_'):
            # Each outer call takes 1 ms. Nested rollouts must not count twice.
            nested = stage_timing.stage('koopman_latency_ms')(lambda: None)
            for key in (*latency.MODULES, 'jtp_latency_ms', 'risk_ms', 'risk_ms', 'risk_ms', 'selection_ms'):
                stage_timing.stage(key)(nested)()
        return None, 10.

    monkeypatch.setattr(open_loop, 'predict', predict)
    monkeypatch.setattr(stage_timing, 'perf_counter', iter(i / 1000 for i in range(18)).__next__)
    args = ({'x': vehicles}, vehicles, (), env, vehicles, 1)
    row = open_loop.time_lead(runtime, 'trace_k2_fuel', *args)
    assert [row[k] for k in latency.FIELDS] == pytest.approx([6., 1., 2., 1., 1.])
    baseline = open_loop.time_lead(runtime, 'apollo_em', *args)
    assert baseline['total_latency_ms'] == 10.
    assert all(baseline[k] is None for k in latency.MODULES)
    assert env.controlled_vehicles == [1, 2, 3] and env.background_vehicles == [4]


@pytest.mark.parametrize('changes', [dict(runtime_ms=0), dict(selection_ms=float('nan')),
                                     dict(jtp_latency_ms=6.), dict(anchor_generation_ms=None),
                                     dict(koopman_latency_ms=-1.)])
def test_invalid_timing(changes):
    row = dict.fromkeys(latency.MODULES, 1.)
    row.update(runtime_ms=10., total_latency_ms=6., risk_ms=3., selection_ms=1.)
    with pytest.raises(ValueError):
        latency.validate({**row, **changes}, True)


def test_legacy_and_mixed_groups_are_unavailable():
    rows = [dict.fromkeys(latency.FIELDS, 1.), dict(planning_latency_ms=20., jtp_latency_ms=4.)]
    assert all(v is None for v in latency.summarize(rows).values())
    assert all(v is None for v in latency.summarize([]).values())


def test_saved_samples_to_paper_outputs(tmp_path, monkeypatch):
    """Read paired CSVs and export the real tables without loading a planner or TruckSim."""
    model = dict(checkpoint_sha256='ckpt', config_sha256='cfg')
    settings = dict(background_prediction='test', jtp_enabled=True, jtp_config_sha256='jtp')
    manifest = dict(settings, methods=dict.fromkeys(METHODS, model))
    dirs = {}
    for method in METHODS:
        folder = dirs[method] = tmp_path / method
        folder.mkdir()
        samples, frames = [], []
        for i, scene in enumerate(SCENARIOS):
            key = dict(sample_index=i, inference_seed=0, episode_index=i, expert_seed=i,
                       frame_index=0, scenario=scene, physical_case=CASES[1], reference_sha256=str(i))
            samples.append(dict(key, **dict.fromkeys(metrics.OPEN_FIELDS, 0.),
                                runtime_ms=30.+i, risk_ms=2., selection_ms=3., total_latency_ms=25.+i,
                                anchor_generation_ms=1.+i, jtp_latency_ms=2., diffusion_latency_ms=3.,
                                koopman_latency_ms=4.))
            frames.extend(dict(key, **dict.fromkeys(metrics.OPEN_FRAME_FIELDS, 0.),
                               future_step=k, time_s=.1*k, collision=0, background_collision=0,
                               internal_collision=0, road_departure=0, footprint_road_departure=0)
                          for k in range(1, 41))
        reporting.write_csv(folder / 'samples.csv', samples)
        reporting.write_csv(folder / 'frames.csv', frames)
        meta = dict(model, **settings, protocol=metrics.OPEN_LOOP_PROTOCOL, dataset='test',
                    dataset_manifest_sha256='test', method=method, horizon_steps=40, dt_s=.1,
                    split='test', trajectory_source='trucksim_closed_loop', trajectory_stage='final_selected',
                    reference_sha256='same', data_source='trucksim', samples_per_seed=len(samples), seeds=[0],
                    latency_protocol=latency.PROTOCOL, latency_batch_size=1, latency_means=latency.summarize(samples))
        (folder / 'manifest.json').write_text(json.dumps(meta), encoding='utf-8')

    monkeypatch.setattr(reporting, 'plot_main_metric_boxplots', lambda *args: None)
    runner._write_outputs([r for r in _rows() if r['physical_case'] == CASES[1]], output_dir=tmp_path,
                          methods=METHODS, scenarios=SCENARIOS, physical_cases=[CASES[1]], primary_case=CASES[1],
                          representative_scenarios=[], figure_seed=0, method_labels=dict(zip(METHODS, METHODS)),
                          manifest=manifest, expert_open_loop_dirs=dirs)
    paper = tmp_path / 'paper_results'
    summary = json.loads((paper / 'comparison_summary.json').read_text(encoding='utf-8'))
    expected = dict(zip(latency.MEANS, [25.5, 1.5, 2., 3., 4.]))
    for method in METHODS:
        saved = json.loads((dirs[method] / 'manifest.json').read_text(encoding='utf-8'))
        assert saved['latency_means'] == expected
        assert {k: summary['overall'][method][k] for k in latency.MEANS} == expected
    for name in ('open_loop_metrics.csv', 'paper_metrics.csv', 'open_loop_scenario_metrics.csv'):
        with (paper / name).open(encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        assert rows and not any('p95' in key or 'without_jtp' in key for key in rows[0])
        for row in rows:
            if 'scenario' in row:
                i = SCENARIOS.index(row['scenario'])
                assert float(row['mean_total_latency_ms']) == 25.+i
            else:
                assert {k: float(row[k]) for k in latency.MEANS} == expected


def test_five_latency_figures_use_means(monkeypatch, tmp_path):
    methods = ['trace_k2_fuel', 'trace_k2_vt_cpfm', 'apollo_em', 'transfuser_ar']
    cases = ['L0', 'L4', 'L8']
    records = [dict(method=m, physical_case=c, scenario='straight', total_latency_ms=10.+i,
                    **dict.fromkeys(latency.MODULES, i if m.startswith('trace_') else None))
               for m in methods for c in cases for i in (1., 2.)]
    summary = dict(methods=methods, payload_cases=cases, scenarios=['straight'],
                   expert_deviation_distribution=dict(records=records))
    panels = {spec['stem']: reporting.METRIC_PANELS[spec['stem']]
              for spec in reporting.MAIN_METRIC_FIGURES if spec['key'] in latency.MEANS}
    assert len(panels) == 5
    monkeypatch.setattr(reporting, 'METRIC_PANELS', panels)
    labels = ['TRACE (K2-Fuel)', 'TRACE (K2+VT-CPFM)', 'Apollo EM (adapted)', 'TransFuser-AR']
    reporting.plot_main_metric_boxplots(summary, dict(zip(methods, labels)), tmp_path)
    for stem in panels:
        assert (tmp_path / (stem + '.pdf')).is_file()
        groups = json.loads((tmp_path / (stem + '.qa.json')).read_text())['groups']
        total = stem == 'metric_total_latency'
        assert len(groups) == (12 if total else 6)
        assert all('p95' not in g and g['mean'] == (11.5 if total else 1.5) for g in groups)

    # A baseline-only comparison has no methods to put in the module legends.
    summary['methods'] = ['apollo_em']
    reporting.plot_main_metric_boxplots(summary, {'apollo_em': labels[2]}, tmp_path)
    assert not json.loads((tmp_path / 'metric_jtp_latency.qa.json').read_text())['groups']
