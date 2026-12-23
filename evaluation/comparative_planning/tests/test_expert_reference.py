import json
from types import SimpleNamespace

from evaluation.comparative_planning import runner
from evaluation.comparative_planning.tests.test_metrics import _rows, CASES, SCENARIOS, METHODS


def test_expert_requires_no_neural_checkpoint():
    spec = runner._method_specs({}, {}, [runner.EXPERT_METHOD])[runner.EXPERT_METHOD]
    assert spec['checkpoint'] is None
    assert spec['metadata']['planner_type'] == 'polynomial_expert_native_controller'
    assert spec['config'].name == 'expert_collection.yaml'


def test_expert_report_keeps_own_and_common_fuel_samples_separate(tmp_path):
    learned = [dict(r,method='apollo_em') for r in _rows() if r['method']==METHODS[0]]
    expert = [dict(r,method=runner.EXPERT_METHOD) for r in learned]
    expert[0]['frames'] = expert[0]['frames'][:1]
    learned[1]['frames'] = learned[1]['frames'][:1]
    runner._write_expert_reference(learned+expert,output_dir=tmp_path,
        methods=['apollo_em',runner.EXPERT_METHOD],scenarios=SCENARIOS,
        physical_cases=CASES,primary_case=CASES[0],
        method_labels={'apollo_em':'Apollo EM',runner.EXPERT_METHOD:'Polynomial Expert'},manifest={})
    root = tmp_path/'expert_reference'
    comparison=json.loads((root/'comparison_summary.json').read_text())
    own=json.loads((root/'expert_only_summary.json').read_text())
    assert comparison['methods']==['apollo_em',runner.EXPERT_METHOD]
    assert own['methods']==[runner.EXPERT_METHOD]
    assert comparison['scenario_metrics'][runner.EXPERT_METHOD][SCENARIOS[0]]['paired_fuel_frames']==2
    assert own['scenario_metrics'][runner.EXPERT_METHOD][SCENARIOS[0]]['paired_fuel_frames']==3
    assert (root/'planning_comparison_table.tex').is_file()
    assert not (tmp_path/'paper_results').exists()


def test_parent_automatically_includes_expert_with_selected_method(monkeypatch,tmp_path):
    _,cfg=runner.load_evaluation_config('evaluation/comparative_planning/config.yaml')
    args=SimpleNamespace(scenarios='merge_in',figure_scenarios=None,physical_cases='L4_MU08-Fuel',
        episodes=1,seed_start=0,figure_seed=0,output_dir=str(tmp_path),warmup_steps=4,
        duration=5.,check_only=True,jtp=True)
    seen=[]
    monkeypatch.setattr(runner,'_run_check',lambda config,specs,*rest:seen.extend(specs))
    assert runner._parent_run(args,cfg,{'apollo_em':runner._expert_spec()},{})==0
    assert seen==['apollo_em',runner.EXPERT_METHOD]
