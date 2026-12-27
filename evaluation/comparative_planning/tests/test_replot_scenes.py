import json
from unittest.mock import Mock

from evaluation.comparative_planning import reporting, replot


def test_paper_outputs_include_seed_zero(tmp_path, monkeypatch):
    for name in ("write_paper_table", "plot_main_metric_boxplots", "write_figure_notes"):
        monkeypatch.setattr(reporting, name, Mock())
    plot = Mock()
    monkeypatch.setattr(reporting, "plot_planning_comparison", plot)
    reporting.generate_paper_outputs({}, {}, ["straight"], 0, tmp_path)
    plot.assert_called_once_with({}, {}, ["straight"], 0, tmp_path / "figures", episode_root=None)


def test_scenes_only_uses_manifest_and_separate_destination(tmp_path, monkeypatch):
    summary = dict(evaluation_protocol=replot.PROTOCOL, paper_protocol=replot.PAPER_PROTOCOL,
                   methods=["apollo_em"], scenarios=["straight"])
    source = tmp_path / "paper_results" / "comparison_summary.json"
    source.parent.mkdir()
    source.write_text(json.dumps(summary))
    (tmp_path / "run_manifest.json").write_text(json.dumps(
        dict(figure_seed=0, representative_scenarios=["straight"])))
    plot = Mock()
    monkeypatch.setattr(replot, "plot_planning_comparison", plot)
    monkeypatch.setattr(replot, "generate_paper_outputs", Mock(side_effect=AssertionError))
    dest = tmp_path / "new"
    assert replot.main(["--summary", str(source), "--output-dir", str(dest), "--scenes-only"]) == 0
    plot.assert_called_once_with(summary, {"apollo_em": "apollo_em"}, ["straight"], 0,
                                 dest / "figures", episode_root=tmp_path.resolve())
