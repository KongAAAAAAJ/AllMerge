import json

import numpy as np
import pytest
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.figure import Figure

from evaluation.comparative_planning import open_loop, open_loop_visualization as viz, single_latency


@pytest.fixture
def trace_results(tmp_path):
    for j, method in enumerate(viz.TRACE_METHODS):
        folder = tmp_path / method
        folder.mkdir()
        manifest = dict(method=method, protocol=viz.OPEN_LOOP_PROTOCOL, latency_protocol=single_latency.PROTOCOL,
                        latency_batch_size=1, dataset_manifest_sha256='test', reference_sha256='paired')
        (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        records = []
        for i in range(22):
            total = (110 if i >= 19 else 10) + j
            row = dict.fromkeys(viz.KEYS, 0)
            row.update(sample_index=i, scenario='curved' if i == 20 else 'straight',
                       physical_case='L0' if i == 21 else 'L4_MU08-Fuel',
                       runtime_ms=total+2, risk_ms=1, selection_ms=1, total_latency_ms=total,
                       anchor_generation_ms=1, jtp_latency_ms=2, diffusion_latency_ms=3, koopman_latency_ms=4)
            records.append(row)
        viz.write_csv(folder / 'samples.csv', records)
    return tmp_path


def test_scatter_sample_is_reproducible_without_replacement():
    indices, jitter = viz._scatter_sample(269)
    assert len(indices) == len(set(indices)) == len(jitter) == 250
    assert np.all((indices >= 0) & (indices < 269))
    assert np.all(np.abs(jitter) <= .25)
    np.testing.assert_array_equal(viz._scatter_sample(269), (indices, jitter))


def test_latency_only_pools_primary_samples_and_keeps_tail(trace_results, monkeypatch):
    saved = {}
    monkeypatch.setattr(Figure, 'savefig', lambda fig, path, **kw: saved.update({path.name: fig}))
    monkeypatch.chdir(trace_results)
    assert open_loop.main(['--latency-plot-only', '--output-dir', str(trace_results),
                           '--scenarios', 'straight']) == 0
    assert set(saved) == {'open_loop_trace_latency_violin.pdf', 'open_loop_trace_latency_violin.png'}
    fig = saved['open_loop_trace_latency_violin.pdf']
    assert [ax.get_title() for ax in fig.axes] == [
        'Total Latency', 'Anchor Generation', 'JTP', 'Diffusion', 'Koopman']
    assert [ax.get_xlabel() for ax in fig.axes] == ['(a)', '(b)', '(c)', '(d)', '(e)']
    assert [ax.get_position().y0 for ax in fig.axes] == pytest.approx([fig.axes[0].get_position().y0]*5)
    assert [[t.get_text() for t in ax.get_xticklabels()] for ax in fig.axes] == [
        ['15.00', '16.00'], ['1.00']*2, ['2.00']*2, ['3.00']*2, ['4.00']*2]
    assert fig.axes[0].get_ylim()[1] == pytest.approx(1.15*16)
    assert all(not ax.texts for ax in fig.axes)
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert len(legend) == 4 and legend[2:] == ['Mean (ms)', 'Median']
    bodies = [c for c in fig.axes[0].collections if isinstance(c, PolyCollection)]
    assert len(bodies) == 2
    for body in bodies:
        assert body.get_facecolor()[0, 3] == pytest.approx(.6)
        assert body.get_edgecolor()[0, :3] == pytest.approx([0, 0, 0])
    for ax in fig.axes:
        points = [c.get_offsets() for c in ax.collections if isinstance(c, PathCollection)]
        assert len(points) == 2 and all(len(group) == 20 for group in points)
        np.testing.assert_allclose(points[0][:, 0] + 1, points[1][:, 0])
        if ax is fig.axes[0]:
            np.testing.assert_allclose(points[0][:, 1] + 1, points[1][:, 1])
            assert sorted(points[0][:, 1]) == [10]*19 + [110]
        assert [line.get_color() for line in ax.lines] == ['#B20101', '#008D0E']*2
        assert all(line.get_linewidth() == 2 for line in ax.lines)
        assert ax.title.get_fontsize() == 20 and ax.xaxis.label.get_fontsize() == 18
    assert [line.get_ydata()[0] for line in fig.axes[0].lines] == [10, 15, 11, 16]
    # Even on a constant distribution, both statistics should remain visible.
    median, mean = fig.axes[1].lines[:2]
    assert median.get_xdata()[-1] <= mean.get_xdata()[0]


def test_latency_legacy_skips_missing_timings(trace_results, monkeypatch, capsys):
    (trace_results / viz.TRACE_METHODS[1] / 'manifest.json').write_text('{}', encoding='utf-8')
    monkeypatch.chdir(trace_results)
    assert open_loop.main(['--latency-plot-only', '--output-dir', str(trace_results)]) == 0
    assert 'lacks single-vehicle timing' in capsys.readouterr().out
    assert not (trace_results / 'figures').exists()


def test_trace_latency_requires_paired_samples(trace_results):
    path = trace_results / viz.TRACE_METHODS[1] / 'samples.csv'
    records = list(viz.rows(path))
    records[0]['expert_seed'] = 'different'
    viz.write_csv(path, records)
    with pytest.raises(ValueError, match='Unpaired TRACE latency'):
        viz._trace_timings(trace_results, 'L4_MU08-Fuel', ['straight'])
