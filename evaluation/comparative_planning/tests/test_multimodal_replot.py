"""Layout and data contracts for the standalone manuscript figure."""
import numpy as np
import pytest
from PIL import Image

from evaluation.comparative_planning.multimodal import final_replot as replot


def test_panel_letters_below_both_axes(monkeypatch):
    def cases(_):
        for name in replot.SCENES:
            yield dict(scenario=name, physical_case='L0', truck=1, task_modes=7, valid_modes=10), None, None

    monkeypatch.setattr(replot, 'read_cases', cases)
    monkeypatch.setattr(replot, 'draw_series', lambda *args: None)
    fig = replot.make_figure(None)
    texts = {t.get_text(): t for t in fig.texts}
    assert len(fig.axes) == 12
    for i, letter in enumerate('abcd'):
        road, offset, speed = fig.axes[i * 3:i * 3 + 3]
        label = texts[f'({letter})']
        x, y = label.get_position()
        assert x == pytest.approx(road.get_position().x0 + road.get_position().width / 2)
        assert x == pytest.approx(.25 + (i % 2) * .5)
        assert y < min(offset.get_position().y0, speed.get_position().y0)
        assert y == pytest.approx(texts['(a)' if i < 2 else '(c)'].get_position()[1])
        assert label.get_ha() == 'center' and label.get_fontsize() == 9


def test_replot_saved_plans(tmp_path):
    source = replot.default_source()
    if not (source / 'final_cases.csv').is_file():
        pytest.skip('Requires portable V6 scenes')
    fig = replot.make_figure(source)
    fig.canvas.draw()
    for i, (scene, data, offsets) in enumerate(replot.read_cases(source)):
        road, lateral, speed = fig.axes[i * 3:i * 3 + 3]
        ego = scene['vehicle_index']
        assert road.get_aspect() == 1
        for ax in (road, lateral, speed):
            lines = {line.get_gid(): line for line in ax.lines if line.get_gid()}
            assert set(lines) == {'final'} | {f'candidate-{j}' for j in range(10)}
            for key, line in lines.items():
                xy = line.get_xydata()
                assert xy.shape == (41, 2)
                assert np.all(xy >= ax.viewLim.min) and np.all(xy <= ax.viewLim.max)
                if key != 'final':
                    assert line.is_dashed() == (not data['task_feasible'][ego, int(key.split('-')[1])])
            if ax is lateral:
                np.testing.assert_allclose(lines['final'].get_ydata(), offsets[-1])
            if ax is speed:
                np.testing.assert_allclose(lines['final'].get_ydata(), data['selected_final_velocity'][ego])
    replot.export(fig, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {'final_sci.pdf', 'final_sci.png', 'final_sci_gray.png'}
    with Image.open(tmp_path / 'final_sci_gray.png') as gray:
        assert gray.mode == 'L' and round(gray.info['dpi'][0]) == 600
    replot.load_scene.check_files(source)
