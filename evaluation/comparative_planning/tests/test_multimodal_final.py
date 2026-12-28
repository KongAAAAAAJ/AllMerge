"""The four fixed cases must remain identifiable and independently readable."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest

from evaluation.comparative_planning.multimodal import final_export, load_scene, runner, v6


def fixed():
    return v6.read_json(Path(final_export.__file__).with_name('final_cases.json'))


def test_fixed_cases_require_exact_match():
    rows = fixed()
    catalog = [dict(r, truck=r['vehicle_index']+1) for r in rows]
    selected = final_export.select_cases(rows, catalog[::-1]+[dict(catalog[0], physical_case='L8_MU08-Fuel')])
    assert [r['folder'] for r in selected] == [
        '01_straight_L0_T1_S214', '02_curved_L4_T1_S586',
        '03_merge_in_L0_T1_S724', '04_merge_out_L8_T3_S1405']
    for bad in (catalog[:-1], catalog+catalog[:1], [dict(catalog[0], vehicle_index=2)]+catalog[1:],
                [dict(catalog[0], physical_case='L4_MU08-Fuel')]+catalog[1:]):
        with pytest.raises(ValueError):
            final_export.select_cases(rows, bad)
    with pytest.raises(ValueError):
        final_export.select_cases(rows[::-1], catalog)


def test_reject_incompatible_flags():
    for flags in ([], ['--v5'], ['--v6', '--smoke'], ['--v6', '--replot'], ['--v6', '--source-dir', '.']):
        with pytest.raises(SystemExit) as e:
            runner.main(['--final-only', *flags])
        assert e.value.code == 2


def test_portable_archive(tmp_path):
    cfg = runner.load_evaluation_config('evaluation/comparative_planning/config.yaml')[1]
    original = runner.resolve_path(cfg['multimodal_v6']['output_dir'])
    if not (original/'manifest.json').is_file():
        pytest.skip('Requires complete V6 data')
    out = tmp_path/'copy'
    (out/'figures').mkdir(parents=True)
    (out/'selection').mkdir()
    for path in ('manifest.json', 'selection/selected_cases.json', 'selection/alternative_cases.json'):
        shutil.copyfile(original/path, out/path)
    paper = out/'figures/multimodal_planning.pdf'
    paper.write_bytes(b'original')
    assert runner.main(['--v6', '--final-only', '--output-dir', str(out)]) == 0
    assert paper.read_bytes() == b'original'
    with zipfile.ZipFile(out/'final.zip') as archive:
        archive.extractall(tmp_path/'portable')
    portable = tmp_path/'portable/final'
    assert (portable/'final.pdf').read_bytes() == (out/'figures/final.pdf').read_bytes()
    subprocess.run([sys.executable, '-I', '-B', str(portable/'load_scene.py')], cwd=tmp_path, check=True)
    cases = json.loads((portable/'final_cases.json').read_text(encoding='utf8'))
    assert [(r['episode_index'], r['frame_index'], r['task_modes']) for r in cases] == [
        (5, 4, 10), (54, 13, 10), (22, 47, 7), (113, 4, 10)]
    for row in cases:
        folder = portable/row['folder']
        for prefix, count in [('candidate', 1230), ('selected', 123), ('background', 328), ('replay', 451)]:
            assert len(load_scene.read_csv(folder/f'{prefix}_trajectories.csv')) == count
    (folder/'scene.json').write_text('{}')
    with pytest.raises(ValueError, match='Checksum'):
        load_scene.load_scene(folder)
