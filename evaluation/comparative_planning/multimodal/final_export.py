"""Freeze four existing V6 cases without changing the V6 ranking, galleries or inference."""
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from . import load_scene, scene_data, v5, v6
from .runner import resolve_path, save_json, sha256_file, write_csv
from .v6_selection import identity

PROTOCOL = 'trace_multimodal_final_v1'
SCENES = ('straight', 'curved', 'merge_in', 'merge_out')
FRAME = ('physical_case', 'scenario', 'archive_index', 'sample_index', 'episode_index',
         'frame_index', 'reference_sha256')


def select_cases(requests, catalog):
    if not isinstance(requests, list) or [r['scenario'] for r in requests] != list(SCENES):
        raise ValueError(f'Expected one case per scenario, in order: {SCENES}')
    cases = []
    for n, req in enumerate(requests, 1):
        if any(type(req[k]) is not int for k in ('vehicle_index', 'archive_index')):
            raise ValueError('Expected integer vehicle_index and archive_index')
        load, sample, vehicle = identity(req)
        matches = [r for r in catalog if identity(r) == identity(req) and r['scenario'] == req['scenario']]
        if len(matches) != 1 or matches[0]['truck'] != vehicle+1:
            raise ValueError(f'Expected exactly one V6 case matching {req}')
        folder = f"{n:02d}_{req['scenario']}_{load.split('_')[0]}_T{vehicle+1}_S{sample}"
        cases.append(dict(matches[0], folder=folder))
    return cases


def verified(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f'Source checksum mismatch: {path}')
    return path


def read_frames(path, wanted):
    groups = {i: [] for i in wanted}
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            i = int(row['archive_index'])
            if i in groups:
                groups[i].append(row)
    return groups


def save_episode(folder, dataset, row, index, data):
    records = v6.read_json(dataset/'manifest.json')['accepted']
    rec, = [r for r in records if r['episode_index'] == row['episode_index']]
    if (rec['seed'] != int(index['expert_seed']) or
            any(rec[k] != row[k] for k in ('scenario', 'physical_case'))):
        raise ValueError('Episode does not match prediction frame')
    for sub, checksum, name in [('episodes', 'raw_sha256', 'expert_episode.npz'),
                                ('truth', 'truth_sha256', 'actor_truth.npz')]:
        shutil.copyfile(dataset/sub/rec['name'], folder/name)
        verified(folder/name, rec[checksum])
    k = row['frame_index']
    with np.load(folder/'actor_truth.npz', allow_pickle=False) as observed:
        np.testing.assert_allclose(observed['progress_reference'], data['reference_xy'])
        if str(observed['network_json']) != str(data['road_geometry']):
            raise ValueError('Road network does not match prediction frame')
        t = observed['time_s']
        vehicles = scene_data.write_tables(folder, data, observed['states'][k:k+41], row['vehicle_index'])
    return dict(episode=rec, vehicles=vehicles, episode_frames=len(t), episode_start_s=t[0],
                episode_end_s=t[-1], replay_start_s=t[k], replay_end_s=t[k+40])


def export_load(root, cases, source, inference):
    result = resolve_path(source['source'])
    manifest = v6.read_json(verified(result/'manifest.json', source['manifest_sha256']))
    meta = manifest['inference']
    if any(meta[k] != inference[k] for k in v6.COMMON):
        raise ValueError('Inconsistent V6 inference settings')
    predictions = resolve_path(manifest['source'])/'predictions'
    dataset = resolve_path(meta['dataset'])
    verified(dataset/'manifest.json', meta['dataset_manifest_sha256'])
    wanted = [r['archive_index'] for r in cases]
    ids = read_frames(verified(predictions/'sample_index.csv', source['index_sha256']), wanted)
    samples = read_frames(verified(result/'metrics/sample_metrics.csv', source['sample_sha256']), wanted)
    labels = read_frames(verified(result/'metrics/candidate_metrics.csv', source['candidate_sha256']), wanted)
    # Decompress each V1 field once per load. Keep only the requested frames.
    with np.load(verified(predictions/'candidate_predictions.npz', source['archive_sha256']),
                 allow_pickle=False) as archive:
        frames = {name: archive[name][wanted] for name in archive.files}
    for j, row in enumerate(cases):
        i, focus = row['archive_index'], row['vehicle_index']
        index, = ids[i]
        if any(str(row[k]) != index[k] for k in FRAME) or any(
                r[k] != index[k] for r in samples[i]+labels[i] for k in FRAME):
            raise ValueError(f'Frame mismatch at {identity(row)}')
        metrics = sorted(samples[i], key=lambda r: int(r['vehicle_index']))
        modes = sorted(labels[i], key=lambda r: (int(r['vehicle_index']), int(r['mode_index'])))
        if [int(r['vehicle_index']) for r in metrics] != [0, 1, 2] or len(modes) != 30:
            raise ValueError(f'Incomplete metrics at {identity(row)}')
        data = {name: values[j] for name, values in frames.items()}
        data.update(time_s=np.asarray(meta['time_s']),
                    task_feasible=np.array([r['task_feasible'] == 'True' for r in modes]).reshape(3, 10),
                    reference_xy=np.asarray(json.loads(str(data['progress_reference']))))
        if (row['selected_mode'] != data['selected_mode'][focus] or
                row['valid_modes'] != data['mode_valid_mask'][focus].sum() or
                row['task_modes'] != data['task_feasible'][focus].sum()):
            raise ValueError(f'Incorrect mode metadata at {identity(row)}')
        folder = root/row['folder']
        folder.mkdir()
        write_csv(folder/'candidate_metrics.csv', modes)
        write_csv(folder/'sample_metrics.csv', metrics)
        episode = save_episode(folder, dataset, row, index, data)
        np.savez_compressed(folder/'planning_data.npz', **data)
        navigation = {k: data[k].tolist() for k in ('current_lane', 'target_lane', 'navigation_target')}
        save_json(folder/'scene.json', dict(
            row, protocol=PROTOCOL, **episode, **navigation, index=index, source=source,
            inference=inference, dt_s=.1, horizon_steps=40, truth_columns=scene_data.TRUTH,
            state_columns=scene_data.STATE, control_columns=['acceleration_mps2', 'steering_rad'],
            coordinates='Source world XY in metres, yaw in radians, forward=(cos(yaw), sin(yaw)). '
                        'No CARLA map alignment applied.'))
        shutil.copyfile(load_scene.__file__, folder/'load_scene.py')

def file_hashes(folder):
    return {p.relative_to(folder).as_posix(): sha256_file(p) for p in sorted(folder.rglob('*'))
            if p.is_file() and p != folder/'manifest.json'}


def render_saved(root, cases, manifest):
    from .v2_report import render

    frames, rows = [], []
    for j, row in enumerate(cases):
        with np.load(root/row['folder']/'planning_data.npz', allow_pickle=False) as raw:
            frames.append({k: raw[k] for k in (*v5.ARRAYS, 'task_feasible')})
        rows.append(dict(row, archive_index=j, sample_label=row['archive_index']))
    data = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
    data['offsets'] = {}
    v5.restore_offsets(data, rows, manifest['diversity'])
    style = manifest['visualization']
    render(root/'final.pdf', [('TRACE', SCENES, rows)], data, style)
    for r in rows:
        folder = root/r['folder']
        render(folder/'scene.pdf', [('TRACE', [r['scenario']], [r])], {r['physical_case']: data},
               style, extra=True, individual=True, by_load=True)
        offsets = data['offsets'][r['archive_index'], r['vehicle_index']]
        write_csv(folder/'focus_offsets.csv', (
            dict(time_s=t/10, **{f'mode_{i}': v for i, v in enumerate(column[:-1])}, final=column[-1])
            for t, column in enumerate(offsets.T)))
        save_json(folder/'manifest.json', dict(protocol=PROTOCOL, files=file_hashes(folder)))
        load_scene.load_scene(folder)


def build(root, cases, manifest):
    for load in dict.fromkeys(r['physical_case'] for r in cases):
        print(f'Extracting {load}', flush=True)
        export_load(root, [r for r in cases if r['physical_case'] == load],
                    manifest['sources'][load], manifest['inference'])
    render_saved(root, cases, manifest)
    save_json(root/'final_cases.json', cases)
    fields = ('folder', 'scenario', 'physical_case', 'truck', 'archive_index', 'vehicle_index',
              'episode_index', 'frame_index', 'task_modes', 'valid_modes', 'selected_mode')
    write_csv(root/'final_cases.csv', ({k: r[k] for k in fields} for r in cases))
    shutil.copyfile(load_scene.__file__, root/'load_scene.py')
    shutil.copyfile(Path(__file__).with_name('final_readme.md'), root/'README.md')
    save_json(root/'manifest.json', dict(protocol=PROTOCOL, visualization=manifest['visualization'],
                                        diversity=manifest['diversity'], files=file_hashes(root)))
    load_scene.check_files(root)


def run(config, args):
    out = resolve_path(args.output_dir or config['output_dir'])
    manifest = v6.read_json(out/'manifest.json')
    if manifest['protocol'] != v6.VERSION or manifest['status'] != 'complete':
        raise ValueError('Run --v6 first to create a complete catalog')
    requests = resolve_path(args.case_list) if args.case_list else Path(__file__).with_name('final_cases.json')
    catalog = (v6.read_json(out/'selection/selected_cases.json') +
               v6.read_json(out/'selection/alternative_cases.json'))
    cases = select_cases(v6.read_json(requests), catalog)
    dest = out/'final'
    if dest.exists() and v6.read_json(dest/'manifest.json').get('protocol') != PROTOCOL:
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)/'final'
        stage.mkdir()
        build(stage, cases, manifest)
        archive = shutil.make_archive(str(stage), 'zip', tmp, 'final')
        # Copy so new files inherit the output directory's access rules on Windows,
        # rather than retaining the private permissions of TemporaryDirectory.
        shutil.copytree(stage, dest, dirs_exist_ok=True)
        shutil.copyfile(archive, out/'final.zip')
        shutil.copyfile(dest/'final.pdf', out/'figures/final.pdf')
    print(f"Saved {out/'figures/final.pdf'}, {dest} and {out/'final.zip'}")
