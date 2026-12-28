"""Create paper examples and per-scenario PDF galleries from V1 poses and V2 labels."""
import json

import numpy as np

from . import metrics
from .offline import IDENTITY, flag, inputs, plan_groups, read_rows
from .runner import PROTOCOL, resolve_path, save_json, sha256_file, write_csv
from .v5_selection import choose

VERSION = 'trace_multimodal_v5'
LABELS = ('change_required', 'final_task_feasible', 'final_platoon_safe', 'common_reference')
MEASURES = ('final_entry_s', 'task_lateral_m', 'task_velocity_mps', 'task_entry_spread_s',
            'lane_half_width', 'projection_delta_m')
ARRAYS = ('candidate_poses_world', 'candidate_longitudinal_velocity', 'selected_mode',
          'selected_nominal_pose', 'selected_final_pose', 'selected_final_velocity', 'origins',
          'navigation_target', 'vehicle_dimensions', 'background_future_poses', 'road_geometry',
          'mode_valid_mask', 'progress_reference')


def load_cases(src, source):
    meta = source['inference']
    v1 = resolve_path(source['source'])
    folder = v1/'predictions'
    archive, index = folder/'candidate_predictions.npz', folder/'sample_index.csv'
    if (meta['protocol'] != PROTOCOL or sha256_file(v1/'manifest.json') != source['source_manifest_sha256']
            or sha256_file(archive) != meta['archive_sha256'] or sha256_file(index) != meta['index_sha256']):
        raise ValueError('V1 archive or index does not match V2')
    ids = list(read_rows(index, [k for k in IDENTITY if k != 'vehicle_index']))
    with np.load(archive, allow_pickle=False) as z:
        data = {k: z[k] for k in ARRAYS}
    n = meta['frames']
    if (len(ids) != n or any(len(v) != n for v in data.values())
            or data['mode_valid_mask'].shape != (n, 3, 10)
            or data['candidate_poses_world'].shape != (n, 3, 10, 41, 3)):
        raise ValueError('Incomplete V1 archive')
    data['task_feasible'] = np.zeros((n, 3, 10), bool)
    data['offsets'] = {}
    settings = meta['settings']
    groups = {(case, scene): [] for case in settings['physical_cases'] for scene in settings['scenarios']}
    for record, modes in plan_groups(src/'metrics', n, LABELS + MEASURES + ('selected_mode',)):
        # The frame identity is still used to validate the other two trucks.
        row = record.copy()
        i, j = int(row['archive_index']), int(row['vehicle_index'])
        if any(row[k] != value for k, value in ids[i].items()):
            raise ValueError(f'V1/V2 identity mismatch at frame {i}')
        valid, task = data['mode_valid_mask'][i, j].astype(bool), data['task_feasible'][i, j]
        for mode in modes:
            k = int(mode['mode_index'])
            task[k] = flag(mode['task_feasible'])
            if flag(mode['valid']) != valid[k] or (task[k] and not valid[k]):
                raise ValueError(f'Inconsistent candidate mask at {(i, j, k)}')
        for k in ('archive_index', 'vehicle_index', 'episode_index', 'frame_index', 'selected_mode',
                  'valid_modes', 'task_modes'):
            row[k] = int(row[k])
        if (task.sum() != row['task_modes'] or valid.sum() != row['valid_modes']
                or row['selected_mode'] != data['selected_mode'][i, j]):
            raise ValueError(f'V1/V2 mode mismatch at {(i, j)}')
        for k in LABELS + ('dar',):
            row[k] = flag(row[k])
        for k in MEASURES:
            row[k] = float(row[k]) if row[k] else None
        row['truck'] = j+1
        groups[row['physical_case'], row['scenario']].append(row)
    return data, groups


def restore_offsets(data, rows, cfg):
    """Reconstruct Frenet data only for plotted samples and verify both score inputs."""
    for r in rows:
        key = r['archive_index'], r['vehicle_index']
        xy = np.concatenate([data['candidate_poses_world'][key], data['selected_final_pose'][key][None]])
        xy = xy[..., :2].astype(float)
        d, good, reason = metrics.frenet(xy, str(data['progress_reference'][key[0]]))
        if d is None or not good.all():
            raise ValueError(f'Invalid common reference for {key}: {reason}')
        task = data['task_feasible'][key]
        vx = data['candidate_longitudinal_velocity'][key][:, 1:]
        check = metrics.diversity(xy[:-1, 1:], vx, task, task, cfg, d[:-1, 1:])
        if not check['distinct_safe_pair'] or any(
                not np.isclose(check[k], r['task_'+k]) for k in ('lateral_m', 'velocity_mps')):
            raise ValueError(f'Verification of feasible pair metrics failed for {key}')
        data['offsets'][key] = d


def publish(out, data, groups, galleries, main, settings, style):
    from .v2_report import render

    folder = out/'selection'
    folder.mkdir(parents=True, exist_ok=True)
    figures = out/'figures'
    figures.mkdir(exist_ok=True)
    cases, scenes = settings['physical_cases'], settings['scenarios']
    pages = [(case, scenes, [main[case, s] for s in scenes]) for case in cases]
    render(figures/'multimodal_planning.pdf', pages, data, style)
    index, ranked = [], []
    lines = ['# TRACE V5 — Scenario galleries', '',
             '[Main figure](figures/multimodal_planning.pdf) · [Case index](selection/case_index.csv) · '
             '[Main selection](selection/selected_cases.json)', '',
             'These examples illustrate feasible motion diversity. For population statistics use V4. '
             'The merge-in pool includes samples already on the target lane.', '',
             '| Load / scenario | Eligible | Episodes | Gallery | Main sample | Truck | Feasible |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for key, picks in galleries.items():
        case, scene = key
        selected = main[key]
        group = sorted(groups[key], key=lambda r: r['rank'] or float('inf'))
        ranked.extend(group)
        eligible = sum(r['rank'] is not None for r in group)
        episodes = len({r['episode_index'] for r in picks})
        fields = (f"{selected['archive_index']} | {selected['truck']} | {selected['task_modes']}/10"
                  if selected else '— | — | —')
        lines.append(f'| {case} / {scene} | {eligible} | {episodes} | {len(picks)} | {fields} |')
        if not picks:
            continue
        root = figures if len(cases) == 1 else figures/case
        singles = root/'individual'/scene
        singles.mkdir(parents=True, exist_ok=True)
        album = root/f'{scene}_candidates.pdf'
        pages = []
        for i in range(0, len(picks), 4):
            chunk = picks[i:i+4]
            pages.append((case, [scene]*len(chunk), chunk))
        print(f"{case} / {scene}: {len(picks)} cases, main {fields}", flush=True)
        render(album, pages, data, style, extra=True)
        for i, r in enumerate(picks):
            path = singles/f"{scene}_sample_{r['archive_index']}_truck_{r['truck']}.pdf"
            render(path, [(case, [scene], [r])], data, style, extra=True, individual=True)
            index.append(dict(r, is_main=r is selected, gallery_position=i+1, page=i//4+1, row=i%4+1,
                              album=album.relative_to(out).as_posix(), pdf=path.relative_to(out).as_posix()))
    write_csv(folder/'case_ranking.csv', ranked)
    write_csv(folder/'case_index.csv', index)
    save_json(folder/'selected_cases.json', [r for r in index if r['is_main']])
    save_json(folder/'alternative_cases.json', [r for r in index if not r['is_main']])
    lines += ['', 'Gallery order prioritizes one case per episode before repeat views. '
              'Rank refers to the original within-scenario quality order. '
              'See [all scores](selection/case_ranking.csv).']
    for album in dict.fromkeys(r['album'] for r in index):
        entries = [r for r in index if r['album'] == album]
        lines += ['', f"## [{entries[0]['physical_case']} / {entries[0]['scenario']}]({album})", '',
                  '| Page | Sample | Truck | Feasible | Lateral (m) | Speed (m/s) | Grade | Score |',
                  '|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in entries:
            lines.append(f"| {r['page']} | [{r['archive_index']}]({r['pdf']}) | {r['truck']} "
                         f"| {r['task_modes']}/10 | {r['task_lateral_m']:.3f} | {r['task_velocity_mps']:.3f} "
                         f"| {r['grade']} | {r['score']:.3f} |")
    (out/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf8')


def run(config, args):
    src, out, source, hashes = inputs(config, args, 'v5')
    v1 = resolve_path(source['source']).resolve()
    if out == v1 or v1 in out.parents or out in v1.parents:
        raise ValueError('Use a V5 directory separate from V1')
    overrides = []
    if args.case_list:
        overrides = json.loads(resolve_path(args.case_list).read_text(encoding='utf-8-sig'))
        if not isinstance(overrides, list):
            raise ValueError('--case-list expects a JSON array of main cases')
    data, groups = load_cases(src, source)
    galleries, main = choose(groups, config['selection'], overrides)
    rows = [r for picks in galleries.values() for r in picks]
    if not rows:
        raise ValueError('No qualifying V5 cases')
    restore_offsets(data, rows, source['settings']['diversity'])
    meta = source['inference']
    # Keep the entire 4 s marker visible inside the two time-series axes.
    style = dict(source['settings']['visualization'], endpoint_padding_s=.12)
    publish(out, data, groups, galleries, main, meta['settings'], style)
    info = dict(protocol=VERSION, source=str(src), source_sha256=hashes, archive_sha256=meta['archive_sha256'],
                frames=meta['frames'], smoke=meta['smoke'], settings=config, visualization=style,
                gallery_cases=len(rows), main_cases=sum(r is not None for r in main.values()),
                manual_cases=[{k: r[k] for k in ('physical_case', 'scenario', 'archive_index', 'vehicle_index')}
                              for r in overrides])
    save_json(out/'manifest.json', info)
    print(f'V5 complete: {len(rows)} cases, {out}')
