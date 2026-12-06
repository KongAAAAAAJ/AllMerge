from __future__ import annotations

import argparse
import csv
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def read_pose(path: Path):
    syncs, times = [], []
    with path.open('r', encoding='utf-8-sig') as f:
        for line_no, line in enumerate(f, 1):
            s = line.strip()
            if not s or line_no <= 2:
                continue
            parts = s.split()
            try:
                syncs.append(int(float(parts[0])))
                times.append(float(parts[1]))
            except (ValueError, IndexError):
                raise ValueError(f'invalid pose row {line_no}: {s[:100]}')
    if not syncs:
        raise ValueError('no pose rows')
    if len(syncs) != len(set(syncs)):
        raise ValueError('duplicate pose sync keys')
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('pose timestamps are not strictly increasing')
    return set(syncs), len(syncs)


def inspect_json_dir(directory: Path, pose_sync: set[int]):
    if not directory.is_dir():
        return {'exists': False, 'count': 0, 'valid': 0, 'bad': 0,
                'syncs': set(), 'issues': ['directory_missing']}
    files = sorted(directory.glob('*.json'))
    if not files:
        return {'exists': True, 'count': 0, 'valid': 0, 'bad': 0,
                'syncs': set(), 'issues': ['no_json_files']}
    syncs, issues, valid = [], [], 0
    for p in files:
        parts = p.stem.split('_')
        if len(parts) != 2 or not all(x.isdigit() for x in parts):
            issues.append(f'invalid_name:{p.name}')
            continue
        key = int(parts[0])
        syncs.append(key)
        if key not in pose_sync:
            issues.append(f'sync_not_in_pose:{p.name}')
        try:
            json.loads(p.read_text(encoding='utf-8'))
            valid += 1
        except Exception as e:
            issues.append(f'invalid_json:{p.name}:{type(e).__name__}')
    duplicates = sorted(k for k, n in Counter(syncs).items() if n > 1)
    if duplicates:
        issues.append('duplicate_sync:' + ','.join(map(str, duplicates[:10])))
    return {'exists': True, 'count': len(files), 'valid': valid,
            'bad': len(files) - valid, 'syncs': set(syncs), 'issues': issues}


def inspect_annotation_zip(path: Path):
    if not path.is_file():
        return {'exists': False, 'valid_zip': None, 'bbox_json': None,
                'lane_json': None, 'error': ''}
    try:
        with zipfile.ZipFile(path) as zf:
            bad_member = zf.testzip()
            names = [n.replace('\\', '/') for n in zf.namelist() if n.lower().endswith('.json')]
            bbox = sum('/bounding_boxes/' in '/' + n for n in names)
            lanes = sum('/lane_lines/' in '/' + n for n in names)
            return {'exists': True, 'valid_zip': bad_member is None,
                    'bbox_json': bbox, 'lane_json': lanes,
                    'error': '' if bad_member is None else f'bad_member:{bad_member}'}
    except Exception as e:
        return {'exists': True, 'valid_zip': False, 'bbox_json': None,
                'lane_json': None, 'error': f'{type(e).__name__}:{e}'}


def inspect_scene(scene: Path):
    issues = []
    pose_file = scene / 'poses' / 'gt_trajectory.txt'
    calib_file = scene / 'calibrations' / 'calib_tf_tree_full.json'
    try:
        pose_sync, pose_count = read_pose(pose_file)
        pose_ok = True
    except Exception as e:
        pose_sync, pose_count, pose_ok = set(), 0, False
        issues.append('pose:' + str(e))

    try:
        if not calib_file.is_file():
            raise FileNotFoundError('calib_tf_tree_full.json missing')
        json.loads(calib_file.read_text(encoding='utf-8'))
        calib_ok = True
    except Exception as e:
        calib_ok = False
        issues.append('calibration:' + str(e))

    ann_root = scene / 'annotations'
    boxes = inspect_json_dir(ann_root / 'bounding_boxes', pose_sync)
    lanes = inspect_json_dir(ann_root / 'lane_lines', pose_sync)
    ann_zip = inspect_annotation_zip(scene / 'annotations.zip')

    if boxes['issues']:
        issues.extend('boxes:' + x for x in boxes['issues'][:5])
    if lanes['issues']:
        issues.extend('lanes:' + x for x in lanes['issues'][:5])

    lane_not_in_boxes = sorted(lanes['syncs'] - boxes['syncs'])
    if lane_not_in_boxes:
        issues.append('lane_sync_not_in_boxes:' + ','.join(map(str, lane_not_in_boxes[:10])))

    archive_has_unextracted_labels = (
        ann_zip['exists'] and ann_zip['valid_zip'] is True and (
            (isinstance(ann_zip['bbox_json'], int) and ann_zip['bbox_json'] > 0 and boxes['count'] == 0) or
            (isinstance(ann_zip['lane_json'], int) and ann_zip['lane_json'] > 0 and lanes['count'] == 0)
        )
    )
    if ann_zip['exists'] and ann_zip['valid_zip'] is False:
        status = 'ANNOTATION_ARCHIVE_CORRUPT'
    elif archive_has_unextracted_labels or ((not ann_root.exists()) and ann_zip['exists']):
        status = 'ANNOTATION_ARCHIVE_NOT_FULLY_EXTRACTED'
    elif (pose_ok and calib_ok and boxes['count'] >= 45 and lanes['count'] > 0
          and not boxes['issues'] and not lanes['issues'] and not lane_not_in_boxes):
        status = 'P1_STRUCTURAL_CANDIDATE'
    elif pose_ok and calib_ok and boxes['count'] >= 45 and lanes['count'] == 0:
        status = 'BOX_ONLY'
    elif pose_ok and boxes['count'] == 0 and lanes['count'] == 0:
        status = 'POSE_ONLY_OR_UNANNOTATED'
    elif not pose_ok:
        status = 'NO_OR_INVALID_POSE'
    else:
        status = 'PARTIAL_OR_INVALID'

    return {
        'scene_id': scene.name,
        'status': status,
        'pose_frames': pose_count,
        'box_json': boxes['count'],
        'box_valid_json': boxes['valid'],
        'lane_json': lanes['count'],
        'lane_valid_json': lanes['valid'],
        'calibration_ok': int(calib_ok),
        'annotation_zip_exists': int(ann_zip['exists']),
        'annotation_zip_valid': '' if ann_zip['valid_zip'] is None else int(ann_zip['valid_zip']),
        'zip_box_json': '' if ann_zip['bbox_json'] is None else ann_zip['bbox_json'],
        'zip_lane_json': '' if ann_zip['lane_json'] is None else ann_zip['lane_json'],
        'lane_sync_not_in_boxes': len(lane_not_in_boxes),
        'issues': ' | '.join(issues[:12]),
    }


def main():
    ap = argparse.ArgumentParser(description='Compact read-only TruckDrive scene audit.')
    ap.add_argument('--root', required=True, help='TruckDrive root, e.g. G:\\TruckDrive_Dataset\\TruckDrive')
    ap.add_argument('--output-dir', default='truckdrive_audit_summary', help='Report directory; raw dataset is never modified')
    args = ap.parse_args()

    root = Path(args.root)
    if (root / 'TruckDrive').is_dir():
        root = root / 'TruckDrive'
    scenes = sorted((p for p in root.glob('scene_*') if p.is_dir()), key=lambda p: p.name)
    if not scenes:
        raise SystemExit(f'No scene_* directories under {root}')

    rows = [inspect_scene(p) for p in scenes]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    fields = list(rows[0])
    with (out / 'scene_audit.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    counts = Counter(r['status'] for r in rows)
    groups = defaultdict(Counter)
    for r in rows:
        group = '_'.join(r['scene_id'].split('_')[:2])
        groups[group][r['status']] += 1

    p1_ids = [r['scene_id'].removeprefix('scene_') for r in rows if r['status'] == 'P1_STRUCTURAL_CANDIDATE']
    (out / 'p1_structural_candidate_scene_ids.txt').write_text(' '.join(p1_ids) + '\n', encoding='utf-8')
    summary = {
        'root': str(root.resolve()),
        'total_scenes': len(rows),
        'status_counts': dict(counts),
        'groups': {k: dict(v) for k, v in sorted(groups.items())},
        'p1_structural_candidate_scene_ids': p1_ids,
        'note': 'Structural candidates only. P1 preprocessing still performs timestamp continuity, map freshness, ego-body and window-quality checks.'
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    print(f'ROOT: {root}')
    print(f'TOTAL_SCENES: {len(rows)}')
    print('\nSTATUS SUMMARY')
    for k, v in sorted(counts.items()):
        print(f'  {k}: {v}')
    print('\nGROUP SUMMARY')
    keys = sorted({k for c in groups.values() for k in c})
    print('  group       ' + '  '.join(f'{k:>28}' for k in keys))
    for group, c in sorted(groups.items()):
        print('  ' + group.ljust(12) + '  '.join(f'{c.get(k, 0):28d}' for k in keys))
    print('\nP1_STRUCTURAL_CANDIDATES: ' + str(len(p1_ids)))
    print('P1_SCENE_IDS: ' + ' '.join(p1_ids[:80]) + (' ...' if len(p1_ids) > 80 else ''))
    print('\nREPORTS:')
    print('  ' + str((out / 'summary.json').resolve()))
    print('  ' + str((out / 'scene_audit.csv').resolve()))
    print('  ' + str((out / 'p1_structural_candidate_scene_ids.txt').resolve()))
    print('NOTE: read-only audit; raw dataset files were not modified.')


if __name__ == '__main__':
    main()
