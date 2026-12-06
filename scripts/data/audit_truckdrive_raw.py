from pathlib import Path
import argparse
import json


def read_pose_sync(path: Path):
    rows = []
    with path.open('r', encoding='utf-8-sig') as f:
        for line_no, line in enumerate(f, 1):
            s = line.strip()
            if not s or line_no <= 2:
                continue
            parts = s.split()
            try:
                rows.append(int(float(parts[0])))
            except (ValueError, IndexError):
                raise ValueError(f'invalid pose row {line_no}: {s[:100]}')
    if not rows:
        raise ValueError('no pose rows')
    if len(rows) != len(set(rows)):
        raise ValueError('duplicate pose sync keys')
    return set(rows)


def inspect_frames(scene: Path, folder: str, pose_sync: set):
    d = scene / 'annotations' / folder
    if not d.is_dir():
        return 0, [f'missing directory: annotations/{folder}']
    files = sorted(d.glob('*.json'))
    issues = []
    if not files:
        issues.append(f'no JSON files: annotations/{folder}')
        return 0, issues
    syncs = []
    for p in files:
        parts = p.stem.split('_')
        if len(parts) != 2 or not all(x.isdigit() for x in parts):
            issues.append(f'invalid filename: {p.name}')
            continue
        sync = int(parts[0])
        syncs.append(sync)
        if sync not in pose_sync:
            issues.append(f'sync {sync} not found in pose timeline ({p.name})')
        try:
            json.loads(p.read_text(encoding='utf-8'))
        except Exception as e:
            issues.append(f'invalid JSON {p.name}: {e}')
    seen = set()
    dup = sorted({x for x in syncs if x in seen or seen.add(x)})
    if dup:
        issues.append(f'duplicate sync keys: {dup[:20]}')
    return len(files), issues


def main():
    ap = argparse.ArgumentParser(description='Read-only audit of raw TruckDrive scene folders')
    ap.add_argument('--root', required=True)
    args = ap.parse_args()
    root = Path(args.root)
    if (root / 'TruckDrive').is_dir():
        root = root / 'TruckDrive'
    scenes = sorted(p for p in root.glob('scene_*') if p.is_dir())
    if not scenes:
        raise SystemExit(f'No scene_* directories under {root}')
    valid = []
    print(f'ROOT: {root}')
    print(f'SCENES: {len(scenes)}')
    print('=' * 100)
    for scene in scenes:
        issues = []
        pose = scene / 'poses' / 'gt_trajectory.txt'
        calib = scene / 'calibrations' / 'calib_tf_tree_full.json'
        if not pose.is_file():
            issues.append('missing poses/gt_trajectory.txt')
            pose_sync = set()
        else:
            try:
                pose_sync = read_pose_sync(pose)
            except Exception as e:
                pose_sync = set()
                issues.append(f'pose error: {e}')
        if not calib.is_file():
            issues.append('missing calibrations/calib_tf_tree_full.json')
        else:
            try:
                json.loads(calib.read_text(encoding='utf-8'))
            except Exception as e:
                issues.append(f'invalid calibration JSON: {e}')
        counts = {}
        for folder in ('bounding_boxes', 'lane_lines'):
            n, errs = inspect_frames(scene, folder, pose_sync)
            counts[folder] = n
            issues.extend(errs)
        status = 'PASS' if not issues else 'FAIL'
        if not issues:
            valid.append(scene.name)
        print(f'[{status}] {scene.name}: poses={len(pose_sync)}, boxes={counts.get("bounding_boxes",0)}, lanes={counts.get("lane_lines",0)}')
        for issue in issues:
            print(f'       - {issue}')
    print('=' * 100)
    print(f'VALID_SCENES={len(valid)}')
    print('VALID_SCENE_IDS=' + ' '.join(x.removeprefix('scene_') for x in valid))
    print('NOTE: read-only audit; no source files were modified.')

if __name__ == '__main__':
    main()
