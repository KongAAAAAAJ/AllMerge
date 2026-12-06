from pathlib import Path
import argparse
import numpy as np


def stats(name, times):
    times = np.asarray(times, dtype=float)
    print(f"\n[{name}] count={len(times)}")
    if len(times) < 2:
        return
    d = np.diff(times)
    print(
        "  dt(s): median={:.6f}, mean={:.6f}, min={:.6f}, max={:.6f}, p10={:.6f}, p90={:.6f}".format(
            np.median(d), np.mean(d), np.min(d), np.max(d),
            np.quantile(d, .1), np.quantile(d, .9)
        )
    )
    print("  approximate_rate_hz={:.3f}".format(1.0 / np.median(d)))


def read_frames(folder, sync_to_index, pose_times):
    records = []
    unmatched = []
    for path in sorted(folder.glob("*.json")):
        try:
            key_s, stamp_s = path.stem.split("_")
            key, stamp_ns = int(key_s), int(stamp_s)
        except Exception:
            print(f"[WARN] unexpected filename: {path.name}")
            continue
        t_file = stamp_ns * 1e-9
        if key not in sync_to_index:
            unmatched.append((key, path.name, t_file))
            continue
        idx = sync_to_index[key]
        t_pose = float(pose_times[idx])
        records.append((key, idx, t_file, t_pose, t_file - t_pose, path.name))
    records.sort(key=lambda x: x[2])
    return records, unmatched


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True, help="scene directory, e.g. G:/TruckDrive_Dataset/TruckDrive/scene_4_1")
    p.add_argument("--show", type=int, default=20)
    args = p.parse_args()
    scene = Path(args.scene)
    pose_file = scene / "poses" / "gt_trajectory.txt"
    poses = np.loadtxt(pose_file, skiprows=2, ndmin=2)
    if poses.shape[1] < 2:
        raise ValueError(f"unexpected pose shape: {poses.shape}")
    sync = poses[:, 0].astype(np.int64)
    pose_times = poses[:, 1].astype(float)
    if len(set(sync.tolist())) != len(sync):
        raise ValueError("duplicate pose sync keys")
    sync_to_index = {int(k): i for i, k in enumerate(sync)}

    print(f"SCENE: {scene}")
    stats("POSE", pose_times)

    for label, sub in (("BOX", "bounding_boxes"), ("LANE", "lane_lines")):
        folder = scene / "annotations" / sub
        records, unmatched = read_frames(folder, sync_to_index, pose_times)
        file_times = [r[2] for r in records]
        stats(label, file_times)
        print(f"  matched_sync_keys={len(records)}, unmatched_sync_keys={len(unmatched)}")
        if records:
            deltas = np.asarray([r[4] for r in records])
            pidx = np.asarray([r[1] for r in records], dtype=int)
            print(
                "  file_timestamp - matched_pose_timestamp(s): median={:.6f}, mean={:.6f}, min={:.6f}, max={:.6f}, max_abs={:.6f}".format(
                    np.median(deltas), np.mean(deltas), np.min(deltas), np.max(deltas), np.max(np.abs(deltas))
                )
            )
            if len(pidx) > 1:
                print("  matched_pose_index_delta: median={}, unique={}".format(
                    float(np.median(np.diff(pidx))), sorted(set(np.diff(pidx).tolist()))[:20]
                ))
            print("  first matched records:")
            print("    sync  pose_idx  file_time_s  pose_time_s  delta_s  filename")
            for r in records[:args.show]:
                print("    {:4d}  {:8d}  {:11.6f}  {:11.6f}  {:+.6f}  {}".format(*r[:5], r[5]))
        if unmatched:
            print("  first unmatched:")
            for x in unmatched[:args.show]:
                print(f"    sync={x[0]} file_time={x[2]:.6f} file={x[1]}")


if __name__ == "__main__":
    main()
