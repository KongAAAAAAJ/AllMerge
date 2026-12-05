"""Save compact Cab/Trailer trajectory, motion, control and articulation plots."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def save_diagnostics(payload: dict, simulation: dict, errors: dict, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    time_s = np.arange(41, dtype=np.float64) * 0.1

    fig, ax = plt.subplots(figsize=(9, 7))
    cab_gt, cab_sim = payload["cab_gt_local"], simulation["cab_pose_local"]
    trailer_gt, trailer_sim = payload["trailer_gt_local"], simulation["trailer_pose_local"]
    ax.plot(cab_gt[:, 0], cab_gt[:, 1], label="TruckDrive Cab GT", linewidth=2)
    ax.plot(cab_sim[:, 0], cab_sim[:, 1], "--", label="TruckSim Cab")
    ax.plot(trailer_gt[:, 0], trailer_gt[:, 1], label="TruckDrive Trailer GT", linewidth=2)
    ax.plot(trailer_sim[:, 0], trailer_sim[:, 1], "--", label="TruckSim Trailer")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Longitudinal position [m]")
    ax.set_ylabel("Lateral position [m]")
    ax.set_title(f"TruckDrive vs TruckSim | frame {payload['frame_index']}")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "01_trajectory_comparison.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    axes[0].plot(time_s, errors["cab_position_error_m"])
    axes[0].set_ylabel("Cab XY error [m]")
    axes[1].plot(time_s, errors["cab_heading_error_deg"])
    axes[1].set_ylabel("Cab yaw error [deg]")
    axes[2].plot(time_s, errors["speed_error_mps"])
    axes[2].set_ylabel("Longitudinal speed error [m/s]")
    axes[3].plot(time_s, errors["lateral_speed_error_mps"])
    axes[3].set_ylabel("Lateral speed error [m/s]")
    axes[3].set_xlabel("Time [s]")
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "02_motion_errors.png", dpi=170)
    plt.close(fig)

    ref = payload["controls"]
    sim_ax = simulation["cab_ax_mps2"]
    sim_steer = simulation["front_steer_rad"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(time_s[1:], ref[:, 0], label="Reconstructed acceleration")
    axes[0].plot(time_s, sim_ax, "--", label="TruckSim acceleration")
    axes[0].set_ylabel("Acceleration [m/s²]")
    axes[1].plot(time_s[1:], np.rad2deg(ref[:, 1]), label="Reconstructed front steer")
    axes[1].plot(time_s, np.rad2deg(sim_steer), "--", label="TruckSim front steer")
    axes[1].set_ylabel("Front steering [deg]")
    axes[1].set_xlabel("Time [s]")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output / "03_control_tracking.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(time_s, np.rad2deg(payload["articulation_gt_rad"]), label="TruckDrive articulation GT")
    axes[0].plot(time_s, np.rad2deg(simulation["articulation_rad"]), "--", label="TruckSim articulation")
    axes[0].set_ylabel("Articulation [deg]")
    axes[1].plot(time_s, errors["trailer_position_error_m"])
    axes[1].set_ylabel("Trailer XY error [m]")
    if "cab_roll_deg" in simulation:
        axes[2].plot(time_s, simulation["cab_roll_deg"], label="TruckSim Cab roll")
    if "trailer_roll_deg" in simulation:
        axes[2].plot(time_s, simulation["trailer_roll_deg"], label="TruckSim Trailer roll")
    axes[2].set_ylabel("Roll response [deg]")
    axes[2].set_xlabel("Time [s]")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output / "04_articulated_dynamics.png", dpi=170)
    plt.close(fig)
