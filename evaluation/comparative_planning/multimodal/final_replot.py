"""Redraw the four exported TRACE scenes without running inference or changing the archive."""
import argparse
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch, Polygon, Rectangle
from matplotlib.transforms import blended_transform_factory
import numpy as np
from PIL import Image

from . import load_scene
from .metrics import network
from .runner import load_evaluation_config, resolve_path
from .visualization import SCENARIO_LABELS, draw_road, vehicle_box


SCENES = ('straight', 'curved', 'merge_in', 'merge_out')
WIDTH, HEIGHT = 180, 175  # mm
DPI = 600
STYLE = {
    'font.family': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 8, 'axes.titlesize': 8, 'axes.linewidth': .55,
    'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
    'text.color': '#18212B', 'axes.edgecolor': '#414B55', 'axes.labelcolor': '#18212B',
}
FINAL = dict(color='#163B65', lw=1.6, marker='o', ms=3.1, mec='white', mew=.45)
FEASIBLE = dict(color='#69A9CC', lw=.65, alpha=.8)
INFEASIBLE = dict(color='#D55E00', lw=.85, ls='--')
EGO, MEMBER, TRAFFIC = FINAL['color'], '#E6AB50', '#A5ADB5'
TARGET = dict(marker=(5, 1), ms=6.5, mfc='none', mec='#252525', mew=.85, ls='none')

NATURE_STYLE = {
    **STYLE, 'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 7,
    'axes.titlesize': 7.5, 'svg.fonttype': 'none',
}
NATURE_HEIGHT = 190
LATERAL_SCALE = 1.5
ZOOM_START = dict(straight=62, curved=65, merge_in=70, merge_out=61)
ZOOM_LENGTH, ZOOM_SPAN = 20, 6.5  # local map coordinates, metres
LANE = '#E4EFF4'
NATURE_LINES = (
    dict(FINAL, color='#173F5F', lw=1.4, ms=2.8),
    dict(color='#72AAC6', lw=.65),
    dict(color='#C4513C', lw=.8, ls='--'),
)
NATURE_VEHICLES = (NATURE_LINES[0]['color'], '#438D87', '#BDC4CA')


def default_source():
    settings = load_evaluation_config(Path(__file__).resolve().parents[1] / 'config.yaml')[1]
    return resolve_path(settings['multimodal_v6']['output_dir']) / 'final'


def read_cases(source):
    load_scene.check_files(source)
    rows = load_scene.read_csv(source / 'final_cases.csv')
    if tuple(row['scenario'] for row in rows) != SCENES:
        raise ValueError(f'Expected four scenes in order {SCENES}')
    for row in rows:
        folder = source / row['folder']
        scene, data, _, _ = load_scene.load_scene(folder)
        if any(str(scene[k]) != row[k] for k in row):
            raise ValueError(f'Scene metadata mismatch in {folder}')
        values = load_scene.read_csv(folder / 'focus_offsets.csv')
        np.testing.assert_allclose([float(v['time_s']) for v in values], data['time_s'])
        columns = [f'mode_{i}' for i in range(10)] + ['final']
        offsets = np.array([[float(v[k]) for v in values] for k in columns])
        yield scene, data, offsets


def draw_map(ax, data, ego, *, lane_half_width=None):
    """Transform all geometry into the same plan-aligned frame, in metres."""
    nature = lane_half_width is not None
    plan = data['selected_final_pose'][ego, :, :2]
    dx, dy = plan[-1] - plan[0]
    angle = np.arctan2(dy, dx)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])

    def view(xy):
        return (xy - plan[0]) @ rotation

    draw_road(ax, network(str(data['road_geometry'])), view)
    if nature:
        for patch in ax.patches:
            patch.set_facecolor('#F5F6F7')
        ref = view(data['reference_xy'])
        tangent = np.gradient(ref, axis=0)
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        # The reference includes the target lane's downstream continuation.
        edge = normal * lane_half_width
        ax.add_patch(Polygon(np.vstack([ref + edge, (ref - edge)[::-1]]),
                             fc=LANE, lw=0, zorder=.5))
    goal = view(data['navigation_target'][ego])
    paths = view(data['candidate_poses_world'][ego, :, :, :2])
    bounds = [view(plan), goal[None], paths[data['mode_valid_mask'][ego]].reshape(-1, 2)]
    current = np.vstack((data['origins'], data['background_future_poses'][:, 0]))
    boxes = [view(vehicle_box(pose, size)) for pose, size in zip(current, data['vehicle_dimensions'])]
    colors = NATURE_VEHICLES if nature else (EGO, MEMBER, TRAFFIC)
    for i, box in enumerate(boxes):
        color = colors[0 if i == ego else 1 if i < 3 else 2]
        ax.add_patch(Polygon(box, fc=color, ec='#414953', lw=.4, zorder=3))
        if i < 3:
            bounds.append(box)
            # A short cab divider marks the front without enlarging the truck.
            divider = .23 * box[[0, 1]] + .77 * box[[3, 2]]
            ax.plot(*divider.T, color='white', lw=.45, zorder=3)
    ax.plot(*goal, **(dict(TARGET, ms=5, mfc='white') if nature else TARGET), zorder=7)
    # Keep nearby traffic fully visible at the edges of the planning window.
    x = np.vstack(bounds)[:, 0]
    x0, x1 = x.min() - 5, x.max() + 6
    for box in boxes[3:]:
        left, right = box[:, 0].min(), box[:, 0].max()
        if left <= x1 and right >= x0:
            bounds.append(box)
            x0, x1 = min(x0, left - 1), max(x1, right + 1)
    y = np.vstack(bounds)[:, 1]
    if nature:
        # Pad wide bends to keep the outer road boundary below the inset.
        extra = max(0, (np.ptp(y) + 7) * 84 * LATERAL_SCALE / 24 - (x1 - x0))
        x0 -= extra / 2
        x1 += extra / 2
        height = (x1 - x0) * 35 / (84 * LATERAL_SCALE)
        bottom = y.max() + 5.5
        ax.set_ylim(bottom, bottom - height)
        ax.set_aspect(LATERAL_SCALE, adjustable='box')
    else:
        ax.set_ylim(y.max() + 5, y.min() - 5)
        ax.set_aspect('equal', adjustable='datalim')
    ax.set_xlim(x0, x1)
    ax.set_axis_off()
    transform = blended_transform_factory(ax.transData, ax.transAxes)
    xbar = x0 + 5
    ybar = .83 if nature else -.065
    tick = .03 if nature else .055
    ax.plot([xbar, xbar, xbar + 20, xbar + 20], [ybar + tick, ybar, ybar, ybar + tick],
            transform=transform, color='#333333', lw=.65, clip_on=False)
    ax.annotate('20 m', (xbar + 20, ybar + tick / 2), xycoords=transform, xytext=(3, 0),
                textcoords='offset points', annotation_clip=False, va='center')
    return paths, view(plan)


def draw_zoom(road, scenario):
    """Clip the original polylines to a common physical window, including edge crossings."""
    tracks = [line for line in road.lines if line.get_gid()]
    left = ZOOM_START[scenario]
    right = left + ZOOM_LENGTH
    samples = []
    for line in tracks:
        x, y = line.get_xydata().T
        samples.extend(y[(x >= left) & (x <= right)])
        for edge in (left, right):
            for j in np.flatnonzero((x[:-1] < edge) != (x[1:] < edge)):
                t = (edge - x[j]) / (x[j + 1] - x[j])
                samples.append(y[j] + t * (y[j + 1] - y[j]))
    if not samples or np.ptp(samples) > ZOOM_SPAN:
        raise ValueError(f'Check the {scenario} zoom window for these custom plans')
    top = (min(samples) + max(samples) - ZOOM_SPAN) / 2
    fig = road.figure
    box = road.get_position()
    width = 30
    height = width * ZOOM_SPAN * LATERAL_SCALE / ZOOM_LENGTH
    zoom = fig.add_axes([box.x1 - (width + 1) / WIDTH, box.y1 + (4.5 - height) / NATURE_HEIGHT,
                         width / WIDTH, height / NATURE_HEIGHT], label=f'{scenario}-zoom')
    zoom.set(xlim=(left, right), ylim=(top + ZOOM_SPAN, top), aspect=LATERAL_SCALE,
             xticks=[], yticks=[])
    zoom.spines[:].set(visible=True, linewidth=.5, color='#65737D', zorder=8)
    # Copy lane markings, omitting the scale bar and initial vehicle footprints.
    for line in road.lines:
        if line.get_zorder() == 1:
            zoom.plot(*line.get_data(), color='#D5DCE1', ls=line.get_linestyle(), lw=.4)
    final, good, bad = NATURE_LINES
    for line in tracks:
        style = bad if line.is_dashed() else good
        if line.get_gid() == 'final':
            style = dict(final, lw=1.2, ms=2.6, markevery=line.get_markevery())
        zoom.plot(*line.get_data(), **style, gid=line.get_gid(), zorder=line.get_zorder())
    road.add_patch(Rectangle((left, top), ZOOM_LENGTH, ZOOM_SPAN, fc='none', ec='#53616B',
                             lw=.5, ls=(0, (3, 2)), zorder=8, gid='zoom-window'))
    for side, x in enumerate((left, right)):
        road.add_artist(ConnectionPatch((side, 0), (x, top), zoom.transAxes, road.transData,
                                        color='#8D999F', lw=.4, zorder=2))


def draw_series(road, lateral, speed, scene, data, offsets, nature=False):
    ego = scene['vehicle_index']
    times = data['time_s']
    half = scene['lane_half_width']
    paths, plan = draw_map(road, data, ego, lane_half_width=half if nature else None)
    final, good, bad = NATURE_LINES if nature else (FINAL, FEASIBLE, INFEASIBLE)
    lateral.axhspan(-half, half, color=LANE if nature else '#F0F3F5', zorder=0)
    lateral.axhline(0, color='#88929B', ls='--', lw=.5)
    for mode in np.flatnonzero(data['mode_valid_mask'][ego]):
        feasible = data['task_feasible'][ego, mode]
        style = dict(good if feasible else bad, zorder=4 if feasible else 5,
                     gid=f'candidate-{mode}')
        road.plot(*paths[mode].T, **style)
        lateral.plot(times, offsets[mode], **style)
        speed.plot(times, data['candidate_longitudinal_velocity'][ego, mode], **style)
    style = dict(final, markevery=(10, 10), zorder=6, gid='final')
    road.plot(*plan.T, **style)
    lateral.plot(times, offsets[-1], **style)
    speed.plot(times, data['selected_final_velocity'][ego], **style)
    if nature:
        draw_zoom(road, scene['scenario'])
    for ax, title, limits, ticks in (
        (lateral, 'Lateral offset (m)', (-4.3, 4.3), [-4, -2, 0, 2, 4]),
        (speed, 'Longitudinal velocity (m/s)', (14, 28.5), [14, 18, 22, 26]),
    ):
        if nature and ax is speed:
            limits, ticks = (12, 28.5), [12, 16, 20, 24, 28]
        ax.set_title(title, pad=3)
        ax.set_xlabel('Time (s)', labelpad=1)
        ax.set_xticks(range(5))
        ax.set_xlim(0, 4.1)
        ax.set_yticks(ticks)
        ax.set_ylim(limits)
        ax.tick_params(length=2, width=.5, pad=2)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#DDE3E7', lw=.35)


def draw_panel(fig, slot, index, scene, data, offsets, nature=False):
    heights = [5, 35, 6, 24, 8, 4] if nature else [8, 21, 8.5, 25, 8.5, 4]
    grid = slot.subgridspec(6, 5, height_ratios=heights,
                            width_ratios=[5, 34.5, 9, 34.5, 1], hspace=0, wspace=0)
    header = grid[0, :].get_position(fig)
    fig.text(header.x0, header.y1, SCENARIO_LABELS[scene['scenario']],
             fontsize=8.5 if nature else 9, fontweight='bold', va='top')
    if not nature:
        load = scene['physical_case'].split('_')[0]
        fig.text(header.x0, header.y0, f"Truck {scene['truck']} · {load}", va='bottom')
        fig.text(header.x1, header.y0, f"{scene['task_modes']}/{scene['valid_modes']} feasible",
                 ha='right', va='bottom')
    road = fig.add_subplot(grid[1, :])
    lateral = fig.add_subplot(grid[3, 1])
    speed = fig.add_subplot(grid[3, 3])
    draw_series(road, lateral, speed, scene, data, offsets, nature)
    label = grid[-1, :].get_position(fig)
    fig.text(*label.get_points().mean(axis=0), f'({chr(97 + index)})',
             fontsize=9, fontweight='normal', ha='center', va='center')


def draw_legend(fig, nature=False):
    final, good, bad = NATURE_LINES if nature else (FINAL, FEASIBLE, INFEASIBLE)
    ego, member, traffic = NATURE_VEHICLES if nature else (EGO, MEMBER, TRAFFIC)
    lines = [Line2D([], [], **style, label=label) for style, label in (
        (final, 'Final plan'), (good, 'Feasible candidate'), (bad, 'Infeasible candidate'))]
    actors = [Patch(facecolor=color, edgecolor='#414953', lw=.4, label=label)
              for color, label in ((ego, 'Ego truck'), (member, 'Platoon member'), (traffic, 'Traffic'))]
    actors.append(Line2D([], [], **TARGET, label='Navigation target' if nature else 'Target'))
    if nature:
        lines.append(Patch(fc=LANE, label='Target lane'))
        fig.legend(handles=[item for pair in zip(lines, actors) for item in pair], loc='center',
                   bbox_to_anchor=(.5, 9 / NATURE_HEIGHT), ncol=4, frameon=False, handlelength=2,
                   columnspacing=2, handletextpad=.6, labelspacing=.95)
        return
    for handles, y in ((lines, 12), (actors, 5)):
        fig.legend(handles=handles, loc='center', bbox_to_anchor=(.5, y / HEIGHT),
                   ncol=len(handles), frameon=False, handlelength=2, handletextpad=.6,
                   columnspacing=1.7, borderpad=0)


def make_figure(source, *, nature=False):
    with mpl.rc_context(NATURE_STYLE if nature else STYLE):
        return _build_figure(source, nature)


def _build_figure(source, nature):
    height = NATURE_HEIGHT if nature else HEIGHT
    fig = Figure(figsize=(WIDTH / 25.4, height / 25.4), dpi=150)
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(3, 3, width_ratios=[84, 6, 84],
                            height_ratios=[82, 6, 82] if nature else [75, 5, 75],
                            left=3 / WIDTH, right=1 - 3 / WIDTH, top=1 - 2 / height,
                            bottom=18 / height, hspace=0, wspace=0)
    for i, case in enumerate(read_cases(source)):
        draw_panel(fig, grid[2 * (i // 2), 2 * (i % 2)], i, *case, nature=nature)
    draw_legend(fig, nature)
    return fig


def audit_alignment(fig, directory):
    """Compare like axes across the four nested grids at the final print size."""
    from audit_panel_alignment import require_matplotlib_panel_alignment

    directory.mkdir(parents=True, exist_ok=True)
    roles = ('road', 'offset', 'speed', 'zoom')
    ids = [f'{panel}-{role}' for panel in 'abcd' for role in roles]
    rows = [[f'{p}-{role}' for p in pair] for pair in ('ab', 'cd') for role in roles]
    cols = [[f'{p}-{role}' for p in pair] for pair in ('ac', 'bd') for role in roles]
    rows.extend([[f'{p}-offset', f'{p}-speed'] for p in 'abcd'])
    require_matplotlib_panel_alignment(
        fig, panel_ids=ids, row_groups=rows, column_groups=cols, strict=True,
        json_out=directory / 'final_nature.alignment.json', tolerance_pt=1.5,
        gutter_tolerance_pt=1.5)


def export(fig, destination, *, nature=False, audit_dir=None):
    destination.mkdir(parents=True, exist_ok=True)
    stem = 'final_nature' if nature else 'final_sci'
    png = destination / f'{stem}.png'
    with mpl.rc_context(NATURE_STYLE if nature else STYLE):
        if nature and audit_dir is not None:
            audit_alignment(fig, audit_dir)
        fig.savefig(destination / f'{stem}.pdf',
                    metadata={'CreationDate': None, 'Title': 'TRACE multimodal planning'})
        if nature:
            fig.savefig(destination / f'{stem}.svg', metadata={'Date': None})
        fig.savefig(png, dpi=DPI)
    with Image.open(png) as im:
        im.convert('L').save(destination / f'{stem}_gray.png', dpi=(DPI, DPI))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, help='Exported final/ scene folder')
    parser.add_argument('--output-dir', type=Path, help='Defaults to figures/ beside final/')
    parser.add_argument('--style', choices=('sci', 'nature'), default='sci',
                        help='Use nature for magnified road views and trajectory insets')
    parser.add_argument('--audit-dir', type=Path,
                        help='Run the Nature panel alignment check and save its report here')
    args = parser.parse_args(argv)
    nature = args.style == 'nature'
    if args.audit_dir is not None and not nature:
        parser.error('--audit-dir requires --style nature')
    source = args.source_dir or default_source()
    destination = args.output_dir or source.parent / 'figures'
    export(make_figure(source, nature=nature), destination, nature=nature, audit_dir=args.audit_dir)
    print(f'Saved final_{args.style} figures in {destination}')


if __name__ == '__main__':
    main()
