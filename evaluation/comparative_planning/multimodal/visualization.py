"""Vector-only, equal-scale TRACE trajectory and velocity panels."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.transforms import blended_transform_factory
from matplotlib.backends.backend_pdf import PdfPages

from highway_env.road.lane import LineType
from ..open_loop import DT, H
from ..paper_style import paper_style
from ..reporting import SCENARIO_LABELS
from .metrics import network

BLUE = '#083d84'
EGO = '#1666ae'
ORANGE = '#e48a37'
TRAFFIC = '#969da5'
SAFE = '#60ade1'
UNSAFE = '#e98280'


def vehicle_box(pose, dimensions):
    corners = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * dimensions / 2
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return corners @ np.array([[c, s], [-s, c]]) + pose[:2]


def draw_road(ax, road, view):
    for lane in road.lanes_dict().values():
        grid = np.linspace(0, lane.length, int(np.ceil(lane.length))+1)
        edges = [view(np.array([lane.position(u, side*lane.width_at(u)/2) for u in grid]))
                 for side in (-1, 1)]
        ax.add_patch(Polygon(np.vstack([edges[0], edges[1][::-1]]), fc='#f0f1f3', lw=0, zorder=0))
        for edge, kind in zip(edges, lane.line_types):
            if kind != LineType.NONE:
                ax.plot(*edge.T, color='#a7acb1', lw=.45, ls='--' if kind == LineType.STRIPED else '-', zorder=1)


def draw_row(bev, speed, data, row, *, lateral=None, style_cfg=None):
    index, ego = int(row['archive_index']), row['vehicle_index']
    key = index, ego
    final = data['selected_final_pose'][key][:, :2]
    delta = final[-1]-final[0]
    angle = np.arctan2(delta[1], delta[0])
    c, s = np.cos(angle), np.sin(angle)

    def view(xy):
        return (xy - final[0]) @ np.array([[c, -s], [s, c]])

    road = network(str(data['road_geometry'][index]))
    draw_road(bev, road, view)
    goal = view(data['navigation_target'][key])
    bounds = [view(final), goal[None]]
    current = np.vstack((data['origins'][index], data['background_future_poses'][index, :, 0]))
    for j, (pose, dims) in enumerate(zip(current, data['vehicle_dimensions'][index])):
        box = view(vehicle_box(pose, dims))
        if j < 3:
            bounds.append(box)
        bev.add_patch(Polygon(box, fc=EGO if j == ego else ORANGE if j < 3 else TRAFFIC,
                              ec='#414953', lw=.4, zorder=3))

    times = np.arange(H+1)*DT
    marks = (10, 10)
    threshold = .2
    if lateral is not None:
        marks = (round(style_cfg['time_marker_interval_s']/DT),)*2
        threshold = style_cfg['projection_display_threshold_m']
        offsets = data['offsets'][key]
        half = row['lane_half_width']
        lateral.axhspan(-half, half, color='#f1f3f5', zorder=0)
        lateral.axhline(0, color='.5', lw=.5, ls='--')
    for mode in np.flatnonzero(data['mode_valid_mask'][key]):
        safe = data['offline_safe' if lateral is None else 'task_feasible'][key][mode]
        style = dict(color=SAFE if safe else UNSAFE, ls='-' if safe else '--',
                     alpha=.75, lw=.75, zorder=4, gid=f'candidate-{mode}')
        xy = view(data['candidate_poses_world'][key][mode, :, :2])
        bounds.append(xy)
        if lateral is not None:
            style.update(marker='o', ms=1.8, mew=0, lw=.7, markevery=marks)
            lateral.plot(times, offsets[mode], **style)
        bev.plot(*xy.T, **style)
        speed.plot(times, data['candidate_longitudinal_velocity'][key][mode], **style)
    nominal = row['projection_delta_m'] > threshold
    if nominal:
        style = dict(color=BLUE, ls='--', lw=.95, zorder=5, gid='nominal')
        if lateral is not None:
            lateral.plot(times, offsets[row['selected_mode']], **style)
        bev.plot(*view(data['selected_nominal_pose'][key][:, :2]).T, **style)
        speed.plot(times, data['candidate_longitudinal_velocity'][key][row['selected_mode']], **style)
    style = dict(color=BLUE, lw=1.8, zorder=6, marker='o', markevery=(10, 10), ms=3.4,
                 mec='white', mew=.45, gid='final')
    if lateral is not None:
        style.update(markevery=marks)
        lateral.plot(times, offsets[-1], **style)
    bev.plot(*view(final).T, **style)
    speed.plot(times, data['selected_final_velocity'][key], **style)
    bev.plot(*goal, marker=(5, 1), ms=7, mfc='none', mec='#202b35', mew=.85, zorder=7)
    lo, hi = np.min(np.vstack(bounds), axis=0), np.max(np.vstack(bounds), axis=0)
    bev.set_xlim(lo[0]-5, hi[0]+6)
    mid = (lo[1]+hi[1])/2
    half = max((hi[1]-lo[1])/2+6, (hi[0]-lo[0]+11)*.118)
    bev.set_ylim(mid+half, mid-half)
    bev.set_aspect('equal', adjustable='box')
    bev.set_axis_off()
    transform = blended_transform_factory(bev.transData, bev.transAxes)
    x = lo[0]
    bev.plot([x, x, x+20, x+20], [-.025, -.07, -.07, -.025], color='#333333',
             lw=.7, transform=transform, clip_on=False)
    bev.text(x+10, -.1, '20 m', ha='center', va='top', fontsize=7, transform=transform)
    speed.set_xlim(0, 4)
    speed.set_xticks(range(5))
    speed.locator_params(axis='y', nbins=5)
    speed.tick_params(labelsize=7, length=2, width=.5, pad=2)
    speed.grid(color='#e1e5ea', lw=.4)
    speed.set_axisbelow(True)
    speed.set_ylabel('Longitudinal velocity (m/s)', fontsize=7.3, labelpad=3)
    speed.yaxis.set_label_coords(-.155, .5)
    speed.set_xlabel('Prediction time (s)', fontsize=7.3, labelpad=1)
    return nominal


@paper_style
def figure(groups, data, multi_load=False):
    fig = plt.figure(figsize=(180/25.4, (17 + 51*len(groups))/25.4))
    grid = fig.add_gridspec(len(groups), 2, left=.028, right=.986, top=1-15/(17+51*len(groups)),
                            bottom=10/(17+51*len(groups)), width_ratios=(1.96, 1), wspace=.24, hspace=.46)
    projected = False
    for i, (case, scenario, row) in enumerate(groups):
        bev, speed = fig.add_subplot(grid[i, 0]), fig.add_subplot(grid[i, 1])
        box = bev.get_position()
        title = f'({chr(97+i)})  {SCENARIO_LABELS[scenario]}'
        if multi_load:
            title += f'   ·   {case}'
        if row is None:
            bev.set_axis_off()
            speed.set_axis_off()
            bev.text(.5, .5, 'No qualifying case', ha='center', fontsize=9)
        else:
            projected |= draw_row(bev, speed, data, row)
            title += f"   ·   Truck {row['vehicle_index']+1}"
            note = (f"Valid modes: {row['valid_modes']}     |     Safe modes: {row['safe_modes']}/{row['valid_modes']}"
                    f"     |     Selected mode: {row['selected_mode']+1}")
            fig.text(box.x0+box.width/2, box.y0-.009, note, ha='center', va='top', fontsize=8)
        fig.text(box.x0, box.y1+.002, title, fontsize=9, fontweight='bold', va='bottom')
    handles = [Line2D([], [], color=SAFE, lw=1, label='Safe candidate'),
               Line2D([], [], color=UNSAFE, ls='--', lw=1, label='Unsafe candidate'),
               Line2D([], [], color=BLUE, lw=1.8, label='Selected')]
    if projected:
        handles.append(Line2D([], [], color=BLUE, lw=.95, ls='--', label='Nominal'))
    handles.extend([Patch(fc=EGO, label='Ego'), Patch(fc=ORANGE, label='Platoon members'),
                    Patch(fc=TRAFFIC, label='Traffic'),
                    Line2D([], [], marker=(5, 1), ms=6, mfc='none', mec='#202b35', ls='', label='Target')])
    fig.legend(handles=handles, ncol=len(handles), loc='upper center', frameon=False,
               fontsize=7.5, columnspacing=1, handlelength=1.6, handletextpad=.45)
    return fig


@paper_style
def render(out, chosen, data, manifest):
    dest = out / 'figures'
    dest.mkdir(exist_ok=True)
    cases = manifest['settings']['physical_cases']
    with PdfPages(dest / 'multimodal_planning.pdf',
                  metadata={'Title': 'Qualitative visualization of TRACE multimodal planning',
                            'CreationDate': None}) as pdf:
        for case in cases:
            groups = [g for g in chosen if g[0] == case]
            for start in range(0, len(groups), 4):
                fig = figure(groups[start:start+4], data, len(cases)>1)
                try:
                    pdf.savefig(fig)
                finally:
                    plt.close(fig)
