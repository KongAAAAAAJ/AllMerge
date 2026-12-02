"""Manual scene comparison: independent renderer, no legacy plotting imports."""
from pathlib import Path
import numpy as np

# Figure-relative legend bottom position: increase to move up, decrease to move down.
FONT_SCALE = 2.0  # Scale every plot text size uniformly.

LEGEND_Y = -0.02  # 图例距图片底部的距离


def _line(ax, xy, **kwargs):
    points = np.vstack(([0., 0.], xy))
    ax.plot(*points.T, **kwargs)


def _vehicle(ax, center, heading, length, width, color, label=None):
    from matplotlib.patches import Polygon
    c, s = np.cos(heading), np.sin(heading)
    corners = np.array([[-1,-1],[1,-1],[1,1],[-1,1]]) * [length/2, width/2]
    corners = corners @ np.array([[c,s],[-s,c]]) + center
    ax.add_patch(Polygon(corners, facecolor=color, edgecolor=color, linewidth=1.6,
                         alpha=.35, label=label, zorder=3))


def _background(ax, features, expert):
    for lane in features['map_polylines'][features['map_valid_mask'].astype(bool)]:
        ax.plot(*lane[:, :2].T, '--', color='0.55', linewidth=1.6, alpha=.55, zorder=0)
    agents = features['agent_states'][features['agent_valid_mask'].astype(bool)]
    for i, agent in enumerate(agents):
        _vehicle(ax, agent[:2], np.arctan2(agent[6], agent[7]),
                 agent[8] if agent[8] > 0 else 5., agent[9] if agent[9] > 0 else 2.,
                 '#4c78a8', 'Other vehicles' if i == 0 else None)
    _line(ax, expert, color='#222222', linestyle='--', linewidth=1.8,
          label='Expert trajectory', zorder=5)
    _vehicle(ax, [0,0], 0, 10., 2.4, '#f28e2b', 'Ego')
    ax.grid(True, linewidth=0.7, alpha=.35)
    ax.set_aspect('equal', adjustable='box')


def _anchors(ax, item):
    seen = set()
    for i in np.flatnonzero(item['valid']):
        unsafe = not item['hard_safe'][i]
        label = 'Unsafe anchors' if unsafe else 'Anchor trajectories'
        _line(ax, item['anchors_xy'][i], color='#d62728' if unsafe else '#4c78a8',
              linestyle='--' if unsafe else '-', linewidth=2.0, alpha=.45 if unsafe else .68,
              label=None if label in seen else label)
        seen.add(label)


def _planning(ax, item):
    for i,xy in enumerate(item['anchors_xy'][item['valid']]):
        _line(ax,xy,color='#4c78a8',linewidth=1.6,linestyle='--',alpha=.28,label='Anchors' if i == 0 else None)
    for i,xy in enumerate(item['diffusion_candidates'][item['diffusion_valid']]):
        _line(ax,xy,color='#f2a541',linewidth=1.7,alpha=.36,label='Diffusion candidates' if i == 0 else None)
    _line(ax,item['selected_raw_xy'],color='#d62728',linewidth=4.0,linestyle=':',
          label='Selected diffusion trajectory',zorder=7)


def _limits(features, expert, items):
    arrays = [np.array([[-5.,-1.2],[5.,1.2]]), expert, features['target_point'][None,:2]]
    arrays.extend(features['map_polylines'][features['map_valid_mask'].astype(bool),:,:2])
    agents = features['agent_states'][features['agent_valid_mask'].astype(bool)]
    if len(agents):
        radius = np.maximum(np.linalg.norm(agents[:,8:10], axis=1)/2, 3.)
        arrays.extend([agents[:,:2]-radius[:,None], agents[:,:2]+radius[:,None]])
    for item in items:
        arrays.extend(item['anchors_xy'][item['valid']])
        arrays.extend(item['diffusion_candidates'][item['diffusion_valid']])
        arrays.append(item['selected_raw_xy'])
    points = np.concatenate(arrays)
    points = points[np.isfinite(points).all(axis=1)]
    lo, hi = points.min(0), points.max(0)
    pad = np.maximum((hi-lo)*.04, [2.,1.])
    return (lo[0]-pad[0],hi[0]+pad[0]), (lo[1]-pad[1],hi[1]+pad[1])


def _inset(ax, features, expert, item, window, *, planning=False):
    from matplotlib.patches import ConnectionPatch, Rectangle
    from matplotlib.ticker import MaxNLocator
    inset = ax.inset_axes([.52,.32,.38,.64], zorder=9)   # 放大图位置
    _background(inset, features, expert)
    if planning:
        _planning(inset, item)
    else:
        _anchors(inset, item)
    inset.set_aspect('auto')
    inset.set_xlim(window[0]); inset.set_ylim(window[1])
    inset.tick_params(labelsize=6, length=2, pad=1)
    inset.xaxis.set_major_locator(MaxNLocator(3)); inset.yaxis.set_major_locator(MaxNLocator(3))
    (xlo,xhi),(ylo,yhi) = window
    ax.add_patch(Rectangle((xlo,ylo),xhi-xlo,yhi-ylo,fill=False,
                           edgecolor='#777777',linewidth=0.9,alpha=.45))
    for y,corner in ((ylo,(1,0)),(yhi,(1,1))):
        ax.add_artist(ConnectionPatch(xyA=(xlo,y),coordsA=ax.transData,
                      xyB=corner,coordsB=inset.transAxes,axesA=ax,axesB=inset,
                      color='#777777',linewidth=0.9,alpha=.45))


def build_scene_figure(features, expert, items, *, title):
    """Return a figure and [2,N] axes; caller closes the figure."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not items:
        raise ValueError('At least one model is required')
    limits = _limits(features, expert, items)
    limits = ((-30, 120), (-10, 65))  # 各个子图的坐标范围
    ratio = (limits[1][1]-limits[1][0])/(limits[0][1]-limits[0][0])
    panel_width, column_gap, row_gap = 4.05, .65, .55
    panel_height = panel_width * ratio
    width = .8 + len(items)*panel_width + (len(items)-1)*column_gap
    height = 1.45 + row_gap + 2*panel_height
    fig,axes = plt.subplots(2,len(items),squeeze=False,figsize=(width,height),sharex=True,sharey=True)
    for row in range(2):
        for col in range(len(items)):
            axes[row,col].set_position([(.65+col*(panel_width+column_gap))/width,
                (.9+(1-row)*(panel_height+row_gap))/height,
                panel_width/width,panel_height/height])
    inset_points = [expert]
    for item in items:
        inset_points.extend(item['anchors_xy'][item['valid']])
        inset_points.extend(item['diffusion_candidates'][item['diffusion_valid']])
    points = np.concatenate(inset_points)
    points = points[np.isfinite(points).all(axis=1)]
    forward = max(float(points[:,0].max()),1.)
    window = ((.45*forward,.85*forward),(float(points[:,1].min())-.8,float(points[:,1].max())+.8))
    window = ((70, 90), (-2.5, 6.5))  # 放大图范围
    for col,item in enumerate(items):
        for row in range(2):
            ax = axes[row,col]
            _background(ax,features,expert)
            if row == 0:
                _anchors(ax,item)
            else:
                _planning(ax,item)
            ax.set_xlim(limits[0]); ax.set_ylim(limits[1])
            ax.tick_params(labelsize=8,labelleft=True,labelbottom=True)
            ax.text(.025,.94,item['label'],transform=ax.transAxes,va='top',fontsize=9,zorder=10,
                    bbox=dict(facecolor={'fixed':'#EAD8C4','a0':'#EAD8C4','a1':'#CCDDE8',
                        'adaptive':'#D4E5D5','a2':'#D4E5D5','a3':'#D9D5EB'}.get(item['strategy'],'#D9D5EB'),
                        alpha=.55,edgecolor='#555555',pad=3))
            if col == 0:
                ax.set_ylabel('Anchors' if row == 0 else 'Diffusion',fontsize=9)
            _inset(ax,features,expert,item,window,planning=row == 1)
    fig.supxlabel('Longitudinal position (m)',y=.3/height,fontsize=9)
    fig.supylabel('Lateral position (m)',x=-.40/width,fontsize=9)
    legend = {}
    for ax in axes.ravel():
        handles,labels = ax.get_legend_handles_labels()
        for handle,label in zip(handles,labels):
            legend.setdefault(label,handle)
    fig.legend(legend.values(),legend.keys(),loc='lower center',
               bbox_to_anchor=(0.5, LEGEND_Y), borderaxespad=0,
               ncol=len(legend),fontsize=8,frameon=False)
    from matplotlib.text import Text
    for text in fig.findobj(Text):
        text.set_fontfamily('Times New Roman')
        text.set_fontsize(text.get_fontsize() * FONT_SCALE)
    return fig,axes


def save_scene_figure(stem: Path, features, expert, items, *, title):
    import matplotlib
    import matplotlib.pyplot as plt
    fig,_ = build_scene_figure(features,expert,items,title=title)
    try:
        with matplotlib.rc_context({'pdf.fonttype':42,'ps.fonttype':42}):
            fig.savefig(stem.with_suffix('.pdf'),bbox_inches='tight',pad_inches=.05)
            fig.savefig(stem.with_suffix('.png'),dpi=180,bbox_inches='tight',pad_inches=.05)
    finally:
        plt.close(fig)
