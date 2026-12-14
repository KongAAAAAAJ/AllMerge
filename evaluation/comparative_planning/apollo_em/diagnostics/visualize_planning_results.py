"""Read-only diagnostic figures for a real scene snapshot."""
import numpy as np


def render_case(output, result, details, road_arrays):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    colors=['#0072B2','#D55E00','#009E73']
    # crop around all controlled trajectories, leaving road context visible
    cloud=np.vstack([np.vstack([d['initial_position'],d['plan']['xy']]) for d in details])
    fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
    for m in result['road_metadata']:
        for field in ('left_key','right_key','center_key'):
            xy=road_arrays[m[field]]
            ax.plot(xy[:,0],xy[:,1],color='0.70' if field=='center_key' else '0.40',
                    ls='--' if field=='center_key' else '-',lw=.7,zorder=0)
    for o in result['background']:
        pos=np.asarray(o['position']);vel=np.asarray(o['velocity']);h=o['heading']
        d=np.array([np.cos(h),np.sin(h)]);n=np.array([-d[1],d[0]])
        box=[pos+a*o['length']/2*d+b*o['width']/2*n for a,b in ((1,1),(1,-1),(-1,-1),(-1,1))]
        ax.add_patch(Polygon(box,facecolor='0.75',edgecolor='0.4',alpha=.7))
        end=pos+4*vel;ax.plot([pos[0],end[0]],[pos[1],end[1]],':',color='0.65',lw=.9)
    for i,d in enumerate(details):
        p=d['plan'];xy=np.vstack([d['initial_position'],p['xy']]);c=colors[i]
        ref=d['path']['xy'];ax.plot(ref[:,0],ref[:,1],ls='--',color=c,lw=1,alpha=.6)
        ax.plot(xy[:,0],xy[:,1],color=c,lw=2,label=f'Truck {i+1}')
        ax.scatter(*xy[0],color=c,marker='s',s=32,zorder=5)
        ax.scatter(*xy[-1],color=c,marker='x',s=40,zorder=5)
        bad=d['offroad']|d['bg_hit']|d['pair_hit']
        if bad.any(): ax.scatter(p['xy'][bad,0],p['xy'][bad,1],facecolors='none',edgecolors='red',s=35,zorder=6)
    low=cloud.min(axis=0)-12;high=cloud.max(axis=0)+12
    ax.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),xlabel='World x (m)',ylabel='World y (m)',title=f"{result['scenario']} | {result['intent']} | seed {result['seed']} | {result['batch_planning_ms']:.1f} ms")
    ax.set_aspect('equal',adjustable='box');ax.legend(loc='best',ncol=3)
    for ext in ('png','pdf'):fig.savefig(output/f'world_trajectories.{ext}',dpi=180)
    plt.close(fig)
    fig,axs=plt.subplots(3,4,figsize=(15,9),layout='constrained')
    for i,d in enumerate(details):
        p,dp,qp=d['plan'],d['dp'],d['qp'];c=colors[i];t=p['time_s']
        a=axs[i,0];a.plot(dp['time_s'],dp['s_m'],'--',color='0.4',label='DP');a.plot(qp['time_s'],qp['s_m'],color=c,label='QP');a.plot(t,p['path_u'],color=c,lw=2,label='Final');a.plot(t,d['st_upper'],':',color='red',label='ST corridor');a.plot(t,d['st_lower'],':',color='red')
        for b in dp['st_boundaries']:
            a.fill_between(b['time_s'],b['lower_s'],b['upper_s'],color='red',alpha=.13)
        a.set(ylabel=f'Truck {i+1}: s (m)',xlabel='Time (s)');a.legend(fontsize=7)
        a=axs[i,1];a.plot(dp['time_s'],dp['speed_mps'],'--',color='0.4',label='DP');a.plot(t,p['speed_mps'],color=c,label='Final');a.set(ylabel='Speed (m/s)',xlabel='Time (s)');a.legend(fontsize=7)
        a=axs[i,2];a.plot(t,p['accel_mps2'],color=c);a.set(ylabel='Acceleration (m/s²)',xlabel='Time (s)')
        a=axs[i,3];a.plot(t[1:],np.diff(p['accel_mps2'])/np.diff(t),color=c);a.set(ylabel='Jerk (m/s³)',xlabel='Time (s)')
        for a in axs[i]:a.grid(alpha=.2)
    fig.suptitle(f"{result['scenario']} | {result['intent']} | path-speed diagnostics")
    for ext in ('png','pdf'):fig.savefig(output/f'path_speed_diagnostics.{ext}',dpi=180)
    plt.close(fig)
