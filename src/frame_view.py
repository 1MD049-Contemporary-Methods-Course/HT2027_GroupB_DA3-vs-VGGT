"""Track source frames through the same B/C/D filters as the RGB cloud."""
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from .refinement import stages, dest, read

CONFIG = dict(scrollZoom=True, displayModeBar=True, displaylogo=False, responsive=True)
COLORS = ['#d73027','#0072ce','#159447','#ef9900','#9346c2',
          '#00aeb3','#ec5294','#79533b','#91ac00','#344568']

def check_xyz(file, points):
    # The binary PLY stored by geometry.write_ply contains 3 floats and 3 RGB bytes.
    with file.open('rb') as stream:
        for line in stream:
            if line.strip()==b'end_header':
                break
        xyz=np.fromfile(stream,dtype=[('xyz','<f4',3),('rgb','u1',3)])['xyz']
    if not np.array_equal(xyz,points):
        raise ValueError('The point cloud differs from the saved PLY. Check VOTE_RATIO, DIST_FACTOR and the mask version.')

def frame_view(row, stage='D_clean', ratio=.9, factor=3):
    folder=dest(row)
    data=read(row.folder)
    names=data['frame_names']
    n=len(names)
    # RGB is only carried along by the filters. Put the source ID in its place.
    data['images']=np.broadcast_to(np.arange(n,dtype=np.int32)[:,None,None,None],
                                   data['images'].shape)
    for name,p,ids in stages(data,np.load(folder/'masks.npy'),ratio,factor):
        if name==stage:
            break
    else:
        raise ValueError('Choose B_mask, C_views or D_clean.')
    ply=folder/(stage+'.ply')
    if ply.exists():
        check_xyz(ply,p)
    fig=go.Figure()
    for i,filename in enumerate(names):
        pts=p[ids[:,0]==i]
        color=COLORS[i] if i<10 else f'hsl({(i*137)%360},75%,40%)'
        fig.add_scatter3d(x=pts[:,0],y=pts[:,1],z=pts[:,2],mode='markers',
            name=f'{i+1:02} · {Path(filename).stem}  ({len(pts):,})',
            marker=dict(size=1.9,color=color),hoverinfo='name')
    axes={k+'axis':dict(visible=False,range=[float(lo),float(hi)])
          for k,lo,hi in zip('xyz',p.min(0),p.max(0))}
    buttons=[dict(label=label,method='restyle',args=[{'visible':[v]*n}])
             for label,v in [('Show all',True),('Hide all','legendonly')]]
    fig.update_layout(title=f'{row.tag} · {row.process_res} | {stage} | {len(p):,} points',
        height=680,margin=dict(l=5,r=15,t=95,b=10),uirevision='fixed',
        scene=dict(aspectmode='data',dragmode='orbit',**axes),
        legend=dict(title_text='Source frame · Click to toggle, double-click to isolate',itemsizing='constant'),
        updatemenus=[dict(type='buttons',direction='right',buttons=buttons,
                          x=0,y=1.07,showactive=False)])
    html=folder/(stage+'_by_frame.html')
    fig.write_html(html,config=CONFIG,include_plotlyjs=True)
    print(html)
    return fig
