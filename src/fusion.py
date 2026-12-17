"""CPU-only, single-pass, trimmed point-to-point ICP on the D_clean views."""
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from plotly.subplots import make_subplots
import plotly.graph_objects as go
from .frame_view import COLORS, CONFIG, check_xyz
from .geometry import write_ply
from .refinement import stages, dest, read
from .evaluation import annotations, reprojection
from .dataset import RESULTS

def inputs(row):
    folder=dest(row)
    data=read(row.folder)
    masks=np.load(folder/'masks.npy')
    ids=np.arange(len(masks))[:,None,None,None]
    tagged=dict(data,images=np.broadcast_to(ids,data['images'].shape))
    for stage,p,tags in stages(tagged,masks):
        pass
    file=folder/'D_clean.ply'
    check_xyz(file,p)
    with file.open('rb') as f:
        for line in f:
            if line.strip()==b'end_header': break
        colors=np.fromfile(f,dtype=[('xyz','<f4',3),('rgb','u1',3)])['rgb']
    return data,p.astype(float),tags[:,0],colors

def move(x,m):
    return x @ m[:3,:3].T + m[:3,3]

def fit(x,target,diam,iterations):
    tree=cKDTree(target)
    mat=np.eye(4)
    for _ in range(iterations):
        y=move(x,mat)
        d,j=tree.query(y)
        ok=d<=min(.04*diam,np.quantile(d,.75))
        if ok.sum()<max(30,.15*len(x)): break
        a,b=y[ok],target[j[ok]]
        u,_,vt=np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0)))
        rot=vt.T@u.T
        if np.linalg.det(rot)<0:
            vt[-1]*=-1
            rot=vt.T@u.T
        step=np.eye(4)
        step[:3,:3]=rot
        step[:3,3]=b.mean(0)-rot@a.mean(0)
        candidate=step@mat
        angle=np.arccos(np.clip((np.trace(candidate[:3,:3])-1)/2,-1,1))
        if angle>np.deg2rad(6) or np.linalg.norm(move(x.mean(0),candidate)-x.mean(0))>.04*diam:
            break
        mat=candidate
        if np.linalg.norm(move(a,step)-a,axis=1).mean()<diam*1e-5: break
    return mat

def distances(p,ids,held,n):
    # Compare only held-out samples to other held-out samples, with no rejection.
    out=np.empty(held.sum())
    q,g=p[held],ids[held]
    for i in range(n):
        mask=g==i
        out[mask]=cKDTree(q[~mask]).query(q[mask])[0]
    return out

def compare(p,q,ids,rgb,title):
    fig=make_subplots(rows=1,cols=2,specs=[[{'type':'scene'}]*2],
                      subplot_titles=['Before · D_clean','After · ICP'])
    both=np.vstack([p,q])
    limits={k+'axis':dict(visible=False,range=[lo,hi]) for k,lo,hi in zip('xyz',both.min(0),both.max(0))}
    original=[]
    palette=[]
    for col,points in enumerate([p,q],1):
        for i in np.unique(ids):
            sel=ids==i
            color=COLORS[i%len(COLORS)]
            palette.append(color)
            original.append(['#%02x%02x%02x'%tuple(c) for c in rgb[sel]])
            x,y,z=points[sel].T
            fig.add_trace(go.Scatter3d(x=x,y=y,z=z,mode='markers',marker=dict(size=1.6,color=color),
                          name=f'View {i+1:02}',legendgroup=str(i),showlegend=col==1,hoverinfo='name'),1,col)
    fig.update_scenes(**limits,aspectmode='data',dragmode='orbit')
    fig.update_layout(title=title,height=610,margin=dict(l=0,r=0,b=0,t=110),uirevision='duck',
        legend=dict(itemsizing='constant',groupclick='togglegroup'),
        updatemenus=[dict(type='buttons',direction='right',x=0,xanchor='left',y=1.21,
        buttons=[dict(label=k,method='restyle',args=[{'marker.color':v}])
                 for k,v in [('Color by frame',palette),('Original colors',original)]])])
    return fig

SYNC="""const gd=document.getElementById('{plot_id}');
let busy=false;
gd.on('plotly_relayout',e=>{
 if(busy)return;
 for(const [a,b] of [['scene','scene2'],['scene2','scene']]){
   const cam=e[a+'.camera'];
   if(cam){busy=true;Plotly.relayout(gd,{[b+'.camera']:cam}).finally(()=>busy=false);break;}
 }
});"""

@threadpool_limits.wrap(limits=1)
def experiment(row,iterations=20,anchor=0):
    data,p,ids,rgb=inputs(row)
    n=len(data['depth'])
    if not 0<=anchor<n or iterations<1: raise ValueError('Check the anchor frame and iteration count.')
    diameter=np.linalg.norm(np.ptp(p,axis=0))
    rng=np.random.default_rng(42)
    held=rng.random(len(p))<.2
    mats=np.tile(np.eye(4),(n,1,1))
    q=p.copy()
    for i in range(n):
        sel=ids==i
        train=p[sel&~held]
        if i==anchor or len(train)<50: continue
        if len(train)>4000: train=train[rng.choice(len(train),4000,replace=False)]
        mats[i]=fit(train,p[~sel&~held],diameter,iterations)
        q[sel]=move(p[sel],mats[i])
    folder=RESULTS/'fusion'/row.tag/str(row.process_res)/row.folder.name/f'anchor{anchor+1}_iter{iterations}'
    folder.mkdir(exist_ok=True,parents=True)
    np.save(folder/'transforms.npy',mats)
    write_ply(folder/'E_icp.ply',q,rgb)
    marks=annotations()
    summary=[]
    per_view=pd.DataFrame({'view':np.arange(n)+1,'name':data['frame_names']})
    for label,cloud,poses in [('Before',p,data['extrinsics']),('After',q,data['extrinsics']@np.linalg.inv(mats))]:
        dist=100*distances(cloud,ids,held,n)/diameter
        per_view[label]=[np.median(dist[ids[held]==i]) for i in range(n)]
        errors=reprojection(dict(data,extrinsics=poses),marks)
        errors.to_csv(folder/(label+'_landmarks.csv'),index=False)
        summary.append(dict(model=row.tag,res=row.process_res,stage=label,
            held_points=len(dist),median_nn_pct=np.median(dist),p90_nn_pct=np.percentile(dist,90),
            valid=errors.error_px.count(),median_px=errors.error_px.median() if len(errors) else np.nan))
    per_view.to_csv(folder/'per_view.csv',index=False)
    report=pd.DataFrame(summary)
    report.to_csv(folder/'summary.csv',index=False)
    fig=compare(p,q,ids,rgb,f'{row.tag} · {row.process_res}')
    fig.write_html(folder/'compare.html',config=CONFIG,post_script=SYNC)
    print(folder)
    return report,per_view,fig
