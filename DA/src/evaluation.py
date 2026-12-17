import base64, json, itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .dataset import SIZE, COMMON, source, EXTRA, ANNOT, RESULTS
from .geometry import build_cloud, cloud_figure

def marker():
    data={f:'data:image/jpeg;base64,'+base64.b64encode(source(f).read_bytes()).decode() for f in COMMON}
    saved=json.loads(ANNOT.read_text()) if ANNOT.exists() else {}
    return """<!doctype html><meta charset="utf-8"><style>
    body{font:16px sans-serif;background:#f4f6fb;color:#123;margin:12px}
    select,button{padding:7px;margin:3px}canvas{height:auto;width:min(42vh,100%);cursor:crosshair}
    </style><b>IMG_8592 • Shared frames</b> <select id="frame"></select>
    <select id="part"><option>Beak tip</option><option>Left eye center</option><option>Right eye center</option><option>Tail tip</option></select>
    <button id="undo">Clear point</button><button id="save">Download annotations.json</button>
    <p>Mark the same physical point in each frame. Use the duck’s own left and right. Skip hidden points. Marks persist across frames. Download before refreshing.</p>
    <canvas id="photo"></canvas><script>
    const images="""+json.dumps(data)+""", marks="""+json.dumps(saved)+""";
    const el=id=>document.getElementById(id), f=el('frame'), p=el('part'), c=el('photo'), g=c.getContext('2d'), im=new Image();
    for(const key in images)f.add(new Option(key,key));
    function paint(){c.width=im.width;c.height=im.height;g.drawImage(im,0,0);
      for(const [label,[x,y]] of Object.entries(marks[f.value]||{})){
        g.fillStyle=label===p.value?'yellow':'cyan';g.beginPath();g.arc(x,y,5,0,7);g.fill();g.font='bold 20px sans-serif';g.fillText(label,x+7,y)}}
    im.onload=paint;f.onchange=()=>im.src=images[f.value];f.onchange();p.onchange=paint;
    c.onclick=e=>{let b=c.getBoundingClientRect();(marks[f.value]??={})[p.value]=
      [Math.floor((e.clientX-b.left)*c.width/b.width),Math.floor((e.clientY-b.top)*c.height/b.height)];paint()};
    el('undo').onclick=()=>{delete (marks[f.value]||{})[p.value];paint()};
    el('save').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(marks)]));a.download='annotations.json';a.click()};
    </script>"""

def annotations():
    if not ANNOT.exists(): return {}
    marks=json.loads(ANNOT.read_text())
    for name,d in marks.items():
        if name not in COMMON: raise ValueError(name)
        for label,xy in d.items():
            a=np.asarray(xy,float)
            if a.shape!=(2,) or not ((a>=0)&(a<SIZE)).all(): raise ValueError(label)
    return marks

def read(folder):
    with np.load(folder/'prediction.npz') as z:
        return dict(z)

def reprojection(a, marks):
    """Source depth -> world -> target. Report distances in original pixels."""
    files=list(a['frame_names'])
    k,t=a['intrinsics'],a['extrinsics']
    h,w=a['depth'].shape[1:]
    scale=np.array([w,h])/SIZE
    rows=[]
    for src,dst in itertools.permutations(marks,2):
        i,j=files.index(src),files.index(dst)
        for label in sorted(marks[src].keys() & marks[dst].keys()):
            uv=(np.array(marks[src][label])+.5)*scale-.5
            x,y=np.rint(uv).astype(int)
            z=a['depth'][i,y,x]
            error=np.nan
            if np.isfinite(z) and z>0:
                cam=np.linalg.solve(k[i],np.r_[uv,1])*z
                world=np.linalg.solve(t[i,:,:3],cam-t[i,:,3])
                q=k[j]@(t[j]@np.r_[world,1])
                if np.isfinite(q).all() and q[2]>0:
                    dest=(q[:2]/q[2]+.5)/scale-.5
                    error=np.linalg.norm(dest-marks[dst][label])
            rows.append(dict(source=src,target=dst,landmark=label,error_px=error))
    return pd.DataFrame(rows,columns=['source','target','landmark','error_px'])

def evaluate(df):
    marks=annotations()
    rows=[]
    details=[]
    for r in df[df.status=='OK'].itertuples():
        a=read(r.folder)
        e=reprojection(a,marks)
        if len(e): details.append(e.assign(key=r.key))
        rows.append(dict(key=r.key,points_stride3=len(build_cloud(a)[0]),pairs=len(e),
                         valid=e.error_px.count(),median_px=e.error_px.median() if len(e) else np.nan))
    if not rows: raise ValueError('Complete at least one experiment first.')
    report=df.merge(pd.DataFrame(rows),on='key',how='left')
    report.drop(columns='folder').to_csv(RESULTS/'comparison.csv',index=False)
    if details: pd.concat(details).to_csv(RESULTS/'errors.csv',index=False)
    return report

def charts(df):
    ok=df[df.status=='OK']
    metrics={'median_inference_s':'Inference (s)','peak_allocated_gib':'Peak GPU (GiB)'}
    if ok.median_px.notna().any(): metrics['median_px']='Reprojection (px)'
    fig,axes=plt.subplots(1,len(metrics),figsize=(5*len(metrics),max(3,len(ok)*.44)),sharey=True)
    for ax,(key,label) in zip(axes,metrics.items()):
        ax.barh(range(len(ok)),ok[key],color='#177e89')
        ax.set_yticks(range(len(ok)),ok.key)
        ax.set_xlabel(label)
    fig.tight_layout()
    fig.savefig(RESULTS/'cost_quality.png',dpi=150,bbox_inches='tight')
    plt.show()

def compare(df, keys):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig=make_subplots(rows=1,cols=len(keys),specs=[[{'type':'scene'}]*len(keys)],subplot_titles=keys)
    for col,key in enumerate(keys,1):
        a=read(df.set_index('key').loc[key,'folder'])
        p,c=build_cloud(a)
        trace=cloud_figure(p,c,key).data[0]
        trace.showlegend=False
        fig.add_trace(trace,row=1,col=col)
    fig.update_scenes(aspectmode='data')
    fig.update_layout(height=520,margin=dict(l=0,r=0,b=0,t=60))
    return fig
