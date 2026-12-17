import numpy as np
import plotly.graph_objects as go

def as_arrays(pred):
    d = np.asarray(pred.depth, dtype=np.float32)
    k = np.asarray(pred.intrinsics, dtype=np.float32)
    t = np.asarray(pred.extrinsics, dtype=np.float32)
    rgb = np.asarray(pred.processed_images, dtype=np.uint8)
    conf = getattr(pred,'conf',None)
    n,h,w = d.shape
    assert k.shape == (n,3,3) and t.shape in [(n,3,4),(n,4,4)]
    assert rgb.shape == (n,h,w,3)
    a = dict(depth=d,intrinsics=k,extrinsics=t[:,:3,:4],images=rgb)
    if conf is not None:
        a['confidence'] = np.asarray(conf,dtype=np.float32).reshape(d.shape)
    return a


def build_cloud(a, stride=3, percentile=None):
    pts,cols = [],[]
    for i,depth in enumerate(a['depth']):
        h,w = depth.shape
        v,u = np.mgrid[0:h:stride,0:w:stride]
        z = depth[v,u].ravel()
        valid = np.isfinite(z) & (z>0)
        if percentile is not None and 'confidence' in a:
            c = a['confidence'][i]
            good = np.isfinite(c) & np.isfinite(depth) & (depth>0)
            if good.any():
                cutoff = np.percentile(c[good],percentile)
                q = c[v,u].ravel()
                valid &= np.isfinite(q) & (q>=cutoff)
        if not valid.any():
            continue
        pixel = np.stack([u.ravel()[valid],v.ravel()[valid],np.ones(valid.sum())])
        cam = np.linalg.solve(a['intrinsics'][i],pixel)*z[valid]
        R = a['extrinsics'][i,:3,:3]
        t = a['extrinsics'][i,:3,3:4]
        world = np.linalg.solve(R,cam-t).T
        color = a['images'][i,v,u].reshape(-1,3)[valid]
        keep = np.isfinite(world).all(axis=1)
        pts.append(world[keep].astype(np.float32)); cols.append(color[keep])
    if not pts or sum(len(p) for p in pts)==0:
        raise ValueError('No valid points to visualize')
    return np.concatenate(pts),np.concatenate(cols)


def write_ply(path, points, colors):
    data = np.empty(len(points),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])
    for j,key in enumerate(('x','y','z')): data[key]=points[:,j]
    for j,key in enumerate(('red','green','blue')): data[key]=colors[:,j]
    header = f'ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'
    with open(path,'wb') as f:
        f.write(header.encode('ascii')); data.tofile(f)


def cloud_figure(points, colors, title):
    # Cap only the interactive visualization; the PLY retains all sampled points.
    if len(points)>80000:
        idx=np.random.default_rng(42).choice(len(points),80000,replace=False)
        points,colors=points[idx],colors[idx]
    return go.Figure(go.Scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],mode='markers',
        marker=dict(size=1.6,color=[f'rgb({r},{g},{b})' for r,g,b in colors],opacity=1))).update_layout(
        title=title,scene=dict(aspectmode='data'),height=620,margin=dict(l=0,r=0,b=0,t=42))


