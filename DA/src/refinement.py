import sys, math, tempfile
import numpy as np
import cv2
from PIL import Image
from scipy.spatial import cKDTree
from .geometry import write_ply, build_cloud, cloud_figure
from .dataset import ROOT, RESULTS
from .evaluation import read

def dest(row):
    return RESULTS/'refinement'/row.tag/str(row.frames)/str(row.process_res)/row.folder.name

def segment(row, box=(.15,.18,1,.80)):
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('Use a GPU kernel.')
    sam=ROOT/'sam2'
    sys.path[:0]=[str(ROOT/'sam-packages'),str(sam)]
    from sam2.build_sam import build_sam2_video_predictor
    model=build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_t.yaml',
        str(sam/'checkpoints/sam2.1_hiera_tiny.pt'),device='cuda',apply_postprocessing=False)
    ims=read(row.folder)['images']
    n,h,w,_=ims.shape
    masks=np.zeros((n,h,w),bool)
    with tempfile.TemporaryDirectory() as tmp,torch.inference_mode():
        for i,im in enumerate(ims): Image.fromarray(im).save(f'{tmp}/{i:05}.jpg',quality=95)
        state=model.init_state(video_path=tmp,offload_video_to_cpu=True,offload_state_to_cpu=True)
        model.add_new_points_or_box(inference_state=state,frame_idx=0,obj_id=1,
            box=np.array(box,dtype=np.float32)*np.array([w,h,w,h],dtype=np.float32))
        for i,ids,logits in model.propagate_in_video(state):
            masks[i]=(logits[list(ids).index(1),0]>0).cpu().numpy()
    if not masks.any(): raise ValueError('No duck detected. Adjust the prompt box.')
    dest(row).mkdir(parents=True,exist_ok=True)
    np.save(dest(row)/'masks.npy',masks)
    return masks

def stages(a,masks,ratio=.9,factor=3):
    depth,K,T=a['depth'],a['intrinsics'],a['extrinsics']
    n,h,w=depth.shape
    if masks.shape!=depth.shape or not 0<ratio<=1 or factor<=0: raise ValueError('Invalid mask dimensions or filter parameters.')
    masked=dict(a,depth=np.where(masks,depth,0))
    p,c=build_cloud(masked,1)
    yield 'B_mask',p,c
    votes=np.zeros(len(p),int)
    for i,m in enumerate(masks):
        expanded=cv2.dilate(m.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
        u,v,z=K[i]@(T[i,:,:3]@p.T+T[i,:,3:])
        x,y=np.rint([u/np.maximum(z,1e-8),v/np.maximum(z,1e-8)]).astype(np.int64)
        ok=(z>0)&(x>=0)&(x<w)&(y>=0)&(y<h)
        votes[ok]+=expanded[y[ok],x[ok]]
    keep=votes>=math.ceil(n*ratio)
    p,c=p[keep],c[keep]
    if len(p)<13: raise ValueError('Too few points remain. Check the masks or lower the vote ratio.')
    yield 'C_views',p,c
    dist=cKDTree(p).query(p,k=13)[0][:,1:].mean(1)
    keep=dist<=np.median(dist)*factor
    yield 'D_clean',p[keep],c[keep]

def export(row,ratio=.9,factor=3):
    folder=dest(row)
    folder.mkdir(parents=True,exist_ok=True)
    a=read(row.folder)
    counts={}
    def save(name,p,c):
        counts[name]=len(p)
        write_ply(folder/(name+'.ply'),p,c)
        cloud_figure(p,c,name).write_html(folder/(name+'.html'),config={'scrollZoom':True,'displayModeBar':True})
    save('A_scene',*build_cloud(a,1))
    if (folder/'masks.npy').exists():
        for name,p,c in stages(a,np.load(folder/'masks.npy'),ratio,factor):
            save(name,p,c)
    return counts
