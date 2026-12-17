import os,sys,time,inspect,socket
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
from src.dataset import *
from src.geometry import as_arrays
import torch
sys.path.insert(0,str(REPO/'src'))
from depth_anything_3.api import DepthAnything3
import depth_anything_3.model.dinov2.vision_transformer as vt
orig=vt.select_reference_view
env=orig.__globals__.copy()
exec(inspect.getsource(orig).replace('return b_idx','return b_idx, (balance_score if strategy=="saddle_balanced" else sim_range)'),env)
torch.cuda.is_bf16_supported=lambda:True
model=DepthAnything3.from_pretrained('depth-anything/DA3-BASE',revision='f4a6c9b3c95e41c82048423d3493a81ec3fa810e').cpu().eval()
files=names(20)
def override(x,strategy):
    assert x.shape[:2]==(1,20)
    if not scores:
        for s in ['saddle_balanced','saddle_sim_range','middle']:
            idx=orig(x,s)
            scores[s]=idx.item()
            if s!='middle':
                check,v=env[orig.__name__](x,s)
                assert check.item()==idx.item()
                scores[s+'_scores']=v.float().cpu().numpy()[0]
        scores['token_dtype']=str(x.dtype)
    seen.append(ref)
    return orig(x,strategy) if ref is None else torch.tensor([ref],device=x.device)
vt.select_reference_view=override
scores={}
for ref in ([None] if sys.argv[1]=="0" else [])+list(range(int(sys.argv[1]),20,int(sys.argv[2]))):
    path=out/'auto.npz' if ref is None else out/f'{ref:02}.npz'
    scores.clear()
    seen=[]
    start=time.perf_counter()
    p=model.inference(image=[str(source(f)) for f in files],process_res=504,process_res_method='upper_bound_resize',export_dir=None)
    sec=time.perf_counter()-start
    assert seen==[ref]
    with path.open('xb') as f:
        np.savez(f,**as_arrays(p),frame_names=files,reference=scores['saddle_balanced'] if ref is None else ref,seconds=sec,host=socket.gethostname(),**scores)
    print(ref,sec,flush=True)
