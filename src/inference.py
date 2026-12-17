import gc, json, sys, time, subprocess
from datetime import datetime
import numpy as np
import pandas as pd
from PIL import Image
from .dataset import ROOT, REPO, RESULTS, OLD, GROUPS, names, source, prepare
from .geometry import as_arrays

MODELS = {m:'depth-anything/DA3-'+m for m in ['SMALL','BASE','LARGE','GIANT']}
MODELS['VGGT']='facebook/VGGT-1B'

def catalog():
    rows=[]
    for f in [*(OLD/'da3_results').glob('E*/metrics.json'), *RESULTS.glob('*/*/*/*/metrics.json')]:
        row=json.loads(f.read_text())
        tag=row['model'].split('/')[-1].replace('DA3-','').replace('VGGT-1B','VGGT')
        old=OLD in f.parents
        row.update(tag=tag,folder=f.parent, key=f"{tag} · {row['frames']}f · {row['process_res']} · {f.parent.name}")
        if old: row['key']+=' (original)'
        if row['status']=='OK':
            try:
                with np.load(f.parent/'prediction.npz') as data:
                    assert data['frame_names'].tolist()==names(row['frames'])
                    assert len(data['depth'])==row['frames']
                    assert row['repeats_completed']==row['repeats_requested']
            except Exception:
                row['status']='INCOMPLETE'
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns="tag frames process_res key status gpu repeats_completed processed_height processed_width repeats_requested warmup folder".split())
    return pd.DataFrame(rows).sort_values(['tag','frames','process_res','key']).reset_index(drop=True)

def plan(models, counts, resolutions=(504,), repeats=3, warmup=True, force=False):
    if not isinstance(repeats,int) or repeats<1: raise ValueError('repeats')
    df=catalog()
    tasks=[]
    for tag in dict.fromkeys(models):
        if tag not in MODELS: raise ValueError(tag)
        for n in dict.fromkeys(counts):
            if n not in (5,10,20,40): raise ValueError(n)
            for res in dict.fromkeys(resolutions):
                if not isinstance(res,int) or res<112 or res%14: raise ValueError('Resolution must be a multiple of 14 and at least 112.')
                hit=df[(df.tag==tag)&(df.frames==n)&(df.process_res==res)&(df.status=='OK')&
                       (df.repeats_requested==repeats)&(df.warmup==warmup)]
                tasks.append(dict(tag=tag,frames=n,res=res,repeats=repeats,warmup=warmup,
                                  action='run' if force or hit.empty else 'reuse'))
    return pd.DataFrame(tasks)

def load_model(tag):
    if tag=='VGGT':
        repo=ROOT/'vggt'
        if not repo.exists():
            subprocess.run(['git','clone','--depth','1','https://github.com/facebookresearch/vggt.git',str(repo)],check=True)
        sys.path.insert(0,str(repo))
        from vggt.models.vggt import VGGT as model
    else:
        sys.path.insert(0,str(REPO/'src'))
        from depth_anything_3.api import DepthAnything3 as model
    return model.from_pretrained(MODELS[tag]).cuda().eval()

def predict(model, tag, paths, res, dtype):
    if tag!='VGGT':
        return as_arrays(model.inference(image=paths,process_res=res,process_res_method='upper_bound_resize',export_dir=None))
    import torch
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    ims=[]
    for path in paths:
        with Image.open(path) as im:
            size=tuple(max(14,round(x*res/max(im.size)/14)*14) for x in im.size)
            ims.append(np.asarray(im.convert('RGB').resize(size,Image.Resampling.BICUBIC)))
    rgb=np.stack(ims)
    x=torch.from_numpy(rgb).permute(0,3,1,2).cuda().float()/255
    with torch.autocast('cuda',dtype=dtype):
        pred=model(x[None])
    t,k=pose_encoding_to_extri_intri(pred['pose_enc'].float(),x.shape[-2:])
    def arr(v): return v[0].float().cpu().numpy()
    return dict(images=rgb,depth=arr(pred['depth'])[...,0],intrinsics=arr(k),
                extrinsics=arr(t)[:,:3,:4],confidence=arr(pred['depth_conf']))

def run(tasks):
    import torch
    todo=tasks[tasks.action=='run']
    if todo.empty: return catalog()
    if not torch.cuda.is_available(): raise RuntimeError('Select a GPU kernel on Pelle.')
    prepare(40 in todo.frames.values)
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for tag,group in todo.groupby('tag',sort=False):
        model=None
        for job in group.itertuples():
            n,r=job.frames,job.res
            out=RESULTS/tag/f'{n}frames'/str(r)/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
            out.mkdir(parents=True)
            row=dict(model=MODELS[tag],frames=n,process_res=r,gpu=torch.cuda.get_device_name(),
                     repeats_requested=job.repeats,warmup=job.warmup,torch_version=str(torch.__version__),
                     api_autocast=str(dtype),status='RUNNING',timing_scope='preprocess + inference + CPU arrays')
            runs=[]
            (out/'metrics.json').write_text(json.dumps(row))
            try:
                if model is None: model=load_model(tag)
                files=names(n)
                paths=[str(source(f)) for f in files]
                with torch.inference_mode():
                    if job.warmup: predict(model,tag,paths,r,dtype)
                    for i in range(job.repeats):
                        gc.collect()
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        start=time.perf_counter()
                        a=predict(model,tag,paths,r,dtype)
                        torch.cuda.synchronize()
                        runs.append(dict(repeat=i+1,seconds=time.perf_counter()-start,
                                         peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))
                _,h,w=a['depth'].shape
                assert a['images'].shape==(n,h,w,3) and a['extrinsics'].shape==(n,3,4)
                np.savez_compressed(out/'prediction.npz',frame_names=files,**a)
                row.update(status='OK',processed_height=h,processed_width=w,
                           median_inference_s=float(np.median([v['seconds'] for v in runs])),
                           peak_allocated_gib=max(v['peak_allocated_gib'] for v in runs))
                del a
            except Exception as exc:
                row.update(status='OOM' if isinstance(exc,torch.cuda.OutOfMemoryError) else 'ERROR',error=str(exc))
            finally:
                row['repeats_completed']=len(runs)
                pd.DataFrame(runs).to_csv(out/'runs.csv',index=False)
                (out/'metrics.json').write_text(json.dumps(row,indent=2))
                print(tag,n,r,row['status'],row.get('error',''))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return catalog()
