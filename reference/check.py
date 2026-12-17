from pathlib import Path
import sys
import numpy as np
import pandas as pd
import cv2
folder=Path(__file__).resolve().parent
root=folder.parent
sys.path.insert(0,str(root))
from src.dataset import names
from src.evaluation import annotations,reprojection
rows=[]
details=[]
keys=['auto']+[f'{i:02}' for i in range(20)]
fields=['images','depth','intrinsics','extrinsics']
with np.load(folder/'auto.npz') as data:
    auto=int(data['reference'])
    base={k:data[k] for k in fields}
for key in keys:
    with np.load(folder/(key+'.npz')) as a:
        ref=int(a['reference'])
        assert ref==(auto if key=='auto' else int(key))
        assert list(a['frame_names'])==list(names(20))
        assert np.array_equal(a['images'],base['images'])
        assert int(a['saddle_balanced'])==a['saddle_balanced_scores'].argmin()
        if ref==auto:
            assert all(np.array_equal(a[k],base[k]) for k in fields)
        e=reprojection(a,annotations())
        assert len(e)==36 and np.isfinite(e.error_px).all()
        details.append(e.assign(run=key))
        old=root/'reference_search'/f'{ref:02}.npz'
        same=None
        if old.exists():
          with np.load(old) as b:
            same=all(np.array_equal(a[k],b[k]) for k in fields)
        rows.append(dict(run=key,reference=ref,median_px=e.error_px.median(),same_as_previous=same,selector=int(a['saddle_balanced']),dtype=str(a['token_dtype'])))
df=pd.DataFrame(rows)
df.to_csv(folder/'summary.csv',index=False)
pd.concat(details).to_csv(folder/'errors.csv',index=False)
rank=df.iloc[1:].sort_values('median_px')
print(df.iloc[0],rank.head(3),df.same_as_previous.sum(),df.selector.unique())
best=rank.iloc[0].run
print('Reduction %',100*(1-rank.iloc[0].median_px/df.iloc[0].median_px))
m=np.load(folder/'masks.npy')
out=np.full((1050,1080,3),245,np.uint8)
for col,r in enumerate(['auto',best],1):
 a=np.load(folder/(r+".npz"))
 T=a['extrinsics']; K=a['intrinsics']; im=a['images']; d=a['depth']
 p=[];c=[]
 for i,b in enumerate(m):
  y,x=np.where(cv2.erode(b.astype('uint8'),np.ones((3,3),'uint8')))
  q=np.linalg.solve(K[i],np.array([x,y,x*0+1]))*d[i,y,x]
  p.append(np.linalg.solve(T[i,:,:3],q-T[i,:,3:]))
  c.append(im[i,y,x])
 p=np.hstack(p); c=np.vstack(c)
 for j,i in enumerate([0,5,10,15]):
  y,x=np.where(m[i]); u,v=int(x.mean()),int(y.mean())
  z=T[i,:,:3]@p+T[i,:,3:]
  q=K[i]@z
  for k in [0,col]:
   tile=out[50+j*250:300+j*250,k*360:(k+1)*360]
   if k==0:
    tile[:]=cv2.resize(cv2.getRectSubPix(im[i],(180,125),(u,v)),(360,250))
    cv2.putText(tile,str(i),(8,25),0,.65,(255,255,255),2)
   else:
    X,Y=np.rint((q[:2]/q[2]-np.array([[u],[v]]))*2+[[180],[125]]).astype(int)
    for h in np.argsort(z[2])[::-1]:
     if z[2,h]>0:cv2.circle(tile,(X[h],Y[h]),2,c[h].tolist(),-1)
for k,s in enumerate(['Photo',f'Auto {auto:02}',f'Reference {best}']):cv2.putText(out,s,(360*k+65,34),0,.85,(30,45,65),2)
cv2.imwrite(str(folder/'comparison.jpg'),out[:,:,::-1])
