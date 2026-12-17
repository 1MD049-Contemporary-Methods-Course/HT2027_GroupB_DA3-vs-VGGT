"""Rebuild the IMG_8592 report from saved DA3 arrays. No GPU or training required."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from .dataset import RESULTS, ROOT
from .inference import catalog
from .evaluation import read, reprojection, annotations
from .refinement import dest

OUT=RESULTS/'final'
OUT.mkdir(parents=True,exist_ok=True)
INK='#162f46'
MUTED='#455d70'
TEAL='#007d77'
BLUE='#3856a3'
GOLD='#bc531f'
COL={'BASE':TEAL,'LARGE':GOLD,'GIANT':BLUE}
PAGES=['01_frames','02_models','03_resolution','04_cost','05_filtering','06_icp','07_clouds']

def ply(path,load=False):
    with path.open('rb') as f:
        for line in f:
            if line.startswith(b'element vertex'): count=int(line.split()[-1])
            if line.strip()==b'end_header': break
        if not load: return count
        a=np.fromfile(f,dtype=[('xyz','<f4',3),('rgb','u1',3)])
        assert len(a)==count
        return a

def collect():
    marks=annotations()
    df=catalog()
    settings = [('BASE', n, 504) for n in (5,10,20)] + [
        ('BASE',10,756), ('BASE',10,1008), ('LARGE',10,504),
        ('GIANT',10,504), ('GIANT',10,756), ('GIANT',10,1008)]
    cohort=[]
    for tag,n,res in settings:
        matches=df[(df.tag==tag)&(df.frames==n)&(df.process_res==res)&(df.status=='OK')]
        if matches.empty: raise ValueError((tag,n,res))
        cohort.append(matches.folder.iloc[-1].name)
    rows=[]; details=[]; filters=[]; icp=[]; views=[]; times=[]
    for run in cohort:
        r=df[df.folder.map(lambda f:f.name)==run].iloc[0]
        assert r.status=='OK' and r.repeats_completed==3
        a=read(r.folder)
        e=reprojection(a,marks).sort_values(['landmark','source','target']).reset_index(drop=True)
        assert e.error_px.notna().sum()==len(e)==36
        if details: assert details[0].iloc[:,:3].equals(e.iloc[:,:3])
        details.append(e.assign(run=run))
        t=pd.read_csv(r.folder/'runs.csv')
        assert len(t)==3 and np.isclose(t.seconds.median(),r.median_inference_s)
        times.append(t.assign(run=run))
        rows.append(dict(run=run,model=r.tag,frames=r.frames,res=r.process_res,
            size=f'{r.processed_width} × {r.processed_height}',px=e.error_px.median(),
            seconds=r.median_inference_s,GiB=r.peak_allocated_gib,scope=r.timing_scope,
            gpu=r.gpu,precision=r.api_autocast,pairs=len(e),**e.groupby('landmark').error_px.median().to_dict()))
        if run not in (cohort[4],cohort[-2]): continue
        d=dest(r)
        f=RESULTS/'fusion'/r.tag/str(r.process_res)/run/'anchor1_iter20'
        counts=[ply(d/(name+'.ply')) for name in ['A_scene','B_mask','C_views','D_clean']]
        assert ply(f/'E_icp.ply')==counts[3]
        filters.append(dict(model=r.tag,res=r.process_res,scene=counts[0],mask=counts[1],
            votes=counts[2],clean=counts[3],retention=100*counts[3]/counts[1]))
        s=pd.read_csv(f/'summary.csv')
        assert np.isclose(s.iloc[0].median_px,e.error_px.median())
        for stage in ['Before','After']:
            paired=pd.read_csv(f/(stage+'_landmarks.csv')).sort_values(['landmark','source','target']).reset_index(drop=True)
            assert paired.iloc[:,:3].equals(e.iloc[:,:3]) and paired.error_px.count()==36
            assert np.isclose(paired.error_px.median(),s[s.stage==stage].iloc[0].median_px)
        icp.append(s)
        views.append((r.tag+' '+str(r.process_res),d/'D_clean.ply',f/'E_icp.ply',a['extrinsics'][2]))
    tables=[pd.DataFrame(rows),pd.DataFrame(filters),pd.concat(icp,ignore_index=True),
            pd.concat(details),pd.concat(times)]
    for table,name in zip(tables,['experiments','filtering','icp','landmarks','timings']):
        table.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
    return *tables[:3],views

def page(i,title,note):
    fig=plt.figure(figsize=(12,7),facecolor='white')
    fig.text(.055,.927,'IMG_8592    /    DEPTH ANYTHING 3                                      3D RECONSTRUCTION',color=TEAL,weight='bold',size=10)
    fig.text(.942,.927,f'{i:02}   /   07',ha='right',color=MUTED,size=10)
    fig.text(.055,.835,title,weight='bold',size=21,color=INK)
    fig.text(.055,.77,note,color=MUTED,size=12)
    return fig

def finish(pdf,fig,i,foot):
    fig.text(.055,.054,foot,color=MUTED,size=10,linespacing=1.5)
    pdf.savefig(fig)
    fig.savefig(OUT/(PAGES[i-1]+'.png'),dpi=170)
    plt.close(fig)

def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8,colors=INK)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dfe7ed')

def bars(fig,labels,values,colors,titles):
    for j,(v,t) in enumerate(zip(values,titles)):
        ax=fig.add_axes([.066+j*.304,.245,.254,.388])
        style(ax)
        b=ax.bar(labels,v,color=colors,width=.58)
        ax.bar_label(b,fmt='%.2f' if j!=1 else '%.3f',padding=5,color=INK,weight='bold')
        ax.set_ylim(0,max(v)*1.24)
        ax.set_title(t,fontsize=12,color=INK,loc='left',pad=16)

def table(fig,labels,data,rect):
    ax=fig.add_axes(rect);ax.axis('off')
    tab=ax.table(cellText=data,colLabels=labels,bbox=[0,0,1,1],cellLoc='center')
    tab.auto_set_font_size(False); tab.set_fontsize(11)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor(INK if not r else ('#e8f4f3' if r%2 else '#f0f4f8'))
        cell.set_text_props(color='white' if not r else INK,weight='bold' if not r or not c else 'normal')

def draw(df,fil,icp,views):
    with plt.rc_context({'font.family':'DejaVu Sans','pdf.fonttype':42}),PdfPages(OUT/'DA3_results.pdf') as pdf:
        a=df.iloc[:3]
        fig=page(1,'Ten views gave the lowest error in the BASE test','BASE at 504   •   Same video span, nested frame sets and 36 directed landmark pairs')
        bars(fig,['5 views','10 views','20 views'],[a.px,a.seconds,a.GiB],[MUTED,TEAL,MUTED],
             ['Median reprojection (px)','Median inference (s)','Peak GPU memory (GiB)'])
        finish(pdf,fig,1,'Lower is better for all three measures. Times are medians of three runs on the recorded GPU.\nThe 5-to-10-view difference is only 2 px. Frame count and camera spacing change together.')
        a=df[(df.frames==10)&(df.res==504)]
        fig=page(2,'GIANT reduced beak error but increased tail error','10 views at 504   •   Median cross-view error in original image pixels, lower is better')
        vals=a[['px','Right eye center','Beak tip','Tail tip']].values
        ax=fig.add_axes([.09,.24,.85,.39]);style(ax)
        for k,(m,v) in enumerate(zip(a.model,vals)):
            b=ax.bar(np.arange(4)+(k-1)*.25,v,width=.235,color=COL[m],label=m)
            ax.bar_label(b,fmt='%.1f',padding=4,color=INK)
        ax.set_xticks(range(4),['All pairs','Right eye','Beak tip','Tail tip'])
        ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.02),frameon=False)
        ax.set_ylim(0,68)
        finish(pdf,fig,2,'Each landmark contributes 12 directed pairs. The left eye was marked in only one annotated frame and was excluded.\nThe overall median is computed across all 36 errors. These pairs share images and are not independent samples.')
        fig=page(3,'GIANT reached its lowest error at 756','10 views   •   Same original image coordinates for all six runs')
        ax=fig.add_axes([.10,.26,.81,.39]);style(ax)
        both=df[(df.frames==10)&(df.model!='LARGE')]
        for tag,g in both.groupby('model'):
            ax.plot(g.res,g.px,'o-',lw=2.6,ms=9,color=COL[tag],label=tag)
            for x,y in zip(g.res,g.px):
                ax.annotate(f'{y:.2f}',(x,y),xytext=(0,10 if tag=='BASE' else -18),textcoords='offset points',ha='center',color=COL[tag],weight='bold')
        ax.set(ylim=(8,33),ylabel='Median reprojection error (px)')
        ax.set_xticks([504,756,1008],['504\n280 × 504','756\n420 × 756','1008\n574 × 1008'])
        ax.legend(frameon=False,ncol=2)
        finish(pdf,fig,3,'Labels show the requested long edge and the processed width × height. BASE improved through 1008.\nGIANT at 1008 used more time and memory than GIANT at 756, with higher median error on this clip.')
        fig=page(4,'What did the extra accuracy cost?','10 views   •   Seven configurations on the recorded GPU   •   Lower values are preferable')
        table(fig,['Model','Long edge','Error (px)','Time (s)','Peak (GiB)','Timing'],[
            [r.model,r.res,f'{r.px:.2f}',f'{r.seconds:.3f}',f'{r.GiB:.2f}','API' if 'API' in r.scope else 'Pipeline'] for r in df[df.frames==10].itertuples()],[.055,.205,.89,.49])
        finish(pdf,fig,4,'API covers the original DA3 inference call. Pipeline includes preprocessing, inference and conversion to CPU arrays.\nAvoid direct timing comparisons between these scopes. Model loading, warm-up and export are excluded.')
        fig=page(5,'How many foreground points survived filtering?','10 views   •   SAM2 segmentation, support in at least 9 views, then a 12-neighbor outlier test')
        table(fig,['Configuration','Scene','SAM2','9 views','Clean','Clean / SAM2'],[
            [f'{r.model} {r.res}',*[f'{x:,}' for x in (r.scene,r.mask,r.votes,r.clean)],f'{r.retention:.1f}%'] for r in fil.itertuples()],[.055,.48,.89,.20])
        ax=fig.add_axes([.2,.23,.70,.18]);style(ax);ax.grid(False)
        b=ax.barh(['BASE 1008','GIANT 756'],fil.retention,color=[TEAL,BLUE],height=.52)
        ax.bar_label(b,fmt='%.1f%%',padding=7,color=INK);ax.set_xlim(0,104);ax.set_xticks([])
        finish(pdf,fig,5,'Bars show the percentage of masked points retained after both filters. The two inputs have different pixel counts.\nMore points or a higher retention rate alone cannot establish geometric accuracy.')
        fig=page(6,'Both alignment checks improved after ICP','Fixed first view   •   Up to 20 iterations   •   Identical point counts before and after alignment')
        for j,(key,title) in enumerate([('median_px','Median reprojection (px)'),('median_nn_pct','Median held-out distance (%)')]):
            ax=fig.add_axes([.10+.46*j,.25,.35,.37]);style(ax)
            for k,stage in enumerate(['Before','After']):
                v=icp.loc[icp.stage==stage,key]
                b=ax.bar(np.arange(2)+(k-.5)*.32,v,width=.29,label=stage,color=[MUTED,TEAL][k])
                ax.bar_label(b,fmt='%.3f' if j else '%.2f',padding=5,color=INK)
            ax.set_xticks([0,1],['BASE 1008','GIANT 756'])
            ax.set_title(title,pad=14,color=INK)
            ax.set_ylim(0,icp[key].max()*1.23)
        fig.legend(*ax.get_legend_handles_labels(),loc='center',bbox_to_anchor=(.5,.724),ncol=2,frameon=False)
        finish(pdf,fig,6,'About 20% of points were withheld from fitting. Distances to other views are relative to the original bounding-box diagonal.\nLandmarks were not used for ICP. Both checks measure consistency, with no ground-truth 3D surface available.')
        fig=page(7,'Inspect the head and tail for residual layers','Orthographic side views   •   The camera and scale are fixed within each row')
        for i,(tag,d,e,t) in enumerate(views):
            clouds=[ply(path,True) for path in (d,e)]
            qs=[a['xyz']@t[:,:3].T for a in clouds]
            xy=np.vstack(qs)[:,:2]
            origin=(xy.min(0)+xy.max(0))/2
            scale=min(np.array([840,405])/np.ptp(xy,axis=0))
            for j,(a,q) in enumerate(zip(clouds,qs)):
                image=np.full((435,900,3),246,np.uint8)
                idx=np.argsort(q[:,2])[::-1]
                x,y=np.rint((q[idx,:2]-origin)*scale+[450,217]).astype(int).T
                image[y,x]=a['rgb'][idx]
                ax=fig.add_axes([.14+.41*j,.435-.285*i,.39,.272]);ax.imshow(image);ax.axis('off')
                if i==0:ax.set_title(['Before ICP','After ICP'][j],color=INK,fontsize=11)
            fig.text(.043,.56-.285*i,tag.replace(' ','\n'),weight='bold',color=INK)
        finish(pdf,fig,7,'The duck remains a point cloud. Gaps and overlapping contours can persist after rigid alignment.\nResults are specific to IMG_8592. No VGGT results were available for this comparison.')
