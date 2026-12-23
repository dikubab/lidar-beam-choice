"""Cut beams on each side separately. Published weights, 81 validation frames, no training."""
import os,glob,time,json,numpy as np,torch; from concurrent.futures import ThreadPoolExecutor
from safe_load import load; from bevfusion_mac import *; from nus import *; from ap import *; from common import dev
_ff=np.fromfile
def ff(*a,**k):      # carry the stored beam number (column 5) inside intensity, because frame() overwrites column 5 with time
    x=_ff(*a,**k); q=x.reshape(-1,5); assert (q[:,3]<1000).all() and (q[:,3]>=0).all() and (q[:,3]%1==0).all() and set(np.unique(q[:,4]))<=set(range(32)); q[:,3]+=1000*q[:,4]; return x
np.fromfile=ff; torch.set_num_threads(4)
S={'32':lambda r:r>=0,'4':lambda r:r%8==0,'4b':lambda r:r%8==4,'1':lambda r:r==16}     # beams kept, in every sweep
T={'0 full (reference)':('32','32'),'1 four beams, both sides':('4','4'),'2 LiDAR side 4, camera depth full':('32','4'),'3 LiDAR side full, camera depth 4':('4','32'),'4 no LiDAR side, camera depth full':('32',None),'extra: other 4 beams, both sides':('4b','4b'),'extra: 1 beam, both sides':('1','1')}   # name:(camera depth, LiDAR side)
N=Nus('../nuscenes-mini'); toks=N.split(True)[:int(os.environ.get('FRAMES',81))]; scene={t:n for n,_,t in N.frames}; m=BEVFusion(); m.load_state_dict(load(glob.glob('../weights/*.pth')[0])); m.eval().to(dev)
def get(t):
    f=N.frame(t); p=f['pts']; r=torch.div(p[:,3],1000,rounding_mode='floor'); p[:,3]-=1000*r; f['p']={k:p[g(r)] for k,g in S.items()}; f['vox']={k:voxelize(q) for k,q in f['p'].items()}; return f
P={k:[] for k in T}; fr=[]; cnt=[]; t0=time.time()
with ThreadPoolExecutor(3) as ex,torch.no_grad():
    pend=[ex.submit(get,t) for t in toks[:5]]
    for i in range(len(toks)):
        f=pend.pop(0).result()
        if i+5<len(toks): pend.append(ex.submit(get,toks[i+5]))
        x=m.img_neck(m.img_backbone(norm(f['img']).to(dev))); G=[f[k].to(dev) for k in('K','c2l','l2i','aug')]
        cam={k:m.view_transform(x,f['p'][k].to(dev),*G) for k in S}; lid={k:m.pts_middle_encoder(*[v.to(dev) for v in f['vox'][k]]) for k in S}; lid[None]=torch.zeros_like(lid['32'])   # an empty sparse input gives an all-zero map
        for n,(c,l) in T.items():
            b,s,a=decode({k:v.float().cpu() for k,v in m.bbox_head(m.pts_neck(m.pts_backbone(m.fusion_layer(cam[c],lid[l])))).items()}); P[n].append((b[0].numpy().astype(float),s[0].numpy(),a[0].numpy()))
        fr.append({k:f[k] for k in('box','lab','n','rack','l2e')}); cnt.append([len(f['p'][k]) for k in S])
print(f'{len(toks)} frames in {time.time()-t0:.0f} s; mean points kept',dict(zip(S,np.mean(cnt,0).round().astype(int).tolist())))
sc=sorted(set(scene[t] for t in toks)); R={}
print(f"{'test':38s}  mAP(types present)  "+'  '.join(sc)+'   car  pedestrian')
for n in T:
    r=evaluate(P[n],fr); v=summary(r)[1]; per=[summary(evaluate([P[n][i] for i,t in enumerate(toks) if scene[t]==s],[fr[i] for i,t in enumerate(toks) if scene[t]==s]))[1] for s in sc]
    R[n]=dict(mAP=v,per_scene=dict(zip(sc,per)),classes={k:a for k,(a,c) in r.items() if c}); print(f'{n:38s}  {v:6.1f}              '+'  '.join(f'{a:10.1f}' for a in per)+f"  {r['car'][0]:5.1f}  {r['pedestrian'][0]:5.1f}")
k=list(T); loss=R[k[0]]['mAP']-R[k[1]]['mAP']; back=R[k[2]]['mAP']-R[k[1]]['mAP']
print(f'\nRULE 1: 4 beams cost {loss:.1f} (stop if under 10):','STOP' if loss<10 else 'CONTINUE'); print(f'RULE 2: perfect camera depth wins back {back:.1f} (drop part A if under 3):','DROP PART A' if back<3 else 'KEEP PART A')
len(toks)==81 and json.dump(R,open('../results/beam_test.json','w'),indent=1,default=float)
